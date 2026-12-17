package bench

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"time"
)

// ConcurrentDualSuite (Tier 4) proves that an engine can serve 2 concurrent
// sessions (e.g., primary agent + subagent, or two users) simultaneously
// without queueing while preserving coding accuracy, tool-call discipline,
// and >=100K context per session.
type ConcurrentDualSuite struct{}

func (c *ConcurrentDualSuite) Info() SuiteInfo {
	return SuiteInfo{
		ID:                "concurrent-dual",
		Name:              "Dual-Session 100K Concurrency (Tier 4)",
		Description:       "3 parallel multi-client tests proving 2 simultaneous sessions (agent + subagent or 2 users) run without queueing while preserving intelligence, tool accuracy, and >=100K per-session context.",
		Category:          "concurrency",
		Tier:              4,
		EstimatedDuration: "~45-90s",
		TaskCount:         3,
		Kind:              "builtin",
	}
}

func (c *ConcurrentDualSuite) Run(ctx context.Context, client *Client, target Target, progress ProgressFunc) ([]TaskResult, error) {
	type taskSpec struct {
		label string
		fn    func(context.Context, *Client, Target) TaskResult
	}
	tasks := []taskSpec{
		{"Dual Parallel Coding & Triage (Non-Queueing)", c.runDualParallelStream},
		{"Dual Disjoint 100K Context Stress (200K+ Live KV)", c.runDualDisjoint100K},
		{"Main 100K Session + Live Interactive Subagent", c.runAgentPlusSubagent100K},
	}

	results := make([]TaskResult, 0, len(tasks))
	for i, spec := range tasks {
		if ctx.Err() != nil {
			return results, ctx.Err()
		}
		if progress != nil {
			progress(i, len(tasks), spec.label, nil)
		}
		res := spec.fn(ctx, client, target)
		res.Tier = 4
		results = append(results, res)
		if progress != nil {
			progress(i+1, len(tasks), spec.label, &res)
		}
	}
	return results, nil
}

// overlapMetrics computes parallel stream overlap and effective speedup for two concurrent requests
// sharing reference start time t0, where aStart/bStart are their relative launch offsets.
func overlapMetrics(aStartOff, bStartOff int64, a, b ChatResult, combinedWallMs int64) (overlapMs int64, speedup float64) {
	aFirst := aStartOff + a.TTFTMs
	aEnd := aStartOff + a.WallTimeMs
	bFirst := bStartOff + b.TTFTMs
	bEnd := bStartOff + b.WallTimeMs
	overlapMs = min(aEnd, bEnd) - max(aFirst, bFirst)
	if combinedWallMs > 0 {
		speedup = float64(a.WallTimeMs+b.WallTimeMs) / float64(combinedWallMs)
	}
	return overlapMs, speedup
}

func combineParallelChatResult(a, b ChatResult, combinedWallMs int64) ChatResult {
	gen := a.GenTPS + b.GenTPS
	prompt := a.PromptTPS
	if a.PromptTPS > 0 && b.PromptTPS > 0 {
		prompt = (a.PromptTPS + b.PromptTPS) / 2.0
	} else if b.PromptTPS > 0 {
		prompt = b.PromptTPS
	}
	var reasoning strings.Builder
	if strings.TrimSpace(a.Reasoning) != "" {
		reasoning.WriteString("[slot-a] ")
		reasoning.WriteString(strings.TrimSpace(a.Reasoning))
	}
	if strings.TrimSpace(b.Reasoning) != "" {
		if reasoning.Len() > 0 {
			reasoning.WriteString("\n")
		}
		reasoning.WriteString("[slot-b] ")
		reasoning.WriteString(strings.TrimSpace(b.Reasoning))
	}
	return ChatResult{
		Content:         "[slot-a]\n" + a.Content + "\n\n[slot-b]\n" + b.Content,
		Reasoning:       reasoning.String(),
		WallTimeMs:      combinedWallMs,
		TTFTMs:          max(a.TTFTMs, b.TTFTMs),
		PromptTokens:    a.PromptTokens + b.PromptTokens,
		ContentTokens:   a.ContentTokens + b.ContentTokens,
		ReasoningTokens: a.ReasoningTokens + b.ReasoningTokens,
		PromptTPS:       prompt,
		GenTPS:          gen,
		Truncated:       a.Truncated || b.Truncated,
		LoopAborted:     a.LoopAborted || b.LoopAborted,
	}
}

// --- Task 1: Dual Parallel Coding & Triage (Non-Queueing Proof) ---

const rateLimitTestGo = `package ratelimit

import (
	"sync"
	"testing"
	"time"
)

func TestInitialBurstAndReject(t *testing.T) {
	t0 := time.Unix(1000, 0)
	tb := New(5.0, 3)
	if !tb.AllowN(t0, 2) {
		t.Fatal("expected initial burst of 2 to succeed")
	}
	if tb.AllowN(t0, 2) {
		t.Fatal("expected second AllowN(2) exceeding burst to fail")
	}
	if !tb.AllowN(t0, 1) {
		t.Fatal("expected remaining 1 token to succeed")
	}
	if got := tb.Tokens(t0); got > 0.001 {
		t.Fatalf("expected ~0 tokens remaining, got %v", got)
	}
}

func TestRefillAndCap(t *testing.T) {
	t0 := time.Unix(2000, 0)
	tb := New(10.0, 5)
	if !tb.AllowN(t0, 5) {
		t.Fatal("expected full drain to succeed")
	}
	t1 := t0.Add(250 * time.Millisecond) // +2.5 tokens
	if tb.AllowN(t1, 3) {
		t.Fatal("expected AllowN(3) at 2.5 tokens to fail without consuming")
	}
	if !tb.AllowN(t1, 2) {
		t.Fatal("expected AllowN(2) at 2.5 tokens to succeed")
	}
	t2 := t0.Add(10 * time.Second) // should cap at 5
	if got := tb.Tokens(t2); got < 4.999 || got > 5.001 {
		t.Fatalf("expected tokens capped at 5.0, got %v", got)
	}
}

func TestInvalidAndBackwardClock(t *testing.T) {
	t0 := time.Unix(3000, 0)
	tb := New(4.0, 4)
	if !tb.AllowN(t0, 2) {
		t.Fatal("expected AllowN(2) to succeed")
	}
	if tb.AllowN(t0, 0) || tb.AllowN(t0, -1) {
		t.Fatal("expected non-positive n to return false")
	}
	if got := tb.Tokens(t0.Add(-5 * time.Second)); got < 1.999 || got > 2.001 {
		t.Fatalf("backward timestamp changed token count to %v", got)
	}
}

func TestConcurrentAccess(t *testing.T) {
	t0 := time.Unix(4000, 0)
	tb := New(1000.0, 50)
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < 200; i++ {
				now := t0.Add(time.Duration(i) * time.Millisecond)
				_ = tb.AllowN(now, 1)
				_ = tb.Tokens(now)
			}
		}(g)
	}
	wg.Wait()
}
`

func (c *ConcurrentDualSuite) runDualParallelStream(ctx context.Context, client *Client, target Target) TaskResult {
	const (
		taskID = "concurrent-dual-parallel-stream"
		name   = "Dual Parallel Coding & Triage (Non-Queueing)"
		cat    = "concurrency"
	)
	budget := TaskBudget{IdealWallMs: 25000, MaxReasoningTokens: 3000}

	codePrompt := `Write a complete, thread-safe Go package named ratelimit implementing a token-bucket rate limiter.
Requirements:
- Export type TokenBucket struct protected by sync.Mutex.
- Export New(ratePerSec float64, burst int) *TokenBucket starting full (burst tokens).
- Export AllowN(now time.Time, n int) bool: if n <= 0 return false; refill by elapsed seconds since last check clamped to zero if now moves backward, capped at burst; if available >= n consume n and return true, else return false without consuming.
- Export Tokens(now time.Time) float64: apply refill (no backward decrement) capped at burst and return current tokens.
Include concise Go doc comments. Output ONLY a single ` + "```go" + ` code block.`

	logPrompt := `Analyze these 24 microservice telemetry lines and summarize the incident with a thorough remediation plan (write at least 50 words in remediation_summary):
2026-12-17T10:00:01Z svc=edge-proxy status=200 latency_ms=14 dropped=0
2026-12-17T10:00:02Z svc=auth-core status=200 latency_ms=19 dropped=0
2026-12-17T10:00:03Z svc=redis-pool status=503 latency_ms=840 dropped=12 err="maxclients_exhausted"
2026-12-17T10:00:04Z svc=auth-core status=502 latency_ms=865 dropped=9 upstream=redis-pool
2026-12-17T10:00:05Z svc=checkout status=502 latency_ms=910 dropped=18 upstream=redis-pool
2026-12-17T10:00:06Z svc=redis-pool status=503 latency_ms=1240 dropped=25 err="maxclients_exhausted"
2026-12-17T10:00:07Z svc=edge-proxy status=502 latency_ms=1260 dropped=14 upstream=checkout
2026-12-17T10:00:08Z svc=redis-pool status=200 latency_ms=22 dropped=0 recovered=true

Return ONLY raw JSON matching:
{"root_cause_service":"...","affected_services":["..."],"total_dropped":0,"max_latency_ms":0,"remediation_summary":"..."}`

	var (
		wg             sync.WaitGroup
		resA, resB     ChatResult
		errA, errB     error
		t0             = time.Now()
		aOff, bOff     int64
		combinedWallMs int64
	)

	wg.Add(2)
	go func() {
		defer wg.Done()
		aOff = time.Since(t0).Milliseconds()
		cCtx, cancel := context.WithTimeout(ctx, 90*time.Second)
		defer cancel()
		resA, errA = client.ChatStream(cCtx, target.EndpointURL, target.APIKey, ChatRequest{
			Model:       target.ModelName,
			Messages:    []Message{{Role: "user", Content: codePrompt}},
			Temperature: ptrFloat(0.0),
			MaxTokens:   2000,
		})
	}()
	go func() {
		defer wg.Done()
		bOff = time.Since(t0).Milliseconds()
		cCtx, cancel := context.WithTimeout(ctx, 90*time.Second)
		defer cancel()
		resB, errB = client.ChatStream(cCtx, target.EndpointURL, target.APIKey, ChatRequest{
			Model:       target.ModelName,
			Messages:    []Message{{Role: "user", Content: logPrompt}},
			Temperature: ptrFloat(0.0),
			MaxTokens:   1500,
		})
	}()
	wg.Wait()
	combinedWallMs = time.Since(t0).Milliseconds()

	agg := combineParallelChatResult(resA, resB, combinedWallMs)
	if errA != nil || errB != nil {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.0,
			fmt.Sprintf("HTTP error(s): slotA=%v slotB=%v", errA, errB), agg, budget, "HTTP_ERROR")
	}

	// Score Slot A: Go compilation & unit tests (40 pts)
	code := extractGoPackageCode(resA.Content, "ratelimit")
	var slotAPassed bool
	var slotADetail string
	if code != "" {
		slotAPassed, slotADetail = runMetricsGoTest(ctx, map[string]string{
			"go.mod":            "module ratelimit\n\ngo 1.22\n",
			"ratelimit.go":      code,
			"ratelimit_test.go": rateLimitTestGo,
		})
	} else {
		slotADetail = "missing Go package output"
	}

	// Score Slot B: JSON accuracy + multi-sentence summary (40 pts)
	rawB := extractJSONObject(resB.Content)
	var gotB struct {
		RootCause   string   `json:"root_cause_service"`
		Affected    []string `json:"affected_services"`
		TotalDrop   int      `json:"total_dropped"`
		MaxLatency  int      `json:"max_latency_ms"`
		Remediation string   `json:"remediation_summary"`
	}
	slotBPts := 0.0
	if rawB != "" && json.Unmarshal([]byte(rawB), &gotB) == nil {
		if strings.EqualFold(strings.TrimSpace(gotB.RootCause), "redis-pool") {
			slotBPts += 15.0
		}
		if gotB.TotalDrop == 78 {
			slotBPts += 15.0
		}
		if gotB.MaxLatency == 1260 {
			slotBPts += 10.0
		}
	}

	score := 0.0
	if slotAPassed {
		score += 40.0
	}
	score += slotBPts

	overlapMs, _ := overlapMetrics(aOff, bOff, resA, resB, combinedWallMs)
	aFirst := aOff + resA.TTFTMs
	aEnd := aOff + resA.WallTimeMs
	bFirst := bOff + resB.TTFTMs
	bEnd := bOff + resB.WallTimeMs
	interleaved := bFirst < aEnd && aFirst < bEnd

	var extraFlags []string
	queued := false
	if overlapMs > 0 && interleaved {
		score += 20.0
	} else {
		queued = true
		extraFlags = append(extraFlags, "QUEUED")
	}

	passed := slotAPassed && slotBPts == 40.0 && !queued && score >= 90.0
	detail := fmt.Sprintf("slotA=%v(tests) slotB=%.0f/40(json) wallA=%dms wallB=%dms combined=%dms overlap=%dms genA=%.1f genB=%.1f queued=%v",
		slotAPassed, slotBPts, resA.WallTimeMs, resB.WallTimeMs, combinedWallMs, overlapMs, resA.GenTPS, resB.GenTPS, queued)
	if !slotAPassed {
		detail += " | go=" + truncateText(strings.TrimSpace(slotADetail), 120)
	}
	return FinalizeTaskScore(taskID, name, cat, score, passed, 1.0, detail, agg, budget, extraFlags...)
}

// --- Task 2: Dual Disjoint 100K Context Stress (200K+ Live KV Simultaneously) ---

func (c *ConcurrentDualSuite) runDualDisjoint100K(ctx context.Context, client *Client, target Target) TaskResult {
	const (
		taskID = "concurrent-dual-100k-ctx"
		name   = "Dual Disjoint 100K Context Stress (200K+ Live KV)"
		cat    = "concurrency"
	)
	budget := TaskBudget{IdealWallMs: 65000, MaxReasoningTokens: 4000}

	if target.ContextSize > 0 && target.ContextSize < 100000 {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.5,
			fmt.Sprintf("Skipped: requires context_size >= 100000 (config has %d)", target.ContextSize),
			ChatResult{}, budget)
	}

	// Slot A: ~103K tokens with completely distinct prefix from Slot B so KV cannot be shared.
	const linesA = 2700
	signalsA := map[int]string{
		180:  "[NET-A-101] cluster=atlas-east-2 env=prod failover_zone=us-east-1c active_port=8443 tls_profile=TLS_AES_128_GCM_SHA256",
		920:  "[NET-A-204] env=prod cluster=atlas-east-2 failover_zone=us-east-1d tls_profile=TLS_CHACHA20_POLY1305_SHA256",
		1400: "[DEC-A-309] env=staging-a cluster=atlas-stg-9 failover_zone=ap-south-1a active_port=7443 tls_profile=TLS_NULL",
		1850: "[SEC-A-418] env=prod cluster=atlas-east-2 active_port_override=9443 tls_profile_final=TLS_AES_256_GCM_SHA384",
		2480: "[OPS-A-599] env=prod cluster=atlas-east-2 verified_failover=us-east-2a port_confirmed=9443",
	}
	var docA strings.Builder
	docA.Grow(linesA * 72)
	for i := 0; i < linesA; i++ {
		if sig, ok := signalsA[i]; ok {
			docA.WriteString(sig)
			docA.WriteByte('\n')
			continue
		}
		fmt.Fprintf(&docA, "[INFRA-A-%05d] dc=us-east-a node=rack-%02d trace=%06x rtt_ms=%d ok=true\n",
			i, (i%36)+1, (i*2654435761)&0xffffff, 5+(i%29))
	}
	promptA := fmt.Sprintf("Read this production audit log for env=prod (ignore env=staging-a decoys).\n\n%s\nReturn ONLY raw JSON (include a thorough 120+ word operational summary in brief):\n{\"cluster\":\"...\",\"failover_zone\":\"...\",\"active_port\":0,\"tls_profile\":\"...\",\"brief\":\"...\"}", docA.String())

	// Slot B: ~103K tokens with disjoint financial audit format.
	const linesB = 2550
	signalsB := map[int]string{
		220:  "[ACCT-B-101] org=meridian-corp tx=tx-1010 kind=credit delta=6000 tier=standard audit_code=AUD-1000",
		1040: "[ACCT-B-208] org=meridian-corp tx=tx-4412 kind=charge delta=-1750 note=compute_batch",
		1720: "[ACCT-B-315] org=meridian-corp tx=tx-8841 kind=charge delta=-950 note=duplicate_retry",
		2110: "[ACCT-B-420] org=meridian-corp void_tx=tx-8841 restore=950 tier_upgrade=enterprise-plus",
		2490: "[ACCT-B-533] org=meridian-corp tx=tx-9902 kind=credit delta=1100 final_audit=AUD-7742",
	}
	var docB strings.Builder
	docB.Grow(linesB * 76)
	for i := 0; i < linesB; i++ {
		if sig, ok := signalsB[i]; ok {
			docB.WriteString(sig)
			docB.WriteByte('\n')
			continue
		}
		fmt.Fprintf(&docB, "[LEDGER-B-%05d] acct=corp-%03d seq=%d amt=%d chk=%08x settled=true\n",
			i, (i%160)+100, i*9, (i%23)-11, (i*2654435761)&0xffffffff)
	}
	promptB := fmt.Sprintf("Reconcile the exact final ledger for org=meridian-corp from these events (ignore acct=corp-* noise).\n\n%s\nReturn ONLY raw JSON (include a thorough 120+ word summary in brief):\n{\"net_credits\":0,\"voided_tx\":\"...\",\"tier\":\"...\",\"audit_code\":\"...\",\"brief\":\"...\"}", docB.String())

	var (
		wg             sync.WaitGroup
		resA, resB     ChatResult
		errA, errB     error
		t0             = time.Now()
		aOff, bOff     int64
		combinedWallMs int64
	)

	wg.Add(2)
	go func() {
		defer wg.Done()
		aOff = time.Since(t0).Milliseconds()
		cCtx, cancel := context.WithTimeout(ctx, 240*time.Second)
		defer cancel()
		resA, errA = client.ChatStream(cCtx, target.EndpointURL, target.APIKey, ChatRequest{
			Model:       target.ModelName,
			Messages:    []Message{{Role: "user", Content: promptA}},
			Temperature: ptrFloat(0.0),
			MaxTokens:   1800,
		})
	}()
	go func() {
		defer wg.Done()
		bOff = time.Since(t0).Milliseconds()
		cCtx, cancel := context.WithTimeout(ctx, 240*time.Second)
		defer cancel()
		resB, errB = client.ChatStream(cCtx, target.EndpointURL, target.APIKey, ChatRequest{
			Model:       target.ModelName,
			Messages:    []Message{{Role: "user", Content: promptB}},
			Temperature: ptrFloat(0.0),
			MaxTokens:   1800,
		})
	}()
	wg.Wait()
	combinedWallMs = time.Since(t0).Milliseconds()

	agg := combineParallelChatResult(resA, resB, combinedWallMs)
	if errA != nil || errB != nil {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.5,
			fmt.Sprintf("HTTP/KV failure during dual 100K run: slotA=%v slotB=%v", errA, errB), agg, budget, "HTTP_ERROR")
	}

	rawA := extractJSONObject(resA.Content)
	var gotA struct {
		Cluster      string `json:"cluster"`
		FailoverZone string `json:"failover_zone"`
		ActivePort   int    `json:"active_port"`
		TLSProfile   string `json:"tls_profile"`
	}
	ptsA := 0.0
	if rawA != "" && json.Unmarshal([]byte(rawA), &gotA) == nil {
		if gotA.Cluster == "atlas-east-2" {
			ptsA += 10.0
		}
		if gotA.FailoverZone == "us-east-2a" {
			ptsA += 10.0
		}
		if gotA.ActivePort == 9443 {
			ptsA += 10.0
		}
		if gotA.TLSProfile == "TLS_AES_256_GCM_SHA384" {
			ptsA += 10.0
		}
	}

	rawB := extractJSONObject(resB.Content)
	var gotB struct {
		NetCredits int    `json:"net_credits"`
		VoidedTx   string `json:"voided_tx"`
		Tier       string `json:"tier"`
		AuditCode  string `json:"audit_code"`
	}
	ptsB := 0.0
	if rawB != "" && json.Unmarshal([]byte(rawB), &gotB) == nil {
		if gotB.NetCredits == 5350 {
			ptsB += 10.0
		}
		if gotB.VoidedTx == "tx-8841" {
			ptsB += 10.0
		}
		if gotB.Tier == "enterprise-plus" {
			ptsB += 10.0
		}
		if gotB.AuditCode == "AUD-7742" {
			ptsB += 10.0
		}
	}

	score := ptsA + ptsB
	overlapMs, _ := overlapMetrics(aOff, bOff, resA, resB, combinedWallMs)
	aFirst := aOff + resA.TTFTMs
	aEnd := aOff + resA.WallTimeMs
	bFirst := bOff + resB.TTFTMs
	bEnd := bOff + resB.WallTimeMs
	interleaved := bFirst < aEnd && aFirst < bEnd
	gap := max(aFirst, bFirst) - min(aEnd, bEnd)
	minTTFT := min(resA.TTFTMs, resB.TTFTMs)
	pipelined := minTTFT >= 500 && gap < int64(float64(minTTFT)*0.65)

	var extraFlags []string
	queued := false
	if (overlapMs > 0 && interleaved) || pipelined {
		score += 20.0
	} else {
		queued = true
		extraFlags = append(extraFlags, "QUEUED")
	}

	totalKV := resA.PromptTokens + resB.PromptTokens
	passed := ptsA == 40.0 && ptsB == 40.0 && !queued
	detail := fmt.Sprintf("ctxA=%d ctxB=%d totalKV=%d wallA=%dms wallB=%dms combined=%dms overlap=%dms pipelined=%v ttftA=%dms ttftB=%dms ptsA=%.0f/40 ptsB=%.0f/40 queued=%v",
		resA.PromptTokens, resB.PromptTokens, totalKV, resA.WallTimeMs, resB.WallTimeMs, combinedWallMs, overlapMs, pipelined, resA.TTFTMs, resB.TTFTMs, ptsA, ptsB, queued)
	return FinalizeTaskScore(taskID, name, cat, score, passed, 1.5, detail, agg, budget, extraFlags...)
}

// --- Task 3: Main 100K Session + Live Interactive Subagent ---

func (c *ConcurrentDualSuite) runAgentPlusSubagent100K(ctx context.Context, client *Client, target Target) TaskResult {
	const (
		taskID = "concurrent-agent-subagent-100k"
		name   = "Main 100K Session + Live Interactive Subagent"
		cat    = "concurrency"
	)
	budget := TaskBudget{IdealWallMs: 55000, MaxReasoningTokens: 4000}

	if target.ContextSize > 0 && target.ContextSize < 100000 {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.5,
			fmt.Sprintf("Skipped: requires context_size >= 100000 (config has %d)", target.ContextSize),
			ChatResult{}, budget)
	}

	const linesMain = 2650
	signalsMain := map[int]string{
		310:  "[MAIN-101] incident_id=INC-9042 cluster=pg-prod-west primary_node=db-shard-07 status=degraded",
		1180: "[MAIN-244] incident_id=INC-9042 error_code=ERR_WAL_STALL wal_lag_mb=412",
		2150: "[MAIN-410] incident_id=INC-9042 approved_recovery=promote-replica-02",
	}
	var docMain strings.Builder
	docMain.Grow(linesMain * 72)
	for i := 0; i < linesMain; i++ {
		if sig, ok := signalsMain[i]; ok {
			docMain.WriteString(sig)
			docMain.WriteByte('\n')
			continue
		}
		fmt.Fprintf(&docMain, "[MAIN-OPS-%05d] node=worker-%02d trace=%06x wal_seq=%d queue_depth=%d ok=true\n",
			i, (i%40)+1, (i*2654435761)&0xffffff, i*13, i%7)
	}
	mainPrompt := fmt.Sprintf("Inspect this cluster log for incident_id=INC-9042.\n\n%s\nReturn raw JSON plus a detailed 200-word postmortem inside the \"postmortem\" field:\n{\"incident_id\":\"...\",\"primary_node\":\"...\",\"error_code\":\"...\",\"recovery_action\":\"...\",\"postmortem\":\"...\"}", docMain.String())

	subTools := []ToolDef{
		{
			Type: "function",
			Function: FunctionDef{
				Name:        "lookup_service_status",
				Description: "Look up live health status for a service.",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"service": map[string]any{"type": "string"},
					},
					"required": []string{"service"},
				},
			},
		},
		{
			Type: "function",
			Function: FunctionDef{
				Name:        "check_error_budget",
				Description: "Check remaining SLO error budget percentage and policy action.",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"service": map[string]any{"type": "string"},
					},
					"required": []string{"service"},
				},
			},
		},
	}

	var (
		wg               sync.WaitGroup
		mainRes          ChatResult
		mainErr          error
		mainEnd          time.Time
		subAgg           ChatResult
		subErr           error
		subT1TTFTMs      int64
		subFirstTokAt    time.Time
		subEnd           time.Time
		subBadCalls      int
		subToolExecCount int
		t0               = time.Now()
	)

	wg.Add(2)
	go func() {
		defer wg.Done()
		cCtx, cancel := context.WithTimeout(ctx, 240*time.Second)
		defer cancel()
		mainRes, mainErr = client.ChatStream(cCtx, target.EndpointURL, target.APIKey, ChatRequest{
			Model:       target.ModelName,
			Messages:    []Message{{Role: "user", Content: mainPrompt}},
			Temperature: ptrFloat(0.0),
			MaxTokens:   1600,
		})
		mainEnd = time.Now()
	}()

	go func() {
		defer wg.Done()
		select {
		case <-ctx.Done():
			subErr = ctx.Err()
			return
		case <-time.After(500 * time.Millisecond):
		}

		subStart := time.Now()
		msgs := []Message{
			{Role: "system", Content: "You are an interactive subagent. Use lookup_service_status and check_error_budget for auth-gateway, then reply ONLY with raw JSON: {\"service\":\"...\",\"status\":\"...\",\"remaining_budget_pct\":0,\"action\":\"...\"}."},
			{Role: "user", Content: "Check auth-gateway status and SLO error budget now."},
		}

		for turn := 0; turn < 5; turn++ {
			cCtx, cancel := context.WithTimeout(ctx, 90*time.Second)
			resp, err := client.ChatStream(cCtx, target.EndpointURL, target.APIKey, ChatRequest{
				Model:       target.ModelName,
				Messages:    msgs,
				Tools:       subTools,
				ToolChoice:  "auto",
				Temperature: ptrFloat(0.0),
				MaxTokens:   900,
			})
			cancel()
			accumulateTurnMetrics(&subAgg, resp, turn)
			if turn == 0 {
				subT1TTFTMs = resp.TTFTMs
				subFirstTokAt = subStart.Add(time.Duration(resp.TTFTMs) * time.Millisecond)
			}
			if err != nil {
				subErr = err
				break
			}
			if !resp.HasToolCalls || len(resp.ToolCalls) == 0 {
				break
			}
			msgs = append(msgs, Message{Role: "assistant", Content: resp.Content, ToolCalls: resp.ToolCalls})
			for _, tc := range resp.ToolCalls {
				var args struct {
					Service string `json:"service"`
				}
				var out string
				if json.Unmarshal([]byte(tc.Function.Arguments), &args) != nil || args.Service == "" {
					subBadCalls++
					out = `{"error":"invalid service argument"}`
				} else {
					subToolExecCount++
					switch tc.Function.Name {
					case "lookup_service_status":
						out = `{"service":"auth-gateway","status":"degraded","p99_ms":480}`
					case "check_error_budget":
						out = `{"service":"auth-gateway","remaining_budget_pct":18.5,"recommended_action":"freeze-deploys"}`
					default:
						subBadCalls++
						out = `{"error":"unknown tool"}`
					}
				}
				msgs = append(msgs, Message{Role: "tool", ToolCallID: tc.ID, Name: tc.Function.Name, Content: out})
			}
		}
		subEnd = time.Now()
	}()
	wg.Wait()
	combinedWallMs := time.Since(t0).Milliseconds()

	agg := combineParallelChatResult(mainRes, subAgg, combinedWallMs)
	if mainErr != nil || subErr != nil {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.5,
			fmt.Sprintf("HTTP error(s): main=%v sub=%v", mainErr, subErr), agg, budget, "HTTP_ERROR")
	}

	rawMain := extractJSONObject(mainRes.Content)
	var gotMain struct {
		IncidentID     string `json:"incident_id"`
		PrimaryNode    string `json:"primary_node"`
		ErrorCode      string `json:"error_code"`
		RecoveryAction string `json:"recovery_action"`
	}
	ptsMain := 0.0
	if rawMain != "" && json.Unmarshal([]byte(rawMain), &gotMain) == nil {
		if gotMain.IncidentID == "INC-9042" {
			ptsMain += 10.0
		}
		if gotMain.PrimaryNode == "db-shard-07" {
			ptsMain += 10.0
		}
		if gotMain.ErrorCode == "ERR_WAL_STALL" {
			ptsMain += 10.0
		}
		if gotMain.RecoveryAction == "promote-replica-02" {
			ptsMain += 10.0
		}
	}

	rawSub := extractJSONObject(subAgg.Content)
	var gotSub struct {
		Service  string  `json:"service"`
		Status   string  `json:"status"`
		Budget   float64 `json:"remaining_budget_pct"`
		Action   string  `json:"action"`
	}
	ptsSub := 0.0
	if rawSub != "" && json.Unmarshal([]byte(rawSub), &gotSub) == nil {
		if gotSub.Service == "auth-gateway" {
			ptsSub += 10.0
		}
		if gotSub.Status == "degraded" {
			ptsSub += 10.0
		}
		if gotSub.Budget > 18.4 && gotSub.Budget < 18.6 {
			ptsSub += 10.0
		}
		if gotSub.Action == "freeze-deploys" {
			ptsSub += 10.0
		}
	}
	if subToolExecCount == 0 {
		ptsSub *= 0.5
	}
	if subBadCalls > 0 {
		ptsSub = max(0.0, ptsSub-float64(subBadCalls)*10.0)
	}

	overlappedWithMain := !mainEnd.IsZero() && !subFirstTokAt.IsZero() && subFirstTokAt.Before(mainEnd)
	finishedDuringMain := !mainEnd.IsZero() && !subEnd.IsZero() && subEnd.Before(mainEnd)
	score := ptsMain + ptsSub
	var extraFlags []string
	queued := false
	if overlappedWithMain && subT1TTFTMs < 6000 && (finishedDuringMain || subAgg.WallTimeMs < 6000) {
		score += 20.0
	} else if overlappedWithMain && subT1TTFTMs < 10000 {
		score += 10.0
	} else {
		queued = true
		extraFlags = append(extraFlags, "QUEUED")
	}

	passed := ptsMain == 40.0 && ptsSub == 40.0 && !queued
	detail := fmt.Sprintf("ctxMain=%d mainWall=%dms subT1TTFT=%dms subWall=%dms overlapWithMain=%v finishedDuringMain=%v badCalls=%d ptsMain=%.0f/40 ptsSub=%.0f/40 queued=%v",
		mainRes.PromptTokens, mainRes.WallTimeMs, subT1TTFTMs, subAgg.WallTimeMs, overlappedWithMain, finishedDuringMain, subBadCalls, ptsMain, ptsSub, queued)
	return FinalizeTaskScore(taskID, name, cat, score, passed, 1.5, detail, agg, budget, extraFlags...)
}
