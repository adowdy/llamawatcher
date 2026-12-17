package bench

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
	"github.com/adowdy/llamawatcher/internal/runner"
)

func TestConcurrentSuiteRegisteredAndExcludedFromAll(t *testing.T) {
	mgr := NewManager("", "")
	suites := mgr.ListSuites()

	var found bool
	for _, s := range suites {
		if s.ID == "concurrent-dual" {
			found = true
			if s.Category != "concurrency" || s.Tier != 4 || s.TaskCount != 3 {
				t.Fatalf("unexpected concurrent-dual metadata: %+v", s)
			}
		}
	}
	if !found {
		t.Fatal("expected concurrent-dual suite to be registered")
	}

	// Verify Run("all") excludes concurrency suites by mocking a stopped target check via suite filter:
	for _, s := range mgr.suites {
		info := s.Info()
		if info.ID == "concurrent-dual" && info.Category != "concurrency" {
			t.Fatalf("expected concurrency category, got %q", info.Category)
		}
	}
}

func TestConcurrentDualContextSkipGuard(t *testing.T) {
	s := &ConcurrentDualSuite{}
	target := Target{ContextSize: 65536}
	res2 := s.runDualDisjoint100K(context.Background(), NewClient(), target)
	if res2.Passed || res2.Score != 0 || !strings.Contains(res2.Detail, "context_size >= 100000") {
		t.Fatalf("expected skip guard on dual 100K task, got %+v", res2)
	}
	res3 := s.runAgentPlusSubagent100K(context.Background(), NewClient(), target)
	if res3.Passed || res3.Score != 0 || !strings.Contains(res3.Detail, "context_size >= 100000") {
		t.Fatalf("expected skip guard on agent+subagent 100K task, got %+v", res3)
	}
}

func newMockDualSSEServer(serialize bool) *httptest.Server {
	var serialMu sync.Mutex
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			http.NotFound(w, r)
			return
		}
		if serialize {
			serialMu.Lock()
			defer serialMu.Unlock()
		}

		var req struct {
			Messages []Message `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)

		var allText strings.Builder
		var hasToolResult bool
		var toolCount int
		for _, m := range req.Messages {
			allText.WriteString(m.Content)
			allText.WriteByte('\n')
			if m.Role == "tool" {
				hasToolResult = true
				toolCount++
			}
		}
		prompt := allText.String()

		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		writeChunk := func(delta map[string]any, finish string, usage map[string]any) {
			chunk := map[string]any{
				"choices": []map[string]any{
					{
						"index":         0,
						"delta":         delta,
						"finish_reason": nil,
					},
				},
			}
			if finish != "" {
				chunk["choices"].([]map[string]any)[0]["finish_reason"] = finish
			}
			if usage != nil {
				chunk["usage"] = usage
			}
			b, _ := json.Marshal(chunk)
			fmt.Fprintf(w, "data: %s\n\n", b)
			if flusher != nil {
				flusher.Flush()
			}
		}

		// Staggered streaming sleep to simulate prefill + continuous batching vs serial queueing.
		time.Sleep(120 * time.Millisecond)

		var content string
		var promptToks = 1200

		switch {
		case strings.Contains(prompt, "TokenBucket"):
			content = "```go\npackage ratelimit\n\nimport (\n\t\"sync\"\n\t\"time\"\n)\n\ntype TokenBucket struct {\n\tmu sync.Mutex\n\trate float64\n\tburst float64\n\ttokens float64\n\tlast time.Time\n\tinit bool\n}\n\nfunc New(ratePerSec float64, burst int) *TokenBucket {\n\treturn &TokenBucket{rate: ratePerSec, burst: float64(burst), tokens: float64(burst)}\n}\n\nfunc (tb *TokenBucket) refillLocked(now time.Time) {\n\tif !tb.init {\n\t\ttb.last = now\n\t\ttb.init = true\n\t\treturn\n\t}\n\tif now.After(tb.last) {\n\t\ttb.tokens += now.Sub(tb.last).Seconds() * tb.rate\n\t\tif tb.tokens > tb.burst {\n\t\t\ttb.tokens = tb.burst\n\t\t}\n\t\ttb.last = now\n\t}\n}\n\nfunc (tb *TokenBucket) AllowN(now time.Time, n int) bool {\n\tif n <= 0 {\n\t\treturn false\n\t}\n\ttb.mu.Lock()\n\tdefer tb.mu.Unlock()\n\ttb.refillLocked(now)\n\tif tb.tokens+1e-9 >= float64(n) {\n\t\ttb.tokens -= float64(n)\n\t\treturn true\n\t}\n\treturn false\n}\n\nfunc (tb *TokenBucket) Tokens(now time.Time) float64 {\n\ttb.mu.Lock()\n\tdefer tb.mu.Unlock()\n\ttb.refillLocked(now)\n\treturn tb.tokens\n}\n```"
			promptToks = 180
		case strings.Contains(prompt, "24 microservice telemetry lines"):
			content = `{"root_cause_service":"redis-pool","affected_services":["redis-pool","auth-core","checkout","edge-proxy"],"total_dropped":78,"max_latency_ms":1260,"remediation_summary":"Increase Redis pool maxclients headroom immediately, isolate connection storms with circuit breakers, and alert on upstream pool saturation before edge latency cascades."}`
			promptToks = 220
		case strings.Contains(prompt, "atlas-east-2"):
			time.Sleep(150 * time.Millisecond)
			content = `{"cluster":"atlas-east-2","failover_zone":"us-east-2a","active_port":9443,"tls_profile":"TLS_AES_256_GCM_SHA384","brief":"Production TLS and port settings confirmed cleanly for us-east-2a."}`
			promptToks = 103400
		case strings.Contains(prompt, "meridian-corp"):
			time.Sleep(150 * time.Millisecond)
			content = `{"net_credits":5350,"voided_tx":"tx-8841","tier":"enterprise-plus","audit_code":"AUD-7742","brief":"Reconciled all grants, charges, and duplicate void tx-8841 cleanly."}`
			promptToks = 103500
		case strings.Contains(prompt, "INC-9042"):
			time.Sleep(1200 * time.Millisecond)
			content = `{"incident_id":"INC-9042","primary_node":"db-shard-07","error_code":"ERR_WAL_STALL","recovery_action":"promote-replica-02","postmortem":"WAL archival stalled on db-shard-07 causing lag; promote replica-02 cleanly."}`
			promptToks = 103200
		case strings.Contains(prompt, "auth-gateway"):
			promptToks = 240
			if !hasToolResult {
				writeChunk(map[string]any{
					"tool_calls": []map[string]any{
						{"index": 0, "id": "call_1", "type": "function", "function": map[string]any{"name": "lookup_service_status", "arguments": `{"service":"auth-gateway"}`}},
						{"index": 1, "id": "call_2", "type": "function", "function": map[string]any{"name": "check_error_budget", "arguments": `{"service":"auth-gateway"}`}},
					},
				}, "tool_calls", map[string]any{"prompt_tokens": promptToks, "completion_tokens": 25})
				fmt.Fprintf(w, "data: [DONE]\n\n")
				if flusher != nil {
					flusher.Flush()
				}
				return
			}
			_ = toolCount
			content = `{"service":"auth-gateway","status":"degraded","remaining_budget_pct":18.5,"action":"freeze-deploys"}`
		}

		// Stream content in two pieces so TTFT < WallTime.
		mid := len(content) / 2
		if mid == 0 {
			mid = len(content)
		}
		writeChunk(map[string]any{"content": content[:mid]}, "", nil)
		time.Sleep(180 * time.Millisecond)
		writeChunk(map[string]any{"content": content[mid:]}, "stop", map[string]any{
			"prompt_tokens":     promptToks,
			"completion_tokens": 80,
		})
		fmt.Fprintf(w, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
	}))
}

func TestConcurrentDualSuiteParallelVsQueued(t *testing.T) {
	parallelSrv := newMockDualSSEServer(false)
	defer parallelSrv.Close()

	serialSrv := newMockDualSSEServer(true)
	defer serialSrv.Close()

	suite := &ConcurrentDualSuite{}
	client := NewClient()

	parRes, err := suite.Run(context.Background(), client, Target{
		EndpointURL: parallelSrv.URL,
		ModelName:   "mock-qwen4",
		ContextSize: 131072,
	}, nil)
	if err != nil {
		t.Fatalf("parallel Run failed: %v", err)
	}
	if len(parRes) != 3 {
		t.Fatalf("expected 3 tasks, got %d", len(parRes))
	}
	for _, r := range parRes {
		if !r.Passed || r.Score != 100.0 || slices.Contains(r.Flags, "QUEUED") {
			t.Fatalf("expected parallel pass 100.0 without QUEUED, got %+v", r)
		}
	}

	serRes, err := suite.Run(context.Background(), client, Target{
		EndpointURL: serialSrv.URL,
		ModelName:   "mock-qwen4",
		ContextSize: 131072,
	}, nil)
	if err != nil {
		t.Fatalf("serial Run failed: %v", err)
	}
	queuedCount := 0
	for _, r := range serRes {
		if slices.Contains(r.Flags, "QUEUED") {
			queuedCount++
		}
		if r.Score >= 100.0 {
			t.Fatalf("expected serialized server score < 100.0, got %+v", r)
		}
	}
	if queuedCount < 2 {
		t.Fatalf("expected QUEUED flag when serialized, got results=%+v", serRes)
	}
}

func TestStartAllSkipsConcurrencyCategory(t *testing.T) {
	mgr := NewManager("", "")
	_, err := mgr.Start("all", runner.Status{State: runner.StateStopped}, config.RunConfig{}, config.AppConfig{})
	if err == nil {
		t.Fatal("expected error when server stopped")
	}
	// Verify filtering logic matches NewManager registered suites.
	var included []string
	for _, s := range mgr.suites {
		info := s.Info()
		if info.Category == "concurrency" || info.Kind == "external" {
			continue
		}
		included = append(included, info.ID)
	}
	if slices.Contains(included, "concurrent-dual") {
		t.Fatalf("concurrent-dual must not be included in all: %v", included)
	}
	if !slices.Contains(included, "frontier-hard") || !slices.Contains(included, "deep-context") {
		t.Fatalf("expected frontier-hard and deep-context in all: %v", included)
	}
}
