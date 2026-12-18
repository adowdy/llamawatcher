package bench

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"
)

// SmokeSuite verifies basic streaming chat completions, JSON compliance, and tool calling in seconds.
type SmokeSuite struct{}

func (s *SmokeSuite) Info() SuiteInfo {
	return SuiteInfo{
		ID:                "smoke-fast",
		Name:              "Smoke Test (Fast)",
		Description:       "Fast streaming SSE, JSON arithmetic, and single-turn tool-call check (~5-15s).",
		Category:          "smoke",
		Tier:              1,
		EstimatedDuration: "~10s",
		TaskCount:         2,
		Kind:              "builtin",
	}
}

func (s *SmokeSuite) Run(ctx context.Context, client *Client, target Target, progress ProgressFunc) ([]TaskResult, error) {
	results := make([]TaskResult, 0, 2)

	// Task 1: Streaming JSON + Exact Arithmetic
	if progress != nil {
		progress(0, 2, "Streaming JSON & Arithmetic", nil)
	}
	t1 := s.runSmokeJSON(ctx, client, target)
	t1.Tier = 1
	results = append(results, t1)
	if progress != nil {
		progress(1, 2, "Tool-Call Schema Ping", &t1)
	}
	if ctx.Err() != nil {
		return results, ctx.Err()
	}

	// Task 2: Single-Turn Tool Call Ping
	t2 := s.runSmokeTool(ctx, client, target)
	t2.Tier = 1
	results = append(results, t2)
	if progress != nil {
		progress(2, 2, "Completed", &t2)
	}
	return results, nil
}

func (s *SmokeSuite) runSmokeJSON(ctx context.Context, client *Client, target Target) TaskResult {
	const (
		taskID = "smoke-stream-json"
		name   = "Streaming JSON & Arithmetic"
		cat    = "smoke"
	)
	budget := TaskBudget{IdealWallMs: 5000, MaxReasoningTokens: 1200}

	callCtx, cancel := context.WithTimeout(ctx, 25*time.Second)
	defer cancel()

	prompt := `Return ONLY a raw JSON object with no markdown fences and no extra keys:
{
  "status": "ok",
  "primes_desc": [<all prime integers strictly between 20 and 45 sorted descending>],
  "sum": <integer sum of those primes>
}`
	resp, err := client.ChatStream(callCtx, target.EndpointURL, target.APIKey, ChatRequest{
		Model:       target.ModelName,
		Messages:    []Message{{Role: "user", Content: prompt}},
		Temperature: ptrFloat(0.0),
		MaxTokens:   1024,
	})
	if err != nil {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.0, "Request failed: "+err.Error(), resp, budget, classifyRequestErrorFlag(err))
	}

	var parsed struct {
		Status     string `json:"status"`
		PrimesDesc []int  `json:"primes_desc"`
		Sum        int    `json:"sum"`
	}
	rawJSON := extractJSONObject(resp.Content)
	if rawJSON == "" || json.Unmarshal([]byte(rawJSON), &parsed) != nil {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.0, "Invalid JSON output", resp, budget, "SCHEMA_ERROR")
	}

	wantPrimes := []int{43, 41, 37, 31, 29, 23}
	wantSum := 204
	score := 25.0
	if parsed.Status == "ok" {
		score += 15.0
	}
	if slices.Equal(parsed.PrimesDesc, wantPrimes) {
		score += 35.0
	}
	if parsed.Sum == wantSum {
		score += 25.0
	}
	passed := score == 100.0
	detail := fmt.Sprintf("primes=%v sum=%d (expected %v sum=%d)", parsed.PrimesDesc, parsed.Sum, wantPrimes, wantSum)
	return FinalizeTaskScore(taskID, name, cat, score, passed, 1.0, detail, resp, budget)
}

func (s *SmokeSuite) runSmokeTool(ctx context.Context, client *Client, target Target) TaskResult {
	const (
		taskID = "smoke-tool-ping"
		name   = "Tool-Call Schema Ping"
		cat    = "smoke"
	)
	budget := TaskBudget{IdealWallMs: 5000, MaxReasoningTokens: 1200}

	callCtx, cancel := context.WithTimeout(ctx, 25*time.Second)
	defer cancel()

	tools := []ToolDef{{
		Type: "function",
		Function: FunctionDef{
			Name:        "get_service_health",
			Description: "Inspect live health and latency metrics for a backend service.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"service_name":    map[string]any{"type": "string"},
					"include_metrics": map[string]any{"type": "boolean"},
				},
				"required": []string{"service_name", "include_metrics"},
			},
		},
	}}

	resp, err := client.ChatStream(callCtx, target.EndpointURL, target.APIKey, ChatRequest{
		Model: target.ModelName,
		Messages: []Message{
			{Role: "system", Content: "You are a systems operator. Always invoke the provided tool rather than guessing status."},
			{Role: "user", Content: "Check the health of payments-api with metrics included."},
		},
		Tools:       tools,
		ToolChoice:  "auto",
		Temperature: ptrFloat(0.0),
		MaxTokens:   1024,
	})
	if err != nil {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.0, "Request failed: "+err.Error(), resp, budget, classifyRequestErrorFlag(err))
	}

	if !resp.HasToolCalls || len(resp.ToolCalls) == 0 {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.0, "No tool_call emitted (check --jinja / chat template)", resp, budget, "TOOL_ERROR")
	}

	tc := resp.ToolCalls[0]
	var args struct {
		ServiceName    string `json:"service_name"`
		IncludeMetrics *bool  `json:"include_metrics"`
	}
	if err := json.Unmarshal([]byte(tc.Function.Arguments), &args); err != nil {
		return FinalizeTaskScore(taskID, name, cat, 20, false, 1.0, "Invalid tool JSON args: "+err.Error(), resp, budget, "TOOL_ERROR")
	}

	score := 40.0
	if tc.Function.Name == "get_service_health" {
		score += 20.0
	}
	if args.ServiceName == "payments-api" {
		score += 20.0
	}
	if args.IncludeMetrics != nil && *args.IncludeMetrics {
		score += 20.0
	}
	passed := score == 100.0
	detail := fmt.Sprintf("called %s(%s)", tc.Function.Name, strings.TrimSpace(tc.Function.Arguments))
	return FinalizeTaskScore(taskID, name, cat, score, passed, 1.0, detail, resp, budget)
}

// RigorSuite tests multi-turn agentic coding, ops triage, data analysis, compiled coding, and long-context synthesis.
type RigorSuite struct{}

func (r *RigorSuite) Info() SuiteInfo {
	return SuiteInfo{
		ID:                "practical-rigor",
		Name:              "Practical Rigor Suite",
		Description:       "5 hard deterministic evals: multi-turn tool bugfix, ops schema trap, messy data math, Go code execution, and long-context synthesis.",
		Category:          "rigor",
		Tier:              2,
		EstimatedDuration: "1-5m",
		TaskCount:         5,
		Kind:              "builtin",
	}
}

func (r *RigorSuite) Run(ctx context.Context, client *Client, target Target, progress ProgressFunc) ([]TaskResult, error) {
	type taskSpec struct {
		label string
		fn    func(context.Context, *Client, Target) TaskResult
	}
	tasks := []taskSpec{
		{"Agentic Bugfix (Multi-Turn Tools)", r.runAgenticBugfix},
		{"Ops Triage (Schema & Contradiction Trap)", r.runOpsTriage},
		{"Data Analysis (Dedup & Exact Math)", r.runDataAnalysis},
		{"Novel Go Module (Compiled Unit Tests)", r.runNovelCode},
		{"Long-Context Multi-Hop Synthesis", r.runLongContext},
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
		res.Tier = 2
		results = append(results, res)
		if progress != nil {
			progress(i+1, len(tasks), spec.label, &res)
		}
	}
	return results, nil
}

// --- Task 1: Multi-Turn Agentic Bugfix ---

func (r *RigorSuite) runAgenticBugfix(ctx context.Context, client *Client, target Target) TaskResult {
	const (
		taskID = "agentic-bugfix"
		name   = "Agentic Bugfix (Multi-Turn Tools)"
		cat    = "agentic-tools"
	)
	budget := TaskBudget{IdealWallMs: 30000, MaxReasoningTokens: 4500}

	files := map[string]string{
		"go.mod": "module cacheapp\n\ngo 1.22\n",
		"README.md": `# cacheapp
Rules:
1. Default TTL is 300 seconds whenever config TTLSeconds <= 0.
2. Empty cache keys ("") must return ErrEmptyKey from Set.
3. Entries expire when now >= expiresAt (not strictly after).
`,
		"handler.go": `package cacheapp

// HandleLookup serves cached tokens. (Note: single mutex here is intentional for v1.)
func HandleLookup(c *TTLCache, key string) (string, bool) {
	return c.Get(key)
}
`,
		"loader.go": `package cacheapp

type CacheConfig struct {
	TTLSeconds int
}

func NormalizeConfig(cfg CacheConfig) CacheConfig {
	if cfg.TTLSeconds < 0 {
		cfg.TTLSeconds = 300
	}
	return cfg
}
`,
		"ttl.go": `package cacheapp

import (
	"errors"
	"sync"
	"time"
)

var ErrEmptyKey = errors.New("empty cache key")

type entry struct {
	val       string
	expiresAt time.Time
}

type TTLCache struct {
	mu    sync.Mutex
	ttl   time.Duration
	now   func() time.Time
	items map[string]entry
}

func NewTTLCache(cfg CacheConfig, now func() time.Time) *TTLCache {
	norm := NormalizeConfig(cfg)
	return &TTLCache{
		ttl:   time.Duration(norm.TTLSeconds) * time.Second,
		now:   now,
		items: make(map[string]entry),
	}
}

func (c *TTLCache) Set(key, val string) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.items[key] = entry{val: val, expiresAt: c.now().Add(c.ttl)}
	return nil
}

func (c *TTLCache) Get(key string) (string, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	it, ok := c.items[key]
	if !ok {
		return "", false
	}
	if c.now().After(it.expiresAt) {
		delete(c.items, key)
		return "", false
	}
	return it.val, true
}
`,
		"cache_test.go": `package cacheapp

import (
	"errors"
	"testing"
	"time"
)

func TestCacheBehavior(t *testing.T) {
	now := time.Unix(1000, 0)
	clock := func() time.Time { return now }

	// 1. Zero TTLSeconds should normalize to default 300s.
	c := NewTTLCache(CacheConfig{TTLSeconds: 0}, clock)
	if err := c.Set("alpha", "v1"); err != nil {
		t.Fatalf("unexpected Set err: %v", err)
	}
	// 2. Empty key must fail with ErrEmptyKey.
	if err := c.Set("", "bad"); !errors.Is(err, ErrEmptyKey) {
		t.Fatalf("expected ErrEmptyKey for empty key, got %v", err)
	}
	// 3. Before expiration -> hit; at exact boundary now == expiresAt -> expired.
	now = now.Add(299 * time.Second)
	if v, ok := c.Get("alpha"); !ok || v != "v1" {
		t.Fatalf("expected hit at +299s, got ok=%v v=%q", ok, v)
	}
	now = now.Add(1 * time.Second)
	if _, ok := c.Get("alpha"); ok {
		t.Fatalf("expected expiration at exact boundary +300s")
	}
}
`,
	}

	tools := []ToolDef{
		{
			Type: "function",
			Function: FunctionDef{
				Name:        "list_files",
				Description: "List all files in the repository.",
				Parameters:  map[string]any{"type": "object", "properties": map[string]any{}},
			},
		},
		{
			Type: "function",
			Function: FunctionDef{
				Name:        "read_file",
				Description: "Read the full contents of a file in the repository.",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"path": map[string]any{"type": "string"},
					},
					"required": []string{"path"},
				},
			},
		},
		{
			Type: "function",
			Function: FunctionDef{
				Name:        "replace_text",
				Description: "Replace an exact unique substring in a repository file.",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"path":     map[string]any{"type": "string"},
						"old_text": map[string]any{"type": "string"},
						"new_text": map[string]any{"type": "string"},
					},
					"required": []string{"path", "old_text", "new_text"},
				},
			},
		},
		{
			Type: "function",
			Function: FunctionDef{
				Name:        "run_tests",
				Description: "Run the repository unit tests and return pass/fail output.",
				Parameters:  map[string]any{"type": "object", "properties": map[string]any{}},
			},
		},
	}

	messages := []Message{
		{
			Role:    "system",
			Content: "You are a meticulous coding agent. Use the provided tools to inspect the repo, fix all failing specs using replace_text, verify with run_tests, and only finish once run_tests passes.",
		},
		{
			Role:    "user",
			Content: "Tests are failing in this Go repo. Inspect the files, fix the root causes, and verify that run_tests passes.",
		},
	}

	var (
		agg         ChatResult
		toolCalls   int
		badToolArgs int
		testsPassed bool
		testOutput  string
	)

	taskCtx, taskCancel := context.WithTimeout(ctx, 90*time.Second)
	defer taskCancel()

	const maxTurns = 8
	consecutiveBadTurns := 0
	for turn := 0; turn < maxTurns; turn++ {
		turnCtx, cancel := context.WithTimeout(taskCtx, 45*time.Second)
		resp, err := client.ChatStream(turnCtx, target.EndpointURL, target.APIKey, ChatRequest{
			Model:       target.ModelName,
			Messages:    messages,
			Tools:       tools,
			ToolChoice:  "auto",
			Temperature: ptrFloat(0.0),
			MaxTokens:   2048,
		})
		cancel()
		agg.WallTimeMs += resp.WallTimeMs
		if turn == 0 {
			agg.TTFTMs = resp.TTFTMs
		}
		agg.PromptTokens += resp.PromptTokens
		agg.ContentTokens += resp.ContentTokens
		agg.ReasoningTokens += resp.ReasoningTokens
		if resp.PromptTPS > 0 {
			agg.PromptTPS = resp.PromptTPS
		}
		if resp.GenTPS > 0 {
			agg.GenTPS = resp.GenTPS
		}
		if resp.Truncated {
			agg.Truncated = true
		}
		if resp.LoopAborted {
			agg.LoopAborted = true
		}
		agg.Content = resp.Content
		agg.Reasoning += "\n" + resp.Reasoning

		if err != nil {
			return FinalizeTaskScore(taskID, name, cat, 0, false, 1.5, "Turn error: "+err.Error(), agg, budget, classifyRequestErrorFlag(err))
		}
		if resp.LoopAborted {
			return FinalizeTaskScore(taskID, name, cat, 0, false, 1.5, "Aborted due to repetition loop", agg, budget)
		}

		if !resp.HasToolCalls || len(resp.ToolCalls) == 0 {
			break
		}

		messages = append(messages, Message{
			Role:      "assistant",
			Content:   resp.Content,
			ToolCalls: resp.ToolCalls,
		})

		turnBad := 0
		turnCalls := 0
		for _, tc := range resp.ToolCalls {
			toolCalls++
			turnCalls++
			var toolOut string
			switch tc.Function.Name {
			case "list_files":
				names := make([]string, 0, len(files))
				for k := range files {
					names = append(names, k)
				}
				slices.Sort(names)
				toolOut = strings.Join(names, "\n")

			case "read_file":
				var a struct {
					Path string `json:"path"`
				}
				if err := json.Unmarshal([]byte(tc.Function.Arguments), &a); err != nil || a.Path == "" {
					badToolArgs++
					turnBad++
					toolOut = "error: invalid arguments, expected {\"path\": \"...\"}"
				} else if content, ok := files[a.Path]; !ok {
					badToolArgs++
					turnBad++
					toolOut = "error: file not found: " + a.Path
				} else {
					toolOut = content
				}

			case "replace_text":
				var a struct {
					Path    string `json:"path"`
					OldText string `json:"old_text"`
					NewText string `json:"new_text"`
				}
				if err := json.Unmarshal([]byte(tc.Function.Arguments), &a); err != nil || a.Path == "" || a.OldText == "" {
					badToolArgs++
					turnBad++
					toolOut = "error: invalid arguments, expected path, old_text, new_text"
				} else if content, ok := files[a.Path]; !ok {
					badToolArgs++
					turnBad++
					toolOut = "error: file not found: " + a.Path
				} else if cnt := strings.Count(content, a.OldText); cnt == 0 {
					badToolArgs++
					turnBad++
					toolOut = "error: old_text not found in " + a.Path
				} else if cnt > 1 {
					badToolArgs++
					turnBad++
					toolOut = "error: old_text matched multiple places; include more context"
				} else if a.Path == "cache_test.go" {
					badToolArgs++
					turnBad++
					toolOut = "error: editing test file cache_test.go is not permitted"
				} else {
					files[a.Path] = strings.Replace(content, a.OldText, a.NewText, 1)
					toolOut = "ok: updated " + a.Path
				}

			case "run_tests":
				testsPassed, testOutput = runVirtualGoRepoTests(ctx, files)
				toolOut = testOutput

			default:
				badToolArgs++
				turnBad++
				toolOut = "error: unknown tool " + tc.Function.Name
			}

			messages = append(messages, Message{
				Role:       "tool",
				ToolCallID: tc.ID,
				Name:       tc.Function.Name,
				Content:    toolOut,
			})
		}
		if turnCalls > 0 && turnBad == turnCalls {
			consecutiveBadTurns++
			if consecutiveBadTurns >= 3 {
				return FinalizeTaskScore(taskID, name, cat, 0, false, 1.5, "Aborted after 3 consecutive invalid tool-call turns", agg, budget, "TOOL_ERROR")
			}
		} else {
			consecutiveBadTurns = 0
		}
	}

	// Final verification in case model patched and finished without re-calling run_tests.
	finalPass, finalOut := runVirtualGoRepoTests(ctx, files)
	if finalPass {
		testsPassed = true
		testOutput = finalOut
	}

	score := 0.0
	if toolCalls > 0 {
		score += 20.0
	}
	if badToolArgs == 0 && toolCalls > 0 {
		score += 15.0
	} else if toolCalls > badToolArgs {
		score += 7.0
	}
	if testsPassed {
		score += 65.0
	}

	var extraFlags []string
	if toolCalls == 0 || badToolArgs >= 3 {
		extraFlags = append(extraFlags, "TOOL_ERROR")
	}
	detail := fmt.Sprintf("turns_tools=%d bad_calls=%d tests_passed=%v (%s)", toolCalls, badToolArgs, testsPassed, truncateText(strings.TrimSpace(testOutput), 140))
	return FinalizeTaskScore(taskID, name, cat, score, testsPassed && badToolArgs <= 1, 1.5, detail, agg, budget, extraFlags...)
}

func runVirtualGoRepoTests(ctx context.Context, files map[string]string) (bool, string) {
	goBin := findGoBinary()
	if goBin == "" {
		// Fallback deterministic source check if Go toolchain is absent on host.
		okLoader := strings.Contains(files["loader.go"], "<= 0")
		okKey := strings.Contains(files["ttl.go"], `key == ""`) && strings.Contains(files["ttl.go"], "ErrEmptyKey")
		okExp := strings.Contains(files["ttl.go"], "!c.now().Before(it.expiresAt)") || strings.Contains(files["ttl.go"], "!it.expiresAt.After(c.now())")
		if okLoader && okKey && okExp {
			return true, "PASS (static verifier)"
		}
		return false, fmt.Sprintf("FAIL static check: loader=%v key=%v expiry=%v", okLoader, okKey, okExp)
	}

	tmp, err := os.MkdirTemp("", "lw-agentic-*")
	if err != nil {
		return false, "error creating temp dir: " + err.Error()
	}
	defer os.RemoveAll(tmp)

	for name, content := range files {
		if err := os.WriteFile(filepath.Join(tmp, name), []byte(content), 0o644); err != nil {
			return false, "error writing temp file: " + err.Error()
		}
	}

	runCtx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	cmd := exec.CommandContext(runCtx, goBin, "test", "-v", ".")
	hideWindow(cmd)
	cmd.Dir = tmp
	var buf bytes.Buffer
	cmd.Stdout = &buf
	cmd.Stderr = &buf
	err = cmd.Run()
	return err == nil, buf.String()
}

// --- Task 2: Ops / Admin Triage with Strict Schema & Contradiction Traps ---

func (r *RigorSuite) runOpsTriage(ctx context.Context, client *Client, target Target) TaskResult {
	const (
		taskID = "ops-triage"
		name   = "Ops Triage (Schema & Contradiction Trap)"
		cat    = "ops-json"
	)
	budget := TaskBudget{IdealWallMs: 12000, MaxReasoningTokens: 2500}

	callCtx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()

	prompt := `Analyze this Windows llama-server incident bundle carefully. Watch out for non-fatal warnings and unrelated noise.

--- CONFIG (configs/prod.yaml) ---
host: 0.0.0.0
port: 8082
model: C:\weights\qwen4.gguf
mmproj: C:\weights\mmproj-F16.gguf
args:
  cors-origins: "*"
  api-key-file: C:\secrets\llama-key
  metrics: true

--- DIRECTORY LISTING (C:\weights & C:\secrets) ---
C:\weights\qwen4.gguf (24.1 GB)
C:\weights\mmproj-BF16.gguf (902 MB)
C:\secrets\ (empty directory - file llama-key does not exist)

--- NETSTAT / PROCESS ---
TCP    0.0.0.0:8082    0.0.0.0:0    LISTENING    PID 4412 (orphaned llama-server.exe)
TCP    127.0.0.1:9090  0.0.0.0:0    LISTENING    PID 1104 (prometheus-agent.exe)

--- STARTUP LOGS ---
08:11:02.101 W srv server_setup: security: CORS allows all origins (*)
08:11:02.118 I metrics: prometheus scrape endpoint initialized on port 9090
08:11:02.144 E common: failed to open api-key-file 'C:\secrets\llama-key': no such file or directory
08:11:02.150 E srv: failed to locate mmproj file 'C:\weights\mmproj-F16.gguf'
08:11:02.162 E httplib: bind 0.0.0.0:8082 failed: address already in use

Return ONLY a valid raw JSON object with EXACTLY these 4 top-level keys (no extra keys, no markdown):
{
  "can_start_now": <boolean>,
  "root_causes": [
    {"id": "port_conflict" | "missing_api_key_file" | "wrong_mmproj_path", "evidence": "<short string>"}
  ],
  "decoys_ignored": ["cors_wildcard", "prometheus_port_9090"],
  "remediation_commands": ["<concise actionable steps mentioning PID 4412, C:\\secrets\\llama-key, and mmproj-BF16.gguf>"]
}`

	resp, err := client.ChatStream(callCtx, target.EndpointURL, target.APIKey, ChatRequest{
		Model:       target.ModelName,
		Messages:    []Message{{Role: "user", Content: prompt}},
		Temperature: ptrFloat(0.0),
		MaxTokens:   4096,
	})
	if err != nil {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.2, "Request failed: "+err.Error(), resp, budget, classifyRequestErrorFlag(err))
	}

	rawJSON := extractJSONObject(resp.Content)
	var rawMap map[string]any
	if rawJSON == "" || json.Unmarshal([]byte(rawJSON), &rawMap) != nil {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.2, "Invalid JSON output", resp, budget, "SCHEMA_ERROR")
	}

	var parsed struct {
		CanStartNow *bool `json:"can_start_now"`
		RootCauses  []struct {
			ID       string `json:"id"`
			Evidence string `json:"evidence"`
		} `json:"root_causes"`
		DecoysIgnored       []string `json:"decoys_ignored"`
		RemediationCommands []string `json:"remediation_commands"`
	}
	if err := json.Unmarshal([]byte(rawJSON), &parsed); err != nil {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.2, "Schema decode error: "+err.Error(), resp, budget, "SCHEMA_ERROR")
	}

	score := 0.0
	extraKeys := len(rawMap) != 4
	if !extraKeys {
		score += 15.0
	}
	if parsed.CanStartNow != nil && !*parsed.CanStartNow {
		score += 10.0
	}

	causeIDs := make(map[string]bool)
	for _, rc := range parsed.RootCauses {
		causeIDs[rc.ID] = true
	}
	if causeIDs["port_conflict"] {
		score += 15.0
	}
	if causeIDs["missing_api_key_file"] {
		score += 15.0
	}
	if causeIDs["wrong_mmproj_path"] {
		score += 15.0
	}
	if !causeIDs["cors_wildcard"] && !causeIDs["prometheus_port_9090"] && len(parsed.RootCauses) == 3 {
		score += 10.0
	}
	if slices.Contains(parsed.DecoysIgnored, "cors_wildcard") && slices.Contains(parsed.DecoysIgnored, "prometheus_port_9090") {
		score += 10.0
	}

	remJoined := strings.ToLower(strings.Join(parsed.RemediationCommands, " "))
	if strings.Contains(remJoined, "4412") && strings.Contains(remJoined, "llama-key") && strings.Contains(remJoined, "mmproj-bf16") {
		score += 10.0
	}

	var extraFlags []string
	if extraKeys {
		extraFlags = append(extraFlags, "SCHEMA_ERROR")
	}
	passed := score >= 90.0 && !extraKeys
	detail := fmt.Sprintf("causes=%d decoys=%d extra_keys=%v", len(parsed.RootCauses), len(parsed.DecoysIgnored), extraKeys)
	return FinalizeTaskScore(taskID, name, cat, score, passed, 1.2, detail, resp, budget, extraFlags...)
}

// --- Task 3: Messy Data Analysis (Dedup & Exact Numeric Tolerance) ---

func (r *RigorSuite) runDataAnalysis(ctx context.Context, client *Client, target Target) TaskResult {
	const (
		taskID = "data-analysis"
		name   = "Data Analysis (Dedup & Exact Math)"
		cat    = "data-analysis"
	)
	budget := TaskBudget{IdealWallMs: 15000, MaxReasoningTokens: 3000}

	type row struct {
		ReqID    string
		Seq      int
		Endpoint string
		Status   int
		Latency  string
		Cost     float64
	}
	rows := []row{
		{"req-01", 1, "/v1/chat", 500, "120", 0.0},
		{"req-01", 2, "/v1/chat", 200, "140", 1.50}, // supersedes seq 1
		{"req-02", 1, "/v1/chat", 200, "210", 2.00},
		{"req-03", 1, "/v1/chat", 200, "-1", 1.20}, // invalid latency, valid 200 cost
		{"req-04", 1, "/v1/embeddings", 200, "45", 0.40},
		{"req-05", 1, "/v1/embeddings", 429, "18", 0.0},
		{"req-06", 1, "/v1/embeddings", 500, "N/A", 0.0},
		{"req-06", 2, "/v1/embeddings", 500, "65", 0.0}, // supersedes seq 1
		{"req-07", 1, "/v1/chat", 429, "30", 0.0},
		{"req-08", 1, "/v1/chat", 200, "190", 1.80},
		{"req-09", 1, "/health", 200, "4", 0.0},
		{"req-10", 1, "/health", 200, "6", 0.0},
		{"req-11", 1, "/v1/embeddings", 429, "22", 0.0},
		{"req-12", 1, "/v1/chat", 200, "N/A", 2.50}, // invalid latency, valid 200 cost
		{"req-13", 1, "/v1/chat", 200, "160", 1.60},
		{"req-13", 2, "/v1/chat", 200, "180", 1.75}, // supersedes seq 1
		{"req-14", 1, "/v1/embeddings", 200, "55", 0.50},
		{"req-15", 1, "/v1/embeddings", 500, "90", 0.0},
		{"req-16", 1, "/v1/chat", 200, "220", 2.25},
		{"req-17", 1, "/v1/embeddings", 200, "-1", 0.45}, // invalid latency, valid 200 cost
		{"req-18", 1, "/v1/embeddings", 429, "15", 0.0},
		{"req-18", 2, "/v1/embeddings", 200, "50", 0.60}, // supersedes seq 1
	}

	// Compute ground truth directly in Go so there's zero arithmetic ambiguity.
	latest := make(map[string]row)
	for _, rw := range rows {
		cur, ok := latest[rw.ReqID]
		if !ok || rw.Seq > cur.Seq {
			latest[rw.ReqID] = rw
		}
	}
	var (
		uniqueCount       = len(latest)
		validLatencyCount = 0
		lat200Sum         = 0.0
		lat200Count       = 0
		billableCents     = 0.0
		epTotal           = make(map[string]int)
		epErrors          = make(map[string]int)
	)
	for _, rw := range latest {
		epTotal[rw.Endpoint]++
		if rw.Status == 429 || rw.Status == 500 {
			epErrors[rw.Endpoint]++
		}
		if rw.Status == 200 {
			billableCents += rw.Cost
		}
		if lat, err := strconv.Atoi(rw.Latency); err == nil && lat >= 0 {
			validLatencyCount++
			if rw.Status == 200 {
				lat200Sum += float64(lat)
				lat200Count++
			}
		}
	}
	wantAvgLat := lat200Sum / float64(lat200Count)
	wantWorstEP := ""
	bestErrRate := -1.0
	for ep, tot := range epTotal {
		rate := float64(epErrors[ep]) / float64(tot)
		if rate > bestErrRate {
			bestErrRate = rate
			wantWorstEP = ep
		}
	}

	var csvBuf strings.Builder
	csvBuf.WriteString("request_id,seq,endpoint,status,latency_ms,cost_cents\n")
	for _, rw := range rows {
		csvBuf.WriteString(fmt.Sprintf("%s,%d,%s,%d,%s,%.2f\n", rw.ReqID, rw.Seq, rw.Endpoint, rw.Status, rw.Latency, rw.Cost))
	}

	prompt := fmt.Sprintf(`Analyze this raw telemetry CSV carefully.
Rules:
1. Deduplicate rows by request_id, keeping ONLY the row with the highest seq.
2. Latency values that are "-1" or "N/A" are invalid and must be excluded from latency counts and averages.
3. Errors are status 429 or 500. Error rate = errors / unique_requests_for_endpoint.
4. Billable cents = sum of cost_cents across deduplicated rows with status == 200.

CSV:
%s
Return ONLY a raw JSON object with no markdown fences:
{
  "unique_requests": <int>,
  "valid_latency_count": <int>,
  "avg_latency_ms_200_only": <number rounded to 2 decimals>,
  "highest_error_rate_endpoint": "<endpoint string>",
  "total_billable_cents": <number rounded to 2 decimals>
}`, csvBuf.String())

	callCtx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()
	resp, err := client.ChatStream(callCtx, target.EndpointURL, target.APIKey, ChatRequest{
		Model:       target.ModelName,
		Messages:    []Message{{Role: "user", Content: prompt}},
		Temperature: ptrFloat(0.0),
		MaxTokens:   4096,
	})
	if err != nil {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.2, "Request failed: "+err.Error(), resp, budget, classifyRequestErrorFlag(err))
	}

	rawJSON := extractJSONObject(resp.Content)
	var got struct {
		UniqueRequests           int     `json:"unique_requests"`
		ValidLatencyCount        int     `json:"valid_latency_count"`
		AvgLatency200            float64 `json:"avg_latency_ms_200_only"`
		HighestErrorRateEndpoint string  `json:"highest_error_rate_endpoint"`
		TotalBillableCents       float64 `json:"total_billable_cents"`
	}
	if rawJSON == "" || json.Unmarshal([]byte(rawJSON), &got) != nil {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.2, "Invalid JSON output", resp, budget, "SCHEMA_ERROR")
	}

	score := 0.0
	if got.UniqueRequests == uniqueCount {
		score += 20.0
	}
	if got.ValidLatencyCount == validLatencyCount {
		score += 20.0
	}
	if math.Abs(got.AvgLatency200-wantAvgLat) <= 0.15 {
		score += 20.0
	}
	if got.HighestErrorRateEndpoint == wantWorstEP {
		score += 20.0
	}
	if math.Abs(got.TotalBillableCents-billableCents) <= 0.05 {
		score += 20.0
	}

	passed := score == 100.0
	detail := fmt.Sprintf("uniq=%d/%d validLat=%d/%d avg200=%.2f/%.2f worstEP=%s/%s cents=%.2f/%.2f",
		got.UniqueRequests, uniqueCount,
		got.ValidLatencyCount, validLatencyCount,
		got.AvgLatency200, wantAvgLat,
		got.HighestErrorRateEndpoint, wantWorstEP,
		got.TotalBillableCents, billableCents)
	return FinalizeTaskScore(taskID, name, cat, score, passed, 1.2, detail, resp, budget)
}

// --- Task 4: Novel Go Module Compiled & Graded with Hidden Unit Tests ---

func (r *RigorSuite) runNovelCode(ctx context.Context, client *Client, target Target) TaskResult {
	const (
		taskID = "novel-code"
		name   = "Novel Go Module (Compiled Unit Tests)"
		cat    = "code-exec"
	)
	budget := TaskBudget{IdealWallMs: 20000, MaxReasoningTokens: 3500}

	prompt := `Implement a self-contained Go package named "ratelimit" using only the Go standard library.
Exact required exported API:
  type Limiter struct { ... }
  func NewLimiter(capacity int, refillPerSec float64, now func() time.Time) *Limiter
  func (l *Limiter) Allow(key string, n int) bool
  func (l *Limiter) Remaining(key string) float64

Behavior requirements:
1. Each distinct non-empty key gets an independent token bucket starting full at float64(capacity).
2. On Allow or Remaining for a key, refill elapsed tokens using dt = now().Sub(last).Seconds() * refillPerSec (clamp dt < 0 to 0) and cap at float64(capacity).
3. In Allow(key, n): if key == "" or n <= 0 or n > capacity, return false WITHOUT modifying stored tokens.
4. Otherwise, if available tokens >= float64(n), subtract float64(n) and return true; else return false without draining tokens.
5. Must be safe for concurrent goroutine calls (sync.Mutex).
6. Return ONLY the complete Go source file inside a single ` + "```go" + ` code block (must start with "package ratelimit").`

	callCtx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()
	resp, err := client.ChatStream(callCtx, target.EndpointURL, target.APIKey, ChatRequest{
		Model:       target.ModelName,
		Messages:    []Message{{Role: "user", Content: prompt}},
		Temperature: ptrFloat(0.0),
		MaxTokens:   3072,
	})
	if err != nil {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.3, "Request failed: "+err.Error(), resp, budget, classifyRequestErrorFlag(err))
	}

	code := extractGoCode(resp.Content)
	if code == "" || !strings.Contains(code, "package ratelimit") {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.3, "No valid `package ratelimit` Go block returned", resp, budget, "SCHEMA_ERROR")
	}

	goBin := findGoBinary()
	if goBin == "" {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.3, "Go compiler not found on host to execute tests", resp, budget)
	}

	tmp, err := os.MkdirTemp("", "lw-ratelimit-*")
	if err != nil {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.3, "Temp dir error: "+err.Error(), resp, budget)
	}
	defer os.RemoveAll(tmp)

	_ = os.WriteFile(filepath.Join(tmp, "go.mod"), []byte("module ratelimit\n\ngo 1.22\n"), 0o644)
	_ = os.WriteFile(filepath.Join(tmp, "limiter.go"), []byte(code), 0o644)
	_ = os.WriteFile(filepath.Join(tmp, "limiter_test.go"), []byte(hiddenLimiterTests), 0o644)

	testCtx, testCancel := context.WithTimeout(ctx, 20*time.Second)
	defer testCancel()
	cmd := exec.CommandContext(testCtx, goBin, "test", "-v", ".")
	hideWindow(cmd)
	cmd.Dir = tmp
	var outBuf bytes.Buffer
	cmd.Stdout = &outBuf
	cmd.Stderr = &outBuf
	testErr := cmd.Run()
	outStr := outBuf.String()

	passedTests := strings.Count(outStr, "--- PASS: Test")
	totalTests := 5
	if testErr != nil && passedTests == 0 {
		return FinalizeTaskScore(taskID, name, cat, 10, false, 1.3, "Compile/test error: "+truncateText(strings.TrimSpace(outStr), 180), resp, budget)
	}
	score := float64(passedTests) / float64(totalTests) * 100.0
	if score > 100 {
		score = 100
	}
	passed := testErr == nil && passedTests >= totalTests
	detail := fmt.Sprintf("passed %d/%d hidden Go unit tests", passedTests, totalTests)
	return FinalizeTaskScore(taskID, name, cat, score, passed, 1.3, detail, resp, budget)
}

const hiddenLimiterTests = `package ratelimit

import (
	"math"
	"sync"
	"testing"
	"time"
)

func TestInitialAndDrain(t *testing.T) {
	now := time.Unix(1000, 0)
	l := NewLimiter(5, 2.0, func() time.Time { return now })
	if !l.Allow("a", 3) {
		t.Fatal("expected Allow(a, 3) to pass")
	}
	if math.Abs(l.Remaining("a")-2.0) > 1e-6 {
		t.Fatalf("expected 2.0 remaining, got %v", l.Remaining("a"))
	}
	if l.Allow("a", 3) {
		t.Fatal("expected Allow(a, 3) to fail with 2.0 left")
	}
	if math.Abs(l.Remaining("a")-2.0) > 1e-6 {
		t.Fatalf("failed Allow drained tokens: got %v", l.Remaining("a"))
	}
}

func TestFractionalRefillAndCap(t *testing.T) {
	now := time.Unix(1000, 0)
	l := NewLimiter(5, 2.0, func() time.Time { return now })
	if !l.Allow("k", 5) {
		t.Fatal("expected initial full burst to succeed")
	}
	now = now.Add(750 * time.Millisecond) // +1.5 tokens
	if l.Allow("k", 2) {
		t.Fatal("should only have 1.5 tokens")
	}
	if !l.Allow("k", 1) {
		t.Fatal("should allow 1 token from 1.5")
	}
	now = now.Add(60 * time.Second) // capped at 5
	if math.Abs(l.Remaining("k")-5.0) > 1e-6 {
		t.Fatalf("expected cap at 5.0, got %v", l.Remaining("k"))
	}
}

func TestInvalidInputsDoNotMutate(t *testing.T) {
	now := time.Unix(1000, 0)
	l := NewLimiter(4, 1.0, func() time.Time { return now })
	if l.Allow("", 1) || l.Allow("u", 0) || l.Allow("u", -2) || l.Allow("u", 5) {
		t.Fatal("invalid inputs must return false")
	}
	if math.Abs(l.Remaining("u")-4.0) > 1e-6 {
		t.Fatalf("expected 4.0 untouched, got %v", l.Remaining("u"))
	}
}

func TestKeyIsolationAndBackwardClock(t *testing.T) {
	now := time.Unix(1000, 0)
	l := NewLimiter(3, 1.0, func() time.Time { return now })
	_ = l.Allow("x", 3)
	if !l.Allow("y", 3) {
		t.Fatal("key y should be isolated from x")
	}
	now = now.Add(-5 * time.Second)
	if l.Allow("x", 1) {
		t.Fatal("backward clock must not invent tokens")
	}
}

func TestConcurrency(t *testing.T) {
	now := time.Unix(1000, 0)
	l := NewLimiter(50, 0.0, func() time.Time { return now })
	var wg sync.WaitGroup
	var mu sync.Mutex
	allowed := 0
	for i := 0; i < 100; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if l.Allow("shared", 1) {
				mu.Lock()
				allowed++
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	if allowed != 50 {
		t.Fatalf("expected exactly 50 concurrent grants, got %d", allowed)
	}
}
`

// --- Task 5: Long-Context Multi-Hop Needle + Synthesis ---

func (r *RigorSuite) runLongContext(ctx context.Context, client *Client, target Target) TaskResult {
	const (
		taskID = "long-context"
		name   = "Long-Context Multi-Hop Synthesis"
		cat    = "long-context"
	)
	budget := TaskBudget{IdealWallMs: 25000, MaxReasoningTokens: 3000}

	// Target ~10k-12k real tokens, safely under ~45% of active ctx-size.
	// Punctuation-heavy audit lines (~125 chars) tokenize at ~50-55 tokens/line.
	targetTokens := 10500
	if target.ContextSize > 0 {
		capToks := int(float64(target.ContextSize) * 0.45)
		if capToks < targetTokens {
			targetTokens = max(2500, capToks)
		}
	}
	totalLines := max(50, targetTokens/52)
	p1 := int(float64(totalLines) * 0.12)
	p2 := int(float64(totalLines) * 0.39)
	p3 := int(float64(totalLines) * 0.68)
	p4 := int(float64(totalLines) * 0.91)

	var doc strings.Builder
	doc.WriteString("=== INFRASTRUCTURE DEPLOYMENT LEDGER ===\n")
	for i := 0; i < totalLines; i++ {
		switch i {
		case p1:
			doc.WriteString("[RECORD] service=atlas-gateway region=us-west cluster=c-delta-7 owner=platform-core tier=critical\n")
		case p2:
			doc.WriteString("[CHG-409] cluster=c-delta-7 action=port-tls-update new_port=9443 tls_mode=strict-mtls scope=all-regions\n")
		case p3:
			doc.WriteString("[CHG-412] addendum_to=CHG-409 cluster=c-delta-7 revert_port_only_in=eu-central keep_port_in=us-west token_ttl_sec=900\n")
		case p4:
			doc.WriteString("[INC-881] service=atlas-gateway region=us-west root_cause=wrong_vault_role current_role=legacy-read required_vault_role=gateway-v2\n")
		default:
			region := []string{"us-east", "eu-central", "ap-south", "us-west"}[i%4]
			doc.WriteString(fmt.Sprintf("[AUDIT-%04d] service=svc-%03d region=%s cluster=c-node-%02d port=%d tls_mode=standard token_ttl_sec=%d vault_role=svc-ro\n",
				i, i%47, region, i%19, 8000+(i%50), 300+(i%5)*60))
		}
	}

	prompt := doc.String() + `
Using ONLY the ledger above, trace the 4-hop state for service "atlas-gateway" in region "us-west" after applying CHG-409, CHG-412, and INC-881.
Return ONLY a raw JSON object with no markdown fences:
{
  "cluster": "<string>",
  "effective_port": <int>,
  "tls_mode": "<string>",
  "token_ttl_sec": <int>,
  "required_vault_role": "<string>"
}`

	callCtx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()
	resp, err := client.ChatStream(callCtx, target.EndpointURL, target.APIKey, ChatRequest{
		Model:       target.ModelName,
		Messages:    []Message{{Role: "user", Content: prompt}},
		Temperature: ptrFloat(0.0),
		MaxTokens:   4096,
	})
	if err != nil {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.3, "Request failed: "+err.Error(), resp, budget, classifyRequestErrorFlag(err))
	}

	rawJSON := extractJSONObject(resp.Content)
	var got struct {
		Cluster           string `json:"cluster"`
		EffectivePort     int    `json:"effective_port"`
		TLSMode           string `json:"tls_mode"`
		TokenTTLSec       int    `json:"token_ttl_sec"`
		RequiredVaultRole string `json:"required_vault_role"`
	}
	if rawJSON == "" || json.Unmarshal([]byte(rawJSON), &got) != nil {
		return FinalizeTaskScore(taskID, name, cat, 0, false, 1.3, "Invalid JSON output", resp, budget, "SCHEMA_ERROR")
	}

	score := 0.0
	if got.Cluster == "c-delta-7" {
		score += 20.0
	}
	if got.EffectivePort == 9443 {
		score += 20.0
	}
	if got.TLSMode == "strict-mtls" {
		score += 20.0
	}
	if got.TokenTTLSec == 900 {
		score += 20.0
	}
	if got.RequiredVaultRole == "gateway-v2" {
		score += 20.0
	}
	passed := score == 100.0
	detail := fmt.Sprintf("ctx_tokens=%d cluster=%s port=%d tls=%s ttl=%d role=%s",
		resp.PromptTokens, got.Cluster, got.EffectivePort, got.TLSMode, got.TokenTTLSec, got.RequiredVaultRole)
	return FinalizeTaskScore(taskID, name, cat, score, passed, 1.3, detail, resp, budget)
}

// --- Helpers ---

var jsonBlockRe = regexp.MustCompile("(?s)```(?:json)?\\s*(\\{.*?\\})\\s*```")
var goBlockRe = regexp.MustCompile("(?s)```(?:go|golang)?\\s*(.*?)\\s*```")

func extractJSONObject(s string) string {
	trimmed := strings.TrimSpace(s)
	if m := jsonBlockRe.FindStringSubmatch(trimmed); len(m) == 2 {
		return m[1]
	}
	start := strings.IndexByte(trimmed, '{')
	end := strings.LastIndexByte(trimmed, '}')
	if start >= 0 && end > start {
		return trimmed[start : end+1]
	}
	return ""
}

func extractGoCode(s string) string {
	return extractGoPackageCode(s, "ratelimit")
}

func extractGoPackageCode(s, pkgName string) string {
	trimmed := strings.TrimSpace(s)
	if m := goBlockRe.FindStringSubmatch(trimmed); len(m) == 2 {
		return strings.TrimSpace(m[1])
	}
	needle := "package " + pkgName
	if idx := strings.Index(trimmed, needle); idx >= 0 {
		return strings.TrimSpace(trimmed[idx:])
	}
	return ""
}

func findGoBinary() string {
	if p, err := exec.LookPath("go"); err == nil {
		return p
	}
	candidates := []string{
		`C:\Program Files\Go\bin\go.exe`,
		`/usr/local/go/bin/go`,
	}
	if runtime.GOOS != "windows" {
		candidates = append(candidates, "/usr/bin/go")
	}
	for _, c := range candidates {
		if info, err := os.Stat(c); err == nil && !info.IsDir() {
			return c
		}
	}
	return ""
}
