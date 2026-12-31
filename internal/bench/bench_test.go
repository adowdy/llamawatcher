package bench

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/adowdy/llamawatcher/internal/config"
	"github.com/adowdy/llamawatcher/internal/runner"
)

func TestDetectRepetitionLoop(t *testing.T) {
	if DetectRepetitionLoop("Normal concise reasoning about the problem.") {
		t.Fatal("did not expect loop on short normal text")
	}
	repeated := strings.Repeat("Wait let me recheck that value again carefully. ", 12)
	if !DetectRepetitionLoop(repeated) {
		t.Fatal("expected repetition loop to be detected")
	}
}

func TestScoringValueAndOverthinkPenalty(t *testing.T) {
	fastSmart := FinalizeTaskScore("t1", "T1", "smoke", 100, true, 1.0, "ok", ChatResult{
		WallTimeMs:      2000,
		TTFTMs:          150,
		ContentTokens:   80,
		ReasoningTokens: 40,
		GenTPS:          95,
	}, TaskBudget{MaxReasoningTokens: 1000})

	overthinkSmart := FinalizeTaskScore("t1", "T1", "smoke", 100, true, 1.0, "ok", ChatResult{
		WallTimeMs:      45000,
		TTFTMs:          200,
		ContentTokens:   80,
		ReasoningTokens: 3200,
		GenTPS:          95,
	}, TaskBudget{MaxReasoningTokens: 1000})

	fastDumb := FinalizeTaskScore("t1", "T1", "smoke", 20, false, 1.0, "bad", ChatResult{
		WallTimeMs:      1000,
		TTFTMs:          100,
		ContentTokens:   40,
		ReasoningTokens: 0,
		GenTPS:          120,
	}, TaskBudget{MaxReasoningTokens: 1000})

	sFastSmart := ComputeSummary([]TaskResult{fastSmart})
	sOverthink := ComputeSummary([]TaskResult{overthinkSmart})
	sFastDumb := ComputeSummary([]TaskResult{fastDumb})

	if !(sFastSmart.ValueScore > sOverthink.ValueScore && sOverthink.ValueScore > sFastDumb.ValueScore) {
		t.Fatalf("expected fastSmart (%.1f) > overthink (%.1f) > fastDumb (%.1f)",
			sFastSmart.ValueScore, sOverthink.ValueScore, sFastDumb.ValueScore)
	}
	if !slices.Contains(overthinkSmart.Flags, "OVERTHINK") {
		t.Fatalf("expected OVERTHINK flag, got %v", overthinkSmart.Flags)
	}
}

func TestSmokeSuiteAgainstMockServer(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data": []map[string]string{{"id": "mock-model"}},
			})
			return
		}
		var req struct {
			Tools []ToolDef `json:"tools"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)

		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)

		if len(req.Tools) > 0 {
			chunk := `{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_service_health","arguments":"{\"service_name\":\"payments-api\",\"include_metrics\":true}"}}]},"finish_reason":"tool_calls"}],"timings":{"prompt_n":40,"prompt_per_second":400,"predicted_n":16,"predicted_per_second":80}}`
			_, _ = fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", chunk)
			flusher.Flush()
			return
		}
		chunk := `{"choices":[{"delta":{"content":"{\"status\":\"ok\",\"primes_desc\":[43,41,37,31,29,23],\"sum\":204}"},"finish_reason":"stop"}],"timings":{"prompt_n":35,"prompt_per_second":350,"predicted_n":24,"predicted_per_second":90}}`
		_, _ = fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", chunk)
		flusher.Flush()
	}))
	defer srv.Close()

	smoke := &SmokeSuite{}
	results, err := smoke.Run(context.Background(), NewClient(), Target{
		EndpointURL: srv.URL,
		ModelName:   "mock-model",
	}, nil)
	if err != nil {
		t.Fatalf("SmokeSuite.Run error: %v", err)
	}
	if len(results) != 2 {
		t.Fatalf("expected 2 results, got %d", len(results))
	}
	sum := ComputeSummary(results)
	if sum.Intelligence != 100 {
		t.Fatalf("expected Intelligence=100, got %.1f (%+v)", sum.Intelligence, results)
	}
}

func TestManagerHistoryPersistence(t *testing.T) {
	tmp := t.TempDir()
	histPath := filepath.Join(tmp, "benchmarks", "history.jsonl")
	suitesDir := filepath.Join(tmp, "suites")
	mgr := NewManager(histPath, suitesDir)
	if len(mgr.ListSuites()) < 2 {
		t.Fatalf("expected at least 2 built-in suites")
	}

	rec := RunRecord{
		RunID:      "run-1",
		Status:     "completed",
		SuiteID:    "smoke-fast",
		SuiteName:  "Smoke Test",
		ConfigID:   "gemma-4-e2b",
		ConfigName: "Gemma",
		Summary:    ScoreSummary{Intelligence: 90, ValueScore: 88, SpeedScore: 85, Efficiency: 1.0},
	}
	if err := mgr.appendHistory(rec); err != nil {
		t.Fatalf("appendHistory: %v", err)
	}

	mgr2 := NewManager(histPath, suitesDir)
	_, hist := mgr2.GetState()
	if len(hist) != 1 || hist[0].RunID != "run-1" {
		t.Fatalf("expected persisted run-1, got %+v", hist)
	}

	// Verify Start rejects unhealthy server.
	_, err := mgr2.Start("smoke-fast", runner.Status{State: runner.StateStopped}, config.RunConfig{}, config.DefaultAppConfig())
	if err == nil {
		t.Fatal("expected error starting benchmark when server is stopped")
	}
}

func TestCustomYAMLSuiteLoadAndRun(t *testing.T) {
	tmp := t.TempDir()
	suitesDir := filepath.Join(tmp, "suites")
	if err := os.MkdirAll(suitesDir, 0o755); err != nil {
		t.Fatal(err)
	}
	yamlBody := `
id: my-yaml-eval
name: My YAML Eval
description: Test custom YAML assertions
category: custom
tasks:
  - id: check-json
    name: JSON & Regex Check
    prompt: Return JSON
    checks:
      json: true
      json_fields:
        meta.ok: true
        meta.count: 3
      contains:
        - "SELECT"
      not_contains:
        - "DROP TABLE"
      regex:
        - "count\\\":\\s*3"
`
	if err := os.WriteFile(filepath.Join(suitesDir, "my-yaml-eval.yaml"), []byte(yamlBody), 0o644); err != nil {
		t.Fatal(err)
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		chunk := `{"choices":[{"delta":{"content":"{\"sql\":\"SELECT 1\",\"meta\":{\"ok\":true,\"count\":3}}"},"finish_reason":"stop"}],"timings":{"prompt_n":10,"prompt_per_second":100,"predicted_n":12,"predicted_per_second":50}}`
		_, _ = fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", chunk)
		w.(http.Flusher).Flush()
	}))
	defer srv.Close()

	mgr := NewManager(filepath.Join(tmp, "history.jsonl"), suitesDir)
	suites := mgr.ListSuites()
	if len(suites) < 3 {
		t.Fatalf("expected >= 3 suites (builtin + external + yaml), got %d", len(suites))
	}
	res, err := mgr.suiteByID["my-yaml-eval"].Run(context.Background(), NewClient(), Target{EndpointURL: srv.URL}, nil)
	if err != nil {
		t.Fatalf("custom suite Run: %v", err)
	}
	if len(res) != 1 || !res[0].Passed || res[0].Score != 100 {
		t.Fatalf("expected passing 100 score, got %+v", res)
	}
}

func TestCustomSuiteWarningsDoNotBlockValidSiblingsAndCRUD(t *testing.T) {
	suitesDir := filepath.Join(t.TempDir(), "suites")
	if err := os.MkdirAll(suitesDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(suitesDir, "broken.yaml"), []byte("id: broken\ntasks: []\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	validYAML := "id: valid-custom\nname: Valid Custom\ntasks:\n  - id: ping\n    prompt: Say hi\n    checks:\n      contains: [\"hi\"]\n"
	if err := os.WriteFile(filepath.Join(suitesDir, "valid-custom.yaml"), []byte(validYAML), 0o644); err != nil {
		t.Fatal(err)
	}

	mgr := NewManager("", suitesDir)
	warnings := mgr.SuiteWarnings()
	if len(warnings) != 1 || warnings[0].File != "broken.yaml" {
		t.Fatalf("expected 1 warning for broken.yaml, got %+v", warnings)
	}
	foundValid := false
	for _, s := range mgr.ListSuites() {
		if s.ID == "valid-custom" {
			foundValid = true
		}
	}
	if !foundValid {
		t.Fatal("expected valid-custom suite to still load despite broken sibling")
	}

	if _, err := SaveCustomSuiteYAML(suitesDir, "saved-custom", validYAML); err != nil {
		t.Fatalf("SaveCustomSuiteYAML: %v", err)
	}
	files, err := ListCustomSuiteFiles(suitesDir)
	if err != nil || len(files) != 3 {
		t.Fatalf("expected 3 custom suite files, got len=%d err=%v", len(files), err)
	}
	if err := DeleteCustomSuiteFile(suitesDir, "broken"); err != nil {
		t.Fatalf("DeleteCustomSuiteFile: %v", err)
	}
	if err := mgr.ReloadSuites(); err != nil {
		t.Fatalf("ReloadSuites: %v", err)
	}
	if len(mgr.SuiteWarnings()) != 0 {
		t.Fatalf("expected 0 warnings after deleting broken.yaml, got %+v", mgr.SuiteWarnings())
	}
}

func TestSeedSampleSuiteIfEmpty(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "suites")
	if err := SeedSampleSuiteIfEmpty(dir); err != nil {
		t.Fatalf("SeedSampleSuiteIfEmpty: %v", err)
	}
	samplePath := filepath.Join(dir, "example-custom.yaml.sample")
	data, err := os.ReadFile(samplePath)
	if err != nil {
		t.Fatalf("expected sample file created: %v", err)
	}
	if len(data) == 0 {
		t.Fatal("expected non-empty sample suite file")
	}
	// Should not overwrite or add if directory already has entries.
	if err := os.WriteFile(samplePath, []byte("custom"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := SeedSampleSuiteIfEmpty(dir); err != nil {
		t.Fatalf("second SeedSampleSuiteIfEmpty: %v", err)
	}
	after, _ := os.ReadFile(samplePath)
	if string(after) != "custom" {
		t.Fatalf("expected existing file preserved, got %q", string(after))
	}
}

func TestClassifyErrorAndSpeedExcludesZeroWallFailures(t *testing.T) {
	if got := classifyRequestErrorFlag(context.DeadlineExceeded); got != "TIMEOUT" {
		t.Fatalf("DeadlineExceeded = %q, want TIMEOUT", got)
	}
	if got := classifyRequestErrorFlag(fmt.Errorf("wrap: %w", context.DeadlineExceeded)); got != "TIMEOUT" {
		t.Fatalf("wrapped DeadlineExceeded = %q, want TIMEOUT", got)
	}
	if got := classifyRequestErrorFlag(errors.New(`HTTP 400: {"type":"exceed_context_size_error"}`)); got != "CONTEXT_LIMIT" {
		t.Fatalf("context error = %q, want CONTEXT_LIMIT", got)
	}
	if got := classifyRequestErrorFlag(errors.New("connection refused")); got != "HTTP_ERROR" {
		t.Fatalf("generic error = %q, want HTTP_ERROR", got)
	}

	// 0ms CONTEXT_LIMIT failure should NOT boost SpeedScore with a free 100.0; TIMEOUT should penalize Efficiency.
	sum := ComputeSummary([]TaskResult{
		{ID: "t1", Passed: true, Score: 100, Weight: 1, WallTimeMs: 40000},
		{ID: "t2", Passed: false, Score: 0, Weight: 1, WallTimeMs: 0, Flags: []string{"CONTEXT_LIMIT"}},
		{ID: "t3", Passed: false, Score: 0, Weight: 1, WallTimeMs: 60000, Flags: []string{"TIMEOUT"}},
	})
	if sum.SpeedScore > 15 {
		t.Fatalf("expected SpeedScore not inflated by 0ms failure, got %.1f", sum.SpeedScore)
	}
	if sum.Efficiency >= 0.95 {
		t.Fatalf("expected TIMEOUT to penalize Efficiency (<0.95), got %.3f", sum.Efficiency)
	}
}

func TestClassifySpeedTierBoundariesAndHistoryBackfill(t *testing.T) {
	cases := []struct {
		tps  float64
		want string
	}{
		{-5.0, ""},
		{0.0, ""},
		{0.1, "too-slow"},
		{4.99, "too-slow"},
		{5.0, "human-reading"},
		{14.99, "human-reading"},
		{15.0, "agentic-poor"},
		{29.99, "agentic-poor"},
		{30.0, "agentic-medium"},
		{49.99, "agentic-medium"},
		{50.0, "fast"},
		{89.99, "fast"},
		{90.0, "xfast"},
		{495.9, "xfast"},
		{870.2, "xfast"},
	}
	for _, tc := range cases {
		got := ClassifySpeedTier(tc.tps)
		if tc.want == "" {
			if got != nil {
				t.Fatalf("ClassifySpeedTier(%.2f) = %+v, want nil", tc.tps, got)
			}
			continue
		}
		if got == nil || got.ID != tc.want || got.Label != tc.want {
			t.Fatalf("ClassifySpeedTier(%.2f) = %+v, want id/label=%q", tc.tps, got, tc.want)
		}
	}

	// Unmeasured summary (0 GenTPS) must NOT get a speed tier badge.
	zeroSum := ComputeSummary([]TaskResult{{ID: "fail", Passed: false, Score: 0, Weight: 1, GenTPS: 0}})
	if zeroSum.SpeedTier != nil {
		t.Fatalf("expected nil SpeedTier for 0 tok/s summary, got %+v", zeroSum.SpeedTier)
	}

	// Measured xfast summary populates SpeedTier automatically.
	plaidSum := ComputeSummary([]TaskResult{{ID: "ok", Passed: true, Score: 100, Weight: 1, WallTimeMs: 1200, GenTPS: 198.6}})
	if plaidSum.SpeedTier == nil || plaidSum.SpeedTier.ID != "xfast" || plaidSum.SpeedTier.Label != "xfast" {
		t.Fatalf("expected xfast SpeedTier, got %+v", plaidSum.SpeedTier)
	}

	// Legacy history.jsonl records without speed_tier get backfilled on load only when avg_gen_tps > 0,
	// and legacy "agentic-plaid"/"agentic-fast" labels normalize to "xfast"/"fast".
	tmp := t.TempDir()
	histPath := filepath.Join(tmp, "history.jsonl")
	legacyLines := strings.Join([]string{
		`{"run_id":"r1","status":"completed","suite_id":"practical-rigor","config_id":"c1","summary":{"avg_gen_tps":42.5,"intelligence":85}}`,
		`{"run_id":"r2","status":"completed","suite_id":"deep-context","config_id":"c2","summary":{"avg_gen_tps":0,"intelligence":0}}`,
		`{"run_id":"r3","status":"completed","suite_id":"practical-rigor","config_id":"c3","summary":{"avg_gen_tps":185.0,"intelligence":100,"speed_tier":{"id":"agentic-plaid","label":"agentic-plaid","range":"90+ tok/s"}}}`,
		`{"run_id":"r4","status":"completed","suite_id":"practical-rigor","config_id":"c4","summary":{"avg_gen_tps":68.0,"intelligence":95,"speed_tier":{"id":"agentic-fast","label":"agentic-fast","range":"50–90 tok/s"}}}`,
	}, "\n") + "\n"
	if err := os.WriteFile(histPath, []byte(legacyLines), 0o644); err != nil {
		t.Fatal(err)
	}
	mgr := NewManager(histPath, "")
	_, hist := mgr.GetState()
	if len(hist) != 4 {
		t.Fatalf("expected 4 history records, got %d", len(hist))
	}
	// Newest first: r4, r3, r2, r1
	if hist[0].Summary.SpeedTier == nil || hist[0].Summary.SpeedTier.ID != "fast" || hist[0].Summary.SpeedTier.Label != "fast" {
		t.Fatalf("expected migrated fast SpeedTier for r4, got %+v", hist[0].Summary.SpeedTier)
	}
	if hist[1].Summary.SpeedTier == nil || hist[1].Summary.SpeedTier.ID != "xfast" || hist[1].Summary.SpeedTier.Label != "xfast" {
		t.Fatalf("expected migrated xfast SpeedTier for r3, got %+v", hist[1].Summary.SpeedTier)
	}
	if hist[2].Summary.SpeedTier != nil {
		t.Fatalf("expected nil SpeedTier for legacy 0 tok/s run, got %+v", hist[2].Summary.SpeedTier)
	}
	if hist[3].Summary.SpeedTier == nil || hist[3].Summary.SpeedTier.ID != "agentic-medium" {
		t.Fatalf("expected backfilled agentic-medium for 42.5 tok/s run, got %+v", hist[3].Summary.SpeedTier)
	}
}
