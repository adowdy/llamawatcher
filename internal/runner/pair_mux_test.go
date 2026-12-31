package runner

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestPairMuxRoutingAuthDiscoveryAndConcurrency(t *testing.T) {
	var mu sync.Mutex
	var plannerSeenModels []string
	var subagentSeenModels []string
	var plannerSeenHosts []string

	plannerSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"object": "list",
				"data":   []map[string]any{{"id": "Muse-Glimmer-1.5-30B-NVFP4"}},
			})
		case "/v1/chat/completions", "/v1/responses":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			mu.Lock()
			plannerSeenModels = append(plannerSeenModels, body["model"].(string))
			plannerSeenHosts = append(plannerSeenHosts, r.Host)
			mu.Unlock()
			time.Sleep(40 * time.Millisecond) // overlap with concurrent subagent call
			_ = json.NewEncoder(w).Encode(map[string]any{"role": "planner", "served_model": body["model"]})
		default:
			http.NotFound(w, r)
		}
	}))
	defer plannerSrv.Close()

	subagentSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"object": "list",
				"data":   []map[string]any{{"id": "gemma-4-E4B-it-UD-Q4_K_XL.gguf"}},
			})
		case "/v1/chat/completions", "/v1/responses":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			mu.Lock()
			subagentSeenModels = append(subagentSeenModels, body["model"].(string))
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]any{"role": "subagent", "served_model": body["model"]})
		default:
			http.NotFound(w, r)
		}
	}))
	defer subagentSrv.Close()

	port, err := pickFreeLoopbackPort(0, 0)
	if err != nil {
		t.Fatal(err)
	}
	mux, err := startPairMux("127.0.0.1", port, "test-secret-key",
		pairBackendConfig{Alias: "planner", Engine: "basalt", BaseURL: plannerSrv.URL, ModelHint: "Muse-Glimmer-1.5-30B-NVFP4.basalt"},
		pairBackendConfig{Alias: "subagent", Engine: "llama.cpp", BaseURL: subagentSrv.URL, ModelHint: "gemma-4-E4B-it-UD-Q4_K_XL.gguf"},
	)
	if err != nil {
		t.Fatalf("startPairMux: %v", err)
	}
	defer mux.Close()
	baseURL := "http://" + mux.Addr()

	// 1. /health returns 503 while loading, then 200 once both ready.
	resp, err := http.Get(baseURL + "/health")
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 before ready, got %d", resp.StatusCode)
	}

	mux.SetHealth(true, true)
	mux.RefreshModels(context.Background())

	resp, err = http.Get(baseURL + "/health")
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 when both ready, got %d", resp.StatusCode)
	}

	// 2. Unauthenticated /v1/models returns 401; authenticated returns both aliases + upstream IDs.
	unauthResp, err := http.Get(baseURL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	_ = unauthResp.Body.Close()
	if unauthResp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 unauthenticated /v1/models, got %d", unauthResp.StatusCode)
	}

	req, _ := http.NewRequest(http.MethodGet, baseURL+"/v1/models", nil)
	req.Header.Set("Authorization", "Bearer test-secret-key")
	authResp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer authResp.Body.Close()
	if authResp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 authenticated /v1/models, got %d", authResp.StatusCode)
	}
	var modelsList struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(authResp.Body).Decode(&modelsList); err != nil {
		t.Fatal(err)
	}
	ids := map[string]bool{}
	for _, m := range modelsList.Data {
		ids[m.ID] = true
	}
	for _, want := range []string{"planner", "subagent", "Muse-Glimmer-1.5-30B-NVFP4", "gemma-4-E4B-it-UD-Q4_K_XL.gguf"} {
		if !ids[want] {
			t.Fatalf("expected model %q in /v1/models, got %+v", want, ids)
		}
	}

	// 3. Concurrent requests to planner (including Hermes fallback default model) & subagent route cleanly with alias rewrite.
	post := func(path, model string) map[string]any {
		payload := `{"model":"` + model + `","input":"hi"}`
		r, _ := http.NewRequest(http.MethodPost, baseURL+path, bytes.NewBufferString(payload))
		r.Host = "ad-gamerig:8082" // simulate LAN/Meshnet Host header against loopback Basalt/Strata DNS-rebinding guards
		r.Header.Set("Authorization", "Bearer test-secret-key")
		r.Header.Set("Content-Type", "application/json")
		res, err := http.DefaultClient.Do(r)
		if err != nil {
			t.Fatalf("POST %s (%s): %v", path, model, err)
		}
		defer res.Body.Close()
		if res.StatusCode != http.StatusOK {
			t.Fatalf("POST %s (%s) status=%d", path, model, res.StatusCode)
		}
		var out map[string]any
		_ = json.NewDecoder(res.Body).Decode(&out)
		return out
	}

	var wg sync.WaitGroup
	var outPlanner, outSubagent, outFallback map[string]any
	wg.Add(3)
	go func() { defer wg.Done(); outPlanner = post("/v1/responses", "planner") }()
	go func() { defer wg.Done(); outSubagent = post("/v1/chat/completions", "subagent") }()
	go func() { defer wg.Done(); outFallback = post("/v1/responses", "Qwen4-35B-A3B") }()
	wg.Wait()

	if outPlanner["role"] != "planner" || outPlanner["served_model"] != "Muse-Glimmer-1.5-30B-NVFP4" {
		t.Fatalf("unexpected planner routing: %+v", outPlanner)
	}
	for _, seenHost := range plannerSeenHosts {
		if strings.Contains(seenHost, "ad-gamerig") || !strings.HasPrefix(seenHost, "127.0.0.1:") {
			t.Fatalf("expected upstream Host header rewritten to loopback target, got %q", seenHost)
		}
	}
	if outSubagent["role"] != "subagent" || outSubagent["served_model"] != "gemma-4-E4B-it-UD-Q4_K_XL.gguf" {
		t.Fatalf("unexpected subagent routing: %+v", outSubagent)
	}
	if outFallback["role"] != "planner" {
		t.Fatalf("expected unknown/existing Hermes model fallback to route to planner, got %+v", outFallback)
	}

	// Direct subagent model stem also routes to subagent.
	outStem := post("/v1/chat/completions", "gemma-4-E4B-it-UD-Q4_K_XL")
	if outStem["role"] != "subagent" || !strings.Contains(outStem["served_model"].(string), "gemma-4-E4B") {
		t.Fatalf("expected stem match to route to subagent, got %+v", outStem)
	}
}

func TestSharedWeightsPairMuxInjectsPerAliasReasoningEffort(t *testing.T) {
	var mu sync.Mutex
	var captured []map[string]any

	sharedSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"object": "list",
				"data":   []map[string]any{{"id": "Muse-Glimmer-1.5-30B-NVFP4"}},
			})
		case "/v1/chat/completions", "/v1/responses":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			body["_path"] = r.URL.Path
			mu.Lock()
			captured = append(captured, body)
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(body)
		default:
			http.NotFound(w, r)
		}
	}))
	defer sharedSrv.Close()

	port, err := pickFreeLoopbackPort(0, 0)
	if err != nil {
		t.Fatal(err)
	}
	mux, err := startPairMux("127.0.0.1", port, "shared-key",
		pairBackendConfig{Alias: "planner", Engine: "llama.cpp", BaseURL: sharedSrv.URL, ReasoningEffort: "medium"},
		pairBackendConfig{Alias: "subagent", Engine: "llama.cpp", BaseURL: sharedSrv.URL, ReasoningEffort: "low", ReasoningBudgetTokens: 256},
	)
	if err != nil {
		t.Fatalf("startPairMux: %v", err)
	}
	defer mux.Close()
	mux.SetHealth(true, true)
	mux.RefreshModels(context.Background())

	baseURL := "http://" + mux.Addr()

	// /health indicates shared_weights: true.
	hResp, err := http.Get(baseURL + "/health")
	if err != nil {
		t.Fatal(err)
	}
	var healthJSON map[string]any
	_ = json.NewDecoder(hResp.Body).Decode(&healthJSON)
	_ = hResp.Body.Close()
	if healthJSON["shared_weights"] != true || healthJSON["mode"] != "shared_weights" {
		t.Fatalf("expected shared_weights health payload, got %+v", healthJSON)
	}

	postRaw := func(path, payload string) map[string]any {
		r, _ := http.NewRequest(http.MethodPost, baseURL+path, bytes.NewBufferString(payload))
		r.Header.Set("Authorization", "Bearer shared-key")
		r.Header.Set("Content-Type", "application/json")
		res, err := http.DefaultClient.Do(r)
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()
		var out map[string]any
		_ = json.NewDecoder(res.Body).Decode(&out)
		return out
	}

	// 1. Subagent /v1/chat/completions injects reasoning_effort="low", chat_template_kwargs.reasoning_effort="low", and reasoning_budget_tokens=256.
	subChat := postRaw("/v1/chat/completions", `{"model":"subagent","messages":[{"role":"user","content":"hi"}]}`)
	if subChat["model"] != "Muse-Glimmer-1.5-30B-NVFP4" || subChat["reasoning_effort"] != "low" || subChat["reasoning_budget_tokens"] != float64(256) {
		t.Fatalf("unexpected subagent chat injection: %+v", subChat)
	}
	ctk, _ := subChat["chat_template_kwargs"].(map[string]any)
	if ctk["reasoning_effort"] != "low" {
		t.Fatalf("expected llama.cpp chat_template_kwargs.reasoning_effort=low, got %+v", subChat["chat_template_kwargs"])
	}

	// 2. Planner /v1/chat/completions injects reasoning_effort="medium" and NO subagent budget cap.
	planChat := postRaw("/v1/chat/completions", `{"model":"planner","messages":[{"role":"user","content":"plan"}]}`)
	if planChat["reasoning_effort"] != "medium" {
		t.Fatalf("expected planner reasoning_effort=medium, got %+v", planChat)
	}
	if _, hasBudget := planChat["reasoning_budget_tokens"]; hasBudget {
		t.Fatalf("planner should not inherit subagent budget cap: %+v", planChat)
	}

	// 3. Subagent /v1/responses (Hermes codex_responses) injects reasoning: {"effort": "low"}.
	subResp := postRaw("/v1/responses", `{"model":"subagent","input":"hi"}`)
	rObj, _ := subResp["reasoning"].(map[string]any)
	if rObj["effort"] != "low" {
		t.Fatalf("expected /v1/responses reasoning.effort=low, got %+v", subResp)
	}

	// 4. Caller-provided reasoning_effort is preserved (never clobbered).
	explicit := postRaw("/v1/chat/completions", `{"model":"subagent","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}`)
	if explicit["reasoning_effort"] != "high" {
		t.Fatalf("expected caller explicit reasoning_effort=high preserved, got %+v", explicit)
	}
}
