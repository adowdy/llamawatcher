package router

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
	"github.com/adowdy/llamawatcher/internal/runner"
)

type mockController struct {
	mu          sync.Mutex
	status      runner.Status
	startCalls  []string
	stopCalls   int
	endpointMap map[string]string
}

func (m *mockController) GetStatus() runner.Status {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.status
}

func (m *mockController) Start(rc config.RunConfig) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.startCalls = append(m.startCalls, rc.ID)
	m.status = runner.Status{
		State:          runner.StateHealthy,
		ActiveConfigID: rc.ID,
		EndpointURL:    m.endpointMap[rc.ID],
	}
	return nil
}

func (m *mockController) Stop() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.stopCalls++
	m.status = runner.Status{State: runner.StateStopped}
	return nil
}

func TestParseModelsINI(t *testing.T) {
	raw := `
# Global comments
[*]
threads = 8

[fast]
config = gemma-4-e2b

[deep-coder]
config_id = qwen4-35b-a3b

[vision-basalt]
model = /models/vision.basalt
`
	routes := ParseModelsINI(raw)
	if routes["fast"] != "gemma-4-e2b" || routes["deep-coder"] != "qwen4-35b-a3b" || routes["vision-basalt"] != "vision-basalt" {
		t.Fatalf("unexpected INI routes: %+v", routes)
	}
	if _, hasStar := routes["*"]; hasStar {
		t.Fatal("wildcard section should not become a route alias")
	}
}

func TestProxySwapStreamingAndIdleUnload(t *testing.T) {
	fastUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chat-fast","choices":[{"message":{"content":"fast reply"}}]}`))
	}))
	defer fastUpstream.Close()

	deepUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"deep\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	defer deepUpstream.Close()

	ctrl := &mockController{
		status: runner.Status{State: runner.StateStopped},
		endpointMap: map[string]string{
			"fast-cfg": fastUpstream.URL,
			"deep-cfg": deepUpstream.URL,
		},
	}
	lookup := func(id string) (config.RunConfig, error) {
		return config.RunConfig{ID: id, Name: id}, nil
	}

	p := NewProxy(ctrl, lookup, Config{
		Enabled:       true,
		IdleUnloadSec: 1,
		APIKey:        "secret-router-key",
		Routes: map[string]string{
			"fast":       "fast-cfg",
			"deep-coder": "deep-cfg",
		},
	})
	defer p.Close()

	// Auth check.
	unauthReq := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	unauthReq.RemoteAddr = "192.168.1.50:12345"
	if p.AuthorizeRequest(unauthReq) {
		t.Fatal("expected unauthenticated remote request rejected")
	}
	authReq := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	authReq.RemoteAddr = "192.168.1.50:12345"
	authReq.Header.Set("Authorization", "Bearer secret-router-key")
	if !p.AuthorizeRequest(authReq) {
		t.Fatal("expected Bearer secret-router-key authorized")
	}

	// GET /v1/models lists aliases.
	rec := httptest.NewRecorder()
	p.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /v1/models status=%d body=%s", rec.Code, rec.Body.String())
	}
	var modelsList struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &modelsList)
	if len(modelsList.Data) != 2 {
		t.Fatalf("expected 2 model aliases, got %+v", modelsList.Data)
	}

	// Route request to "fast" -> starts fast-cfg.
	r1 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"fast","messages":[]}`))
	w1 := httptest.NewRecorder()
	p.ServeHTTP(w1, r1)
	if w1.Code != http.StatusOK || !strings.Contains(w1.Body.String(), "fast reply") {
		t.Fatalf("fast route failed status=%d body=%s", w1.Code, w1.Body.String())
	}

	// Route request to "deep-coder" -> swaps to deep-cfg and streams SSE.
	r2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"deep-coder","stream":true,"messages":[]}`))
	w2 := httptest.NewRecorder()
	p.ServeHTTP(w2, r2)
	if w2.Code != http.StatusOK || !strings.Contains(w2.Body.String(), "data: [DONE]") {
		t.Fatalf("deep route failed status=%d body=%s", w2.Code, w2.Body.String())
	}

	// Backdate lastActivity slightly past IdleUnloadSec and verify checkIdleUnload stops runner.
	p.mu.Lock()
	p.lastActivity = time.Now().Add(-3 * time.Second)
	p.mu.Unlock()
	p.checkIdleUnload()
	if ctrl.stopCalls != 1 || ctrl.GetStatus().State != runner.StateStopped {
		t.Fatalf("expected idle unload stop, stopCalls=%d state=%s", ctrl.stopCalls, ctrl.GetStatus().State)
	}
}
