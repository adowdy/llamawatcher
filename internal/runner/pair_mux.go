package runner

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

type pairBackendConfig struct {
	Alias      string
	Engine     string
	BaseURL    string
	HealthURL  string
	ModelHint  string
}

type pairMuxServer struct {
	bindAddr       string
	expectedAPIKey string
	planner        pairBackendConfig
	subagent       pairBackendConfig

	plannerProxy  *httputil.ReverseProxy
	subagentProxy *httputil.ReverseProxy
	probeClient   *http.Client

	ln  net.Listener
	srv *http.Server

	mu                 sync.RWMutex
	plannerReady       bool
	subagentReady      bool
	plannerUpstreamID  string
	subagentUpstreamID string
}

func startPairMux(bindHost string, bindPort int, expectedAPIKey string, planner, subagent pairBackendConfig) (*pairMuxServer, error) {
	pURL, err := url.Parse(planner.BaseURL)
	if err != nil {
		return nil, fmt.Errorf("parse planner URL %q: %w", planner.BaseURL, err)
	}
	sURL, err := url.Parse(subagent.BaseURL)
	if err != nil {
		return nil, fmt.Errorf("parse subagent URL %q: %w", subagent.BaseURL, err)
	}

	host := strings.TrimSpace(bindHost)
	if host == "" {
		host = "127.0.0.1"
	}
	addr := net.JoinHostPort(host, strconv.Itoa(bindPort))
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return nil, fmt.Errorf("pair mux listen %s: %w", addr, err)
	}

	transport := &http.Transport{
		MaxIdleConns:        32,
		MaxIdleConnsPerHost: 16,
		IdleConnTimeout:     90 * time.Second,
	}

	makeProxy := func(target *url.URL) *httputil.ReverseProxy {
		p := httputil.NewSingleHostReverseProxy(target)
		origDirector := p.Director
		p.Director = func(req *http.Request) {
			origDirector(req)
			// Rewrite Host to the loopback upstream so engines with DNS rebinding
			// protection (e.g. Basalt on 127.0.0.1) accept LAN/Meshnet Host headers
			// while the Pair Mux enforces API-key auth at the public listener.
			req.Host = target.Host
		}
		p.FlushInterval = -1 // immediate SSE streaming
		p.Transport = transport
		p.ErrorHandler = func(w http.ResponseWriter, r *http.Request, perr error) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadGateway)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"error": map[string]any{
					"message": "pair backend error: " + perr.Error(),
					"type":    "backend_error",
				},
			})
		}
		return p
	}

	pm := &pairMuxServer{
		bindAddr:       ln.Addr().String(),
		expectedAPIKey: strings.TrimSpace(expectedAPIKey),
		planner:        planner,
		subagent:       subagent,
		plannerProxy:   makeProxy(pURL),
		subagentProxy:  makeProxy(sURL),
		probeClient:    &http.Client{Timeout: 2 * time.Second},
		ln:             ln,
	}

	pm.srv = &http.Server{
		Handler:           pm,
		ReadHeaderTimeout: 15 * time.Second,
	}

	go func() {
		_ = pm.srv.Serve(ln)
	}()

	return pm, nil
}

func (pm *pairMuxServer) Addr() string {
	return pm.bindAddr
}

func (pm *pairMuxServer) Close() {
	if pm == nil {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	_ = pm.srv.Shutdown(ctx)
	_ = pm.ln.Close()
}

func (pm *pairMuxServer) SetHealth(plannerReady, subagentReady bool) {
	pm.mu.Lock()
	pm.plannerReady = plannerReady
	pm.subagentReady = subagentReady
	pm.mu.Unlock()
}

func (pm *pairMuxServer) RefreshModels(ctx context.Context) {
	pID := pm.fetchFirstUpstreamModel(ctx, pm.planner.BaseURL)
	sID := pm.fetchFirstUpstreamModel(ctx, pm.subagent.BaseURL)
	pm.mu.Lock()
	if pID != "" {
		pm.plannerUpstreamID = pID
	}
	if sID != "" {
		pm.subagentUpstreamID = sID
	}
	pm.mu.Unlock()
}

func (pm *pairMuxServer) fetchFirstUpstreamModel(ctx context.Context, baseURL string) string {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(baseURL, "/")+"/v1/models", nil)
	if err != nil {
		return ""
	}
	resp, err := pm.probeClient.Do(req)
	if err != nil {
		return ""
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return ""
	}
	var payload struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 256*1024)).Decode(&payload); err != nil {
		return ""
	}
	for _, item := range payload.Data {
		if id := strings.TrimSpace(item.ID); id != "" {
			return id
		}
	}
	return ""
}

func (pm *pairMuxServer) authorize(r *http.Request) bool {
	if pm.expectedAPIKey == "" {
		return true
	}
	var presented string
	if authz := strings.TrimSpace(r.Header.Get("Authorization")); len(authz) > 7 && strings.EqualFold(authz[:7], "Bearer ") {
		presented = strings.TrimSpace(authz[7:])
	} else if xkey := strings.TrimSpace(r.Header.Get("X-API-Key")); xkey != "" {
		presented = xkey
	}
	if presented == "" {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(presented), []byte(pm.expectedAPIKey)) == 1
}

func (pm *pairMuxServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path == "/health" || r.URL.Path == "/healthz" {
		pm.handleHealth(w)
		return
	}

	if !pm.authorize(r) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusUnauthorized)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"error": map[string]any{
				"message": "invalid or missing API key",
				"type":    "authentication_error",
			},
		})
		return
	}

	if r.Method == http.MethodGet && (r.URL.Path == "/v1/models" || r.URL.Path == "/models") {
		pm.handleModels(w, r)
		return
	}

	pm.handleProxy(w, r)
}

func (pm *pairMuxServer) handleHealth(w http.ResponseWriter) {
	pm.mu.RLock()
	pReady := pm.plannerReady
	sReady := pm.subagentReady
	pID := pm.plannerUpstreamID
	sID := pm.subagentUpstreamID
	pm.mu.RUnlock()

	w.Header().Set("Content-Type", "application/json")
	status := http.StatusOK
	label := "ok"
	if !pReady || !sReady {
		status = http.StatusServiceUnavailable
		label = "loading"
	}
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"status": label,
		"pair":   true,
		"planner": map[string]any{
			"alias":          pm.planner.Alias,
			"engine":         pm.planner.Engine,
			"ready":          pReady,
			"upstream_model": pID,
		},
		"subagent": map[string]any{
			"alias":          pm.subagent.Alias,
			"engine":         pm.subagent.Engine,
			"ready":          sReady,
			"upstream_model": sID,
		},
	})
}

func (pm *pairMuxServer) handleModels(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
	defer cancel()
	pm.RefreshModels(ctx)

	pm.mu.RLock()
	pUp := pm.plannerUpstreamID
	sUp := pm.subagentUpstreamID
	pm.mu.RUnlock()

	now := time.Now().Unix()
	seen := map[string]bool{}
	var data []map[string]any
	addEntry := func(id, ownedBy, role, upstream string) {
		id = strings.TrimSpace(id)
		if id == "" || seen[strings.ToLower(id)] {
			return
		}
		seen[strings.ToLower(id)] = true
		entry := map[string]any{
			"id":                id,
			"object":            "model",
			"created":           now,
			"owned_by":          ownedBy,
			"llamawatcher_role": role,
		}
		if upstream != "" {
			entry["upstream_model"] = upstream
		}
		data = append(data, entry)
	}

	addEntry(pm.planner.Alias, pm.planner.Engine, "planner", pUp)
	addEntry(pm.subagent.Alias, pm.subagent.Engine, "subagent", sUp)
	if pUp != "" {
		addEntry(pUp, pm.planner.Engine, "planner", pUp)
	}
	if sUp != "" {
		addEntry(sUp, pm.subagent.Engine, "subagent", sUp)
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data":   data,
	})
}

func (pm *pairMuxServer) handleProxy(w http.ResponseWriter, r *http.Request) {
	var bodyBytes []byte
	var reqModel string

	if r.Body != nil && (r.Method == http.MethodPost || r.Method == http.MethodPut || r.Method == http.MethodPatch) {
		var err error
		bodyBytes, err = io.ReadAll(io.LimitReader(r.Body, 32*1024*1024))
		_ = r.Body.Close()
		if err != nil {
			http.Error(w, "read request body failed", http.StatusBadRequest)
			return
		}
		var peek struct {
			Model string `json:"model"`
		}
		if json.Unmarshal(bodyBytes, &peek) == nil {
			reqModel = strings.TrimSpace(peek.Model)
		}
	}

	useSubagent, targetUpstreamID := pm.routeTarget(reqModel)

	// Rewrite alias/fallback model name to the chosen backend's served upstream ID when known,
	// preserving every other JSON field untouched so strict engines (Basalt/Strata) accept aliases seamlessly.
	if len(bodyBytes) > 0 && targetUpstreamID != "" && !strings.EqualFold(reqModel, targetUpstreamID) {
		if rewritten, ok := rewriteJSONModelField(bodyBytes, targetUpstreamID); ok {
			bodyBytes = rewritten
		}
	}

	if bodyBytes != nil {
		r.Body = io.NopCloser(bytes.NewReader(bodyBytes))
		r.ContentLength = int64(len(bodyBytes))
		r.Header.Set("Content-Length", strconv.Itoa(len(bodyBytes)))
	}
	// Strip external Authorization before forwarding to loopback child processes.
	r.Header.Del("Authorization")
	r.Header.Del("X-API-Key")

	if useSubagent {
		pm.subagentProxy.ServeHTTP(w, r)
		return
	}
	pm.plannerProxy.ServeHTTP(w, r)
}

func (pm *pairMuxServer) routeTarget(requestedModel string) (useSubagent bool, upstreamID string) {
	pm.mu.RLock()
	pUp := pm.plannerUpstreamID
	sUp := pm.subagentUpstreamID
	pm.mu.RUnlock()

	req := strings.ToLower(strings.TrimSpace(requestedModel))
	if req != "" {
		subAlias := strings.ToLower(strings.TrimSpace(pm.subagent.Alias))
		subStem := strings.ToLower(modelFileStem(pm.subagent.ModelHint))
		subUpLow := strings.ToLower(strings.TrimSpace(sUp))

		if (subAlias != "" && (req == subAlias || strings.HasPrefix(req, subAlias+":") || strings.HasPrefix(req, subAlias+"/"))) ||
			(subUpLow != "" && req == subUpLow) ||
			(subStem != "" && req == subStem) {
			return true, sUp
		}
	}
	return false, pUp
}

func modelFileStem(modelPath string) string {
	base := filepath.Base(strings.TrimSpace(modelPath))
	ext := filepath.Ext(base)
	return strings.TrimSuffix(base, ext)
}

func rewriteJSONModelField(raw []byte, newModel string) ([]byte, bool) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return nil, false
	}
	encoded, err := json.Marshal(newModel)
	if err != nil {
		return nil, false
	}
	obj["model"] = json.RawMessage(encoded)
	out, err := json.Marshal(obj)
	if err != nil {
		return nil, false
	}
	return out, true
}

func pickFreeLoopbackPort(preferred int, exclude int) (int, error) {
	if preferred > 0 && preferred != exclude {
		if ln, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", preferred)); err == nil {
			_ = ln.Close()
			return preferred, nil
		}
	}
	for attempt := 0; attempt < 8; attempt++ {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			return 0, err
		}
		port := ln.Addr().(*net.TCPAddr).Port
		_ = ln.Close()
		if port != exclude {
			return port, nil
		}
	}
	return 0, errors.New("could not allocate free loopback port")
}

func readTrimmedKeyFile(path string) (string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(b)), nil
}
