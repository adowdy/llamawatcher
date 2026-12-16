package router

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
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
	"github.com/adowdy/llamawatcher/internal/runner"
)

const maxRouterBodyBytes = 32 * 1024 * 1024

// RunnerController abstracts *runner.Manager for production and deterministic tests.
type RunnerController interface {
	GetStatus() runner.Status
	Start(rc config.RunConfig) error
	Stop() error
}

// ConfigLookup resolves a RunConfig by ID from active workspace configs.
type ConfigLookup func(id string) (config.RunConfig, error)

// Proxy serves an OpenAI-compatible /v1 model router over a single-slot inference runner.
type Proxy struct {
	mu             sync.RWMutex
	swapMu         sync.Mutex
	ctrl           RunnerController
	lookup         ConfigLookup
	cfg            Config
	activeAlias    string
	inFlight       int
	lastActivity   time.Time
	startupTimeout time.Duration
	stopCh         chan struct{}
	secretResolver func(raw string) string
	upstreamKeyFn  func(configID string) string
}

// SetSecretResolver registers a function that expands ${secret:...} values (e.g. for router API key).
func (p *Proxy) SetSecretResolver(fn func(raw string) string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.secretResolver = fn
}

// SetUpstreamKeyFunc registers an optional function returning the Bearer key to send upstream for a config ID.
func (p *Proxy) SetUpstreamKeyFunc(fn func(configID string) string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.upstreamKeyFn = fn
}

func NewProxy(ctrl RunnerController, lookup ConfigLookup, cfg Config) *Proxy {
	if cfg.Routes == nil {
		cfg.Routes = map[string]string{}
	}
	p := &Proxy{
		ctrl:           ctrl,
		lookup:         lookup,
		cfg:            cloneConfig(cfg),
		startupTimeout: 180 * time.Second,
		stopCh:         make(chan struct{}),
	}
	go p.idleLoop(1 * time.Second)
	return p
}

// Close shuts down the background idle-unload watcher.
func (p *Proxy) Close() {
	select {
	case <-p.stopCh:
	default:
		close(p.stopCh)
	}
}

func cloneConfig(c Config) Config {
	out := c
	out.Routes = make(map[string]string, len(c.Routes))
	for k, v := range c.Routes {
		kClean := strings.TrimSpace(k)
		vClean := strings.TrimSpace(v)
		if kClean != "" && vClean != "" {
			out.Routes[kClean] = vClean
		}
	}
	return out
}

func (p *Proxy) UpdateConfig(cfg Config) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.cfg = cloneConfig(cfg)
}

func (p *Proxy) GetConfig() Config {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return cloneConfig(p.cfg)
}

func (p *Proxy) Status() Status {
	p.mu.RLock()
	cfg := cloneConfig(p.cfg)
	alias := p.activeAlias
	inFlight := p.inFlight
	lastAct := p.lastActivity
	p.mu.RUnlock()

	activeID := ""
	if p.ctrl != nil {
		activeID = p.ctrl.GetStatus().ActiveConfigID
	}
	return Status{
		Enabled:        cfg.Enabled,
		ActiveAlias:    alias,
		ActiveConfigID: activeID,
		InFlight:       inFlight,
		LastRequestAt:  lastAct,
		IdleUnloadSec:  cfg.IdleUnloadSec,
		Routes:         cfg.Routes,
	}
}

// AuthorizeRequest checks Bearer API key (or loopback when no API key is configured) while router is enabled.
func (p *Proxy) AuthorizeRequest(r *http.Request) bool {
	p.mu.RLock()
	enabled := p.cfg.Enabled
	apiKey := strings.TrimSpace(p.cfg.APIKey)
	resolver := p.secretResolver
	p.mu.RUnlock()
	if !enabled {
		return false
	}
	if resolver != nil && apiKey != "" {
		apiKey = strings.TrimSpace(resolver(apiKey))
	}
	if apiKey == "" {
		return isLoopbackAddr(r.RemoteAddr)
	}
	authz := strings.TrimSpace(r.Header.Get("Authorization"))
	if strings.HasPrefix(strings.ToLower(authz), "bearer ") {
		tok := strings.TrimSpace(authz[7:])
		if subtle.ConstantTimeCompare([]byte(tok), []byte(apiKey)) == 1 {
			return true
		}
	}
	if xk := strings.TrimSpace(r.Header.Get("X-API-Key")); xk != "" {
		if subtle.ConstantTimeCompare([]byte(xk), []byte(apiKey)) == 1 {
			return true
		}
	}
	return false
}

func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	p.mu.RLock()
	cfg := cloneConfig(p.cfg)
	p.mu.RUnlock()

	if !cfg.Enabled {
		writeRouterError(w, http.StatusServiceUnavailable, "OpenAI model router is disabled; enable it in Settings")
		return
	}

	if r.URL.Path == "/v1/models" && r.Method == http.MethodGet {
		p.handleModelsList(w, cfg)
		return
	}

	if !strings.HasPrefix(r.URL.Path, "/v1/") {
		writeRouterError(w, http.StatusNotFound, "not found")
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, maxRouterBodyBytes)
	bodyBytes, err := io.ReadAll(r.Body)
	if err != nil {
		writeRouterError(w, http.StatusBadRequest, "read request body: "+err.Error())
		return
	}

	var reqMeta struct {
		Model string `json:"model"`
	}
	_ = json.Unmarshal(bodyBytes, &reqMeta)
	requestedModel := strings.TrimSpace(reqMeta.Model)

	targetID, alias, ok := resolveTargetConfig(cfg, requestedModel)
	if !ok {
		writeRouterError(w, http.StatusBadRequest, fmt.Sprintf("unknown router model %q; configure alias in Settings", requestedModel))
		return
	}

	endpointURL, err := p.ensureHealthyTarget(r.Context(), alias, targetID)
	if err != nil {
		writeRouterError(w, http.StatusBadGateway, err.Error())
		return
	}

	targetURL, err := url.Parse(endpointURL)
	if err != nil {
		writeRouterError(w, http.StatusBadGateway, "invalid upstream URL: "+err.Error())
		return
	}

	p.mu.Lock()
	p.inFlight++
	p.lastActivity = time.Now()
	p.activeAlias = alias
	p.mu.Unlock()
	defer func() {
		p.mu.Lock()
		if p.inFlight > 0 {
			p.inFlight--
		}
		p.lastActivity = time.Now()
		p.mu.Unlock()
	}()

	p.mu.RLock()
	upstreamFn := p.upstreamKeyFn
	p.mu.RUnlock()
	upstreamKey := ""
	if upstreamFn != nil {
		upstreamKey = strings.TrimSpace(upstreamFn(targetID))
	}

	proxy := &httputil.ReverseProxy{
		FlushInterval: -1,
		Director: func(outReq *http.Request) {
			outReq.URL.Scheme = targetURL.Scheme
			outReq.URL.Host = targetURL.Host
			outReq.Host = targetURL.Host
			if upstreamKey != "" {
				outReq.Header.Set("Authorization", "Bearer "+upstreamKey)
			}
			outReq.Body = io.NopCloser(bytes.NewReader(bodyBytes))
			outReq.ContentLength = int64(len(bodyBytes))
			outReq.GetBody = func() (io.ReadCloser, error) {
				return io.NopCloser(bytes.NewReader(bodyBytes)), nil
			}
		},
		ErrorHandler: func(rw http.ResponseWriter, _ *http.Request, perr error) {
			writeRouterError(rw, http.StatusBadGateway, "upstream inference proxy error: "+perr.Error())
		},
	}
	proxy.ServeHTTP(w, r)
}

func (p *Proxy) handleModelsList(w http.ResponseWriter, cfg Config) {
	aliases := make([]string, 0, len(cfg.Routes))
	for a := range cfg.Routes {
		aliases = append(aliases, a)
	}
	sort.Strings(aliases)
	data := make([]map[string]any, 0, len(aliases))
	for _, a := range aliases {
		data = append(data, map[string]any{
			"id":       a,
			"object":   "model",
			"owned_by": "llamawatcher-router",
			"config":   cfg.Routes[a],
		})
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data":   data,
	})
}

func resolveTargetConfig(cfg Config, requested string) (configID string, alias string, ok bool) {
	if requested == "" {
		// If a single route exists, default to it; otherwise reject ambiguous empty model.
		if len(cfg.Routes) == 1 {
			for a, id := range cfg.Routes {
				return id, a, true
			}
		}
		return "", "", false
	}
	if id, found := cfg.Routes[requested]; found && id != "" {
		return id, requested, true
	}
	// Fallback: allow targeting a config ID directly if listed as route target.
	for a, id := range cfg.Routes {
		if id == requested {
			return id, a, true
		}
	}
	return "", "", false
}

func (p *Proxy) ensureHealthyTarget(ctx context.Context, alias, targetID string) (string, error) {
	if p.ctrl == nil || p.lookup == nil {
		return "", errors.New("router controller unavailable")
	}

	p.swapMu.Lock()
	defer p.swapMu.Unlock()

	st := p.ctrl.GetStatus()
	if st.ActiveConfigID == targetID && st.State == runner.StateHealthy && st.EndpointURL != "" {
		p.mu.Lock()
		p.activeAlias = alias
		p.lastActivity = time.Now()
		p.mu.Unlock()
		return st.EndpointURL, nil
	}

	rc, err := p.lookup(targetID)
	if err != nil {
		return "", fmt.Errorf("lookup target config %q: %w", targetID, err)
	}

	if err := p.ctrl.Start(rc); err != nil {
		return "", fmt.Errorf("start config %q: %w", targetID, err)
	}

	p.mu.RLock()
	timeout := p.startupTimeout
	p.mu.RUnlock()
	if timeout <= 0 {
		timeout = 180 * time.Second
	}

	deadline := time.Now().Add(timeout)
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()

	for {
		cur := p.ctrl.GetStatus()
		if cur.ActiveConfigID == targetID && cur.State == runner.StateHealthy && cur.EndpointURL != "" {
			p.mu.Lock()
			p.activeAlias = alias
			p.lastActivity = time.Now()
			p.mu.Unlock()
			return cur.EndpointURL, nil
		}
		if cur.State == runner.StateCrashed || (cur.State == runner.StateStopped && cur.LastError != "") {
			return "", fmt.Errorf("target %q failed to start (%s): %s", targetID, cur.State, cur.LastError)
		}
		if time.Now().After(deadline) {
			return "", fmt.Errorf("timed out waiting for %q to become healthy", targetID)
		}
		select {
		case <-ctx.Done():
			return "", ctx.Err()
		case <-ticker.C:
		}
	}
}

func (p *Proxy) idleLoop(interval time.Duration) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-p.stopCh:
			return
		case <-ticker.C:
			p.checkIdleUnload()
		}
	}
}

func (p *Proxy) checkIdleUnload() {
	if p.ctrl == nil {
		return
	}
	p.mu.RLock()
	cfg := p.cfg
	inFlight := p.inFlight
	lastAct := p.lastActivity
	p.mu.RUnlock()

	if !cfg.Enabled || cfg.IdleUnloadSec <= 0 || inFlight > 0 || lastAct.IsZero() {
		return
	}
	if time.Since(lastAct) < time.Duration(cfg.IdleUnloadSec)*time.Second {
		return
	}

	st := p.ctrl.GetStatus()
	if st.State != runner.StateHealthy && st.State != runner.StateStarting {
		return
	}
	if p.swapMu.TryLock() {
		defer p.swapMu.Unlock()
		p.mu.RLock()
		stillIdle := p.inFlight == 0 && time.Since(p.lastActivity) >= time.Duration(p.cfg.IdleUnloadSec)*time.Second
		p.mu.RUnlock()
		if stillIdle {
			_ = p.ctrl.Stop()
			p.mu.Lock()
			p.activeAlias = ""
			p.lastActivity = time.Time{}
			p.mu.Unlock()
		}
	}
}

func isLoopbackAddr(remoteAddr string) bool {
	host, _, err := net.SplitHostPort(remoteAddr)
	if err != nil {
		host = remoteAddr
	}
	ip := net.ParseIP(strings.TrimSpace(host))
	return ip != nil && ip.IsLoopback()
}

func writeRouterError(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    "router_error",
		},
	})
}
