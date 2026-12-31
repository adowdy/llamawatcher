package web

import (
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/adowdy/llamawatcher/internal/auth"
	"github.com/adowdy/llamawatcher/internal/bench"
	"github.com/adowdy/llamawatcher/internal/config"
	"github.com/adowdy/llamawatcher/internal/forensics"
	"github.com/adowdy/llamawatcher/internal/gpu"
	"github.com/adowdy/llamawatcher/internal/runner"
	"github.com/adowdy/llamawatcher/internal/secrets"
	"github.com/adowdy/llamawatcher/internal/sysinfo"
)

func callerPrincipal(r *http.Request) auth.Principal {
	if r != nil {
		if p, ok := auth.PrincipalFromContext(r.Context()); ok {
			return p
		}
	}
	return auth.Principal{Role: auth.RoleAdmin}
}

func writeCodedError(w http.ResponseWriter, status int, msg, code, configID string) {
	payload := map[string]any{
		"error": msg,
		"code":  code,
	}
	if configID != "" {
		payload["config_id"] = configID
	}
	writeJSON(w, status, payload)
}

func (s *Server) enforceRolePolicy(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		p := callerPrincipal(r)
		if p.Role == auth.RoleAdmin {
			next.ServeHTTP(w, r)
			return
		}
		if !isAllowedForRole(p, r.Method, r.URL.Path) {
			writeCodedError(w, http.StatusForbidden,
				fmt.Sprintf("endpoint %s %s is not permitted for %s token", r.Method, r.URL.Path, p.Role),
				"insufficient_role", "")
			return
		}
		next.ServeHTTP(w, r)
	})
}

func isAllowedForRole(p auth.Principal, method, path string) bool {
	if p.Role == auth.RoleAdmin {
		return true
	}
	if method == http.MethodGet || method == http.MethodHead {
		if !strings.HasPrefix(path, "/api/") && path != "/llms.txt" {
			return true
		}
		switch path {
		case "/llms.txt",
			"/api/agent/env",
			"/api/status",
			"/api/system",
			"/api/gpus",
			"/api/hardware/profile",
			"/api/recommendations",
			"/api/engines",
			"/api/runtimes",
			"/api/models",
			"/api/configs",
			"/api/runtime/schema",
			"/api/logs",
			"/api/logs/stream",
			"/api/crashes",
			"/api/bench/suites",
			"/api/bench/state":
			return true
		}
		if strings.HasPrefix(path, "/api/configs/") && strings.HasSuffix(path, "/agent-context") {
			rest := strings.TrimSuffix(strings.TrimPrefix(path, "/api/configs/"), "/agent-context")
			return rest != "" && !strings.Contains(rest, "/")
		}
		return false
	}

	if p.Role == auth.RoleRunner && method == http.MethodPost {
		switch path {
		case "/api/runner/start", "/api/runner/stop", "/api/runner/restart":
			return true
		case "/api/bench/run", "/api/bench/cancel":
			return p.AllowBench
		}
	}
	return false
}

func redactConfigView(v ConfigView) ConfigView {
	v.Config.RawYAML = secrets.RedactYAML(v.Config.RawYAML)
	v.Config.Env = secrets.RedactEnv(v.Config.Env)
	v.Preview.Env = secrets.RedactEnv(v.Preview.Env)
	v.Preview.CommandLine = secrets.RedactCommandLine(v.Preview.CommandLine)
	if len(v.Config.Args) > 0 {
		copied := make(map[string]any, len(v.Config.Args))
		for k, val := range v.Config.Args {
			norm := strings.TrimLeft(strings.ToLower(strings.TrimSpace(k)), "-")
			s := strings.TrimSpace(fmt.Sprint(val))
			if norm == "api-key" && s != "" && !secrets.ContainsPlaceholder(s) {
				copied[k] = "[REDACTED]"
			} else {
				copied[k] = val
			}
		}
		v.Config.Args = copied
	}
	return v
}

func (s *Server) handleSetRemoteApproval(w http.ResponseWriter, r *http.Request) {
	id := strings.TrimSpace(r.PathValue("id"))
	var body struct {
		AllowRemoteRun bool `json:"allow_remote_run"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body")
		return
	}
	rc, err := config.SetAllowRemoteRunYAML(s.currentConfigsDir(), id, body.AllowRemoteRun)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, s.buildConfigView(s.currentAppCfg(), rc))
}

func parseWaitTimeoutSec(r *http.Request, defaultSec, maxSec int) int {
	raw := strings.TrimSpace(r.URL.Query().Get("timeout"))
	if raw == "" {
		return defaultSec
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n <= 0 {
		return defaultSec
	}
	if n > maxSec {
		return maxSec
	}
	return n
}

func isTruthyQuery(r *http.Request, key string, extra ...string) bool {
	v := strings.ToLower(strings.TrimSpace(r.URL.Query().Get(key)))
	if v == "true" || v == "1" || v == "yes" {
		return true
	}
	for _, alt := range extra {
		if v == alt {
			return true
		}
	}
	return false
}

func (s *Server) waitForHealthyOrExit(r *http.Request, targetID string, timeout time.Duration) (runner.Status, bool) {
	deadline := time.Now().Add(timeout)
	ticker := time.NewTicker(200 * time.Millisecond)
	defer ticker.Stop()

	for {
		st := s.manager.GetStatus()
		if st.ActiveConfigID == targetID && st.State == runner.StateHealthy {
			return st, true
		}
		if st.State == runner.StateCrashed || (st.State == runner.StateStopped && st.ActiveConfigID == targetID) {
			return st, false
		}
		if time.Now().After(deadline) {
			return st, false
		}
		select {
		case <-r.Context().Done():
			return s.manager.GetStatus(), false
		case <-ticker.C:
		}
	}
}

func (s *Server) waitForBenchCompletion(r *http.Request, runID string, timeout time.Duration) (*bench.RunRecord, bool) {
	deadline := time.Now().Add(timeout)
	ticker := time.NewTicker(250 * time.Millisecond)
	defer ticker.Stop()

	for {
		active, history := s.bench.GetState()
		if active != nil && active.RunID == runID && active.Status != "running" {
			return active, true
		}
		for i := range history {
			if history[i].RunID == runID {
				rec := history[i]
				return &rec, true
			}
		}
		if time.Now().After(deadline) {
			return active, false
		}
		select {
		case <-r.Context().Done():
			return active, false
		case <-ticker.C:
		}
	}
}

func (s *Server) handleAgentEnv(w http.ResponseWriter, r *http.Request) {
	p := callerPrincipal(r)
	configsDir := s.currentConfigsDir()
	appCfg := s.currentAppCfg()
	configs, _ := config.LoadAllRunConfigs(configsDir)

	type configSummary struct {
		ID             string             `json:"id"`
		Name           string             `json:"name"`
		Engine         string             `json:"engine"`
		Port           int                `json:"port"`
		AllowRemoteRun bool               `json:"allow_remote_run"`
		BestPerf       *ConfigPerfSummary `json:"best_perf,omitempty"`
		Warnings       []string           `json:"warnings,omitempty"`
		LaunchErrors   []string           `json:"launch_errors,omitempty"`
	}
	lastRun, bestPerf := s.configActivitySnapshot()
	cfgSummaries := make([]configSummary, 0, len(configs))
	for _, rc := range configs {
		view := s.buildConfigViewWithMeta(appCfg, rc, lastRun, bestPerf)
		cfgSummaries = append(cfgSummaries, configSummary{
			ID:             rc.ID,
			Name:           rc.Name,
			Engine:         view.Preview.Engine,
			Port:           rc.Port,
			AllowRemoteRun: rc.AllowRemoteRun,
			BestPerf:       view.BestPerf,
			Warnings:       view.Preview.Warnings,
			LaunchErrors:   view.Preview.LaunchErrors,
		})
	}

	runtimesCount := 0
	if rm := s.runtimeMgr(); rm != nil {
		runtimesCount = len(rm.ListInstalled(""))
	}
	modelsCount := 0
	if mm := s.modelMgr(); mm != nil {
		modelsCount = len(mm.ListLocal())
	}

	type suiteSummary struct {
		ID   string `json:"id"`
		Name string `json:"name"`
	}
	var suitesOut []suiteSummary
	if s.bench != nil {
		for _, info := range s.bench.ListSuites() {
			suitesOut = append(suitesOut, suiteSummary{ID: info.ID, Name: info.Name})
		}
	}

	caps := s.detectCapabilities(r.Context())

	writeJSON(w, http.StatusOK, map[string]any{
		"role":               p.Role,
		"allow_bench":        p.Role == auth.RoleAdmin || (p.Role == auth.RoleRunner && p.AllowBench),
		"system":             sysinfo.Query(),
		"gpus":               gpu.Query(r.Context()),
		"hardware_profile":   caps,
		"recommended_engine": caps.RecommendedEngine,
		"active_status":      s.manager.GetStatus(),
		"configs":            cfgSummaries,
		"runtimes_count":     runtimesCount,
		"models_count":       modelsCount,
		"suites":             suitesOut,
	})
}

func (s *Server) handleLLMsTxt(w http.ResponseWriter, r *http.Request) {
	p := callerPrincipal(r)
	configs, _ := config.LoadAllRunConfigs(s.currentConfigsDir())
	st := s.manager.GetStatus()
	caps := s.detectCapabilities(r.Context())

	var b strings.Builder
	b.WriteString("# LlamaWatcher Agent Guide\n\n")
	fmt.Fprintf(&b, "- **Role**: `%s`", p.Role)
	if p.Role == auth.RoleRunner {
		fmt.Fprintf(&b, " (`allow_bench=%v`)", p.AllowBench)
	}
	b.WriteString("\n")
	fmt.Fprintf(&b, "- **Active Runner**: `%s`", st.State)
	if st.ActiveConfigID != "" {
		fmt.Fprintf(&b, " (config: `%s`, port: %d)", st.ActiveConfigID, st.Port)
	}
	b.WriteString("\n")
	if caps.TargetGPU != nil {
		fmt.Fprintf(&b, "- **Hardware Tier**: `%s` (`%s`, %.1f / %.1f GiB usable VRAM after %.1f GiB `%s` reserve) · **Recommended Engine**: `%s`\n",
			caps.VRAMTierLabel, caps.TargetGPU.Name,
			float64(caps.Headroom.UsableVRAMMiB)/1024.0, float64(caps.TargetGPU.TotalVRAMMiB)/1024.0,
			float64(caps.Headroom.VRAMReserveMiB)/1024.0, caps.Headroom.OSProfile, caps.RecommendedEngine)
	} else {
		fmt.Fprintf(&b, "- **Hardware Tier**: `%s` · **Recommended Engine**: `%s`\n", caps.VRAMTierLabel, caps.RecommendedEngine)
	}
	b.WriteString("\n## Available Configs\n")
	if len(configs) == 0 {
		b.WriteString("- _(no configs found)_\n")
	}
	for _, rc := range configs {
		tag := "[needs admin approval]"
		if rc.AllowRemoteRun {
			tag = "[approved]"
		}
		fmt.Fprintf(&b, "- `%s` (%s, %s, :%d) %s\n", rc.ID, rc.Name, rc.Engine, rc.Port, tag)
	}

	b.WriteString("\n## Recommended Low-Token Workflow\n")
	b.WriteString("1. Call `GET /api/agent/env` (or `llamawatcher env`) for hardware profile, GPUs, active status, configs (with measured speed-tier badges), and suites in one request.\n")
	b.WriteString("2. Inspect hardware-sized model fits via `GET /api/hardware/profile` and `GET /api/recommendations?engine=llama.cpp|basalt|strata` (or `GET /api/configs/{id}/agent-context` for a full tuning bundle with sibling catalog picks).\n")
	if p.Role == auth.RoleObserver {
		b.WriteString("2. Observer tokens are read-only. Inspect `GET /api/configs`, `GET /api/logs`, `GET /api/crashes`, and `GET /api/bench/state`, then propose next steps to the admin.\n")
	} else {
		b.WriteString("2. Start an approved config and wait for readiness in one call: `POST /api/runner/start?wait=healthy&timeout=180` with `{\"id\":\"<config-id>\"}` (or `llamawatcher run <id> --wait-healthy`).\n")
		b.WriteString("3. If `POST /api/runner/start` returns `403` with `code: \"approval_required\"`, DO NOT retry — ask the admin to enable **Allow remote run** on that config in the dashboard.\n")
		if p.Role == auth.RoleAdmin || p.AllowBench {
			b.WriteString("4. Run a suite and wait for scores: `POST /api/bench/run?wait=true&timeout=600` with `{\"suite_id\":\"smoke\"}` (or `llamawatcher bench run smoke --wait`).\n")
		}
		b.WriteString("5. Check bounded logs on failures: `GET /api/logs` (or `llamawatcher logs --tail 50`) and `POST /api/runner/stop` when done.\n")
	}

	if p.Role == auth.RoleAdmin {
		b.WriteString("\n## Admin Config Editing\n")
		b.WriteString("- Config YAML files live in the active `configs_dir`; use `${secret:engine_api_key}` or `${secret_file:engine_api_key}` instead of inline credentials.\n")
	}

	w.Header().Set("Content-Type", "text/markdown; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(b.String()))
}

func (s *Server) recentFailureDetails() map[string]any {
	logs := s.manager.GetLogs()
	start := 0
	if len(logs) > 25 {
		start = len(logs) - 25
	}
	lines := make([]string, 0, len(logs)-start)
	for _, entry := range logs[start:] {
		lines = append(lines, entry.Message)
	}
	cat, summary, _, _ := forensics.AnalyzeCrashLogs(lines)
	return map[string]any{
		"forensics_category": cat,
		"forensics_summary":  summary,
		"recent_logs":        lines,
	}
}
