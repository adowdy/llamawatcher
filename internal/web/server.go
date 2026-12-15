package web

import (
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/adowdy/llamawatcher/internal/bench"
	"github.com/adowdy/llamawatcher/internal/config"
	"github.com/adowdy/llamawatcher/internal/gpu"
	"github.com/adowdy/llamawatcher/internal/runner"
)

//go:embed static/*
var staticFS embed.FS

type ConfigView struct {
	Config  config.RunConfig      `json:"config"`
	Preview config.CommandPreview `json:"preview"`
}

type Server struct {
	configsDir string
	appCfg     config.AppConfig
	manager    *runner.Manager
	bench      *bench.Manager
}

func NewServer(configsDir string, appCfg config.AppConfig, manager *runner.Manager, benchMgr *bench.Manager) *Server {
	return &Server{
		configsDir: configsDir,
		appCfg:     appCfg,
		manager:    manager,
		bench:      benchMgr,
	}
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("GET /api/status", s.handleStatus)
	mux.HandleFunc("GET /api/gpus", s.handleGPUs)
	mux.HandleFunc("GET /api/app-config", s.handleAppConfig)
	mux.HandleFunc("GET /api/configs", s.handleListConfigs)
	mux.HandleFunc("POST /api/configs/reload", s.handleReloadConfigs)
	mux.HandleFunc("PUT /api/configs/{id}", s.handleSaveConfig)
	mux.HandleFunc("POST /api/configs/{id}/duplicate", s.handleDuplicateConfig)
	mux.HandleFunc("DELETE /api/configs/{id}", s.handleDeleteConfig)
	mux.HandleFunc("POST /api/configs/preview", s.handlePreviewYAML)

	mux.HandleFunc("POST /api/runner/start", s.handleStart)
	mux.HandleFunc("POST /api/runner/stop", s.handleStop)
	mux.HandleFunc("POST /api/runner/restart", s.handleRestart)

	mux.HandleFunc("GET /api/logs", s.handleGetLogs)
	mux.HandleFunc("POST /api/logs/clear", s.handleClearLogs)
	mux.HandleFunc("GET /api/logs/stream", s.handleStreamLogs)

	mux.HandleFunc("GET /api/bench/suites", s.handleBenchSuites)
	mux.HandleFunc("POST /api/bench/suites/reload", s.handleBenchReloadSuites)
	mux.HandleFunc("GET /api/bench/state", s.handleBenchState)
	mux.HandleFunc("POST /api/bench/run", s.handleBenchRun)
	mux.HandleFunc("POST /api/bench/cancel", s.handleBenchCancel)
	mux.HandleFunc("POST /api/bench/history/clear", s.handleBenchClearHistory)

	sub, err := fs.Sub(staticFS, "static")
	if err == nil {
		mux.Handle("GET /", http.FileServer(http.FS(sub)))
	}

	return mux
}

func (s *Server) handleStatus(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.manager.GetStatus())
}

func (s *Server) handleGPUs(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, gpu.Query(r.Context()))
}

func (s *Server) handleAppConfig(w http.ResponseWriter, _ *http.Request) {
	appCfg, err := config.LoadAppConfig(s.configsDir)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	s.appCfg = appCfg
	s.manager.UpdateAppConfig(appCfg)
	writeJSON(w, http.StatusOK, map[string]any{
		"configs_dir": s.configsDir,
		"app_config":  appCfg,
	})
}

func (s *Server) handleListConfigs(w http.ResponseWriter, _ *http.Request) {
	appCfg, err := config.LoadAppConfig(s.configsDir)
	if err == nil {
		s.appCfg = appCfg
		s.manager.UpdateAppConfig(appCfg)
	}

	configs, err := config.LoadAllRunConfigs(s.configsDir)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}

	views := make([]ConfigView, 0, len(configs))
	for _, rc := range configs {
		views = append(views, ConfigView{
			Config:  rc,
			Preview: config.BuildCommand(s.appCfg, rc),
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"configs_dir": s.configsDir,
		"configs":     views,
	})
}

func (s *Server) handleReloadConfigs(w http.ResponseWriter, r *http.Request) {
	s.handleListConfigs(w, r)
}

func (s *Server) handlePreviewYAML(w http.ResponseWriter, r *http.Request) {
	var body struct {
		ID      string `json:"id"`
		RawYAML string `json:"raw_yaml"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body")
		return
	}
	id := body.ID
	if id == "" {
		id = "preview"
	}
	rc, err := config.ParseRunConfigYAML(body.RawYAML, id)
	if err != nil {
		writeError(w, http.StatusBadRequest, "YAML parse error: "+err.Error())
		return
	}
	writeJSON(w, http.StatusOK, ConfigView{
		Config:  rc,
		Preview: config.BuildCommand(s.appCfg, rc),
	})
}

func (s *Server) handleSaveConfig(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	var body struct {
		RawYAML string `json:"raw_yaml"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body")
		return
	}
	rc, err := config.SaveRunConfigYAML(s.configsDir, id, body.RawYAML)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, ConfigView{
		Config:  rc,
		Preview: config.BuildCommand(s.appCfg, rc),
	})
}

func (s *Server) handleDuplicateConfig(w http.ResponseWriter, r *http.Request) {
	srcID := r.PathValue("id")
	var body struct {
		NewID string `json:"new_id"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body")
		return
	}
	newID := strings.TrimSpace(body.NewID)
	if err := config.ValidateID(newID); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	srcCfg, err := s.findConfig(srcID)
	if err != nil {
		writeError(w, http.StatusNotFound, err.Error())
		return
	}
	targetPath := filepath.Join(s.configsDir, newID+".yaml")
	if _, err := os.Stat(targetPath); err == nil {
		writeError(w, http.StatusConflict, fmt.Sprintf("config %q already exists", newID))
		return
	}
	rc, err := config.SaveRunConfigYAML(s.configsDir, newID, srcCfg.RawYAML)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, ConfigView{
		Config:  rc,
		Preview: config.BuildCommand(s.appCfg, rc),
	})
}

func (s *Server) handleDeleteConfig(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if err := config.ValidateID(id); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	st := s.manager.GetStatus()
	if st.ActiveConfigID == id && s.manager.IsRunning() {
		writeError(w, http.StatusConflict, "stop the running server before deleting its config")
		return
	}
	rc, err := s.findConfig(id)
	if err != nil {
		writeError(w, http.StatusNotFound, err.Error())
		return
	}
	if err := os.Remove(rc.FilePath); err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"deleted": id})
}

func (s *Server) handleStart(w http.ResponseWriter, r *http.Request) {
	var body struct {
		ID string `json:"id"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil || strings.TrimSpace(body.ID) == "" {
		writeError(w, http.StatusBadRequest, "missing config id")
		return
	}
	rc, err := s.findConfig(body.ID)
	if err != nil {
		writeError(w, http.StatusNotFound, err.Error())
		return
	}
	if err := s.manager.Start(rc); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, s.manager.GetStatus())
}

func (s *Server) handleStop(w http.ResponseWriter, _ *http.Request) {
	if err := s.manager.Stop(); err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, s.manager.GetStatus())
}

func (s *Server) handleRestart(w http.ResponseWriter, r *http.Request) {
	var body struct {
		ID string `json:"id"`
	}
	_ = json.NewDecoder(r.Body).Decode(&body)
	id := strings.TrimSpace(body.ID)
	if id == "" {
		id = s.manager.GetStatus().ActiveConfigID
	}
	if id == "" {
		writeError(w, http.StatusBadRequest, "no config id specified or active")
		return
	}
	rc, err := s.findConfig(id)
	if err != nil {
		writeError(w, http.StatusNotFound, err.Error())
		return
	}
	if err := s.manager.Start(rc); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, s.manager.GetStatus())
}

func (s *Server) handleGetLogs(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"logs": s.manager.GetLogs(),
	})
}

func (s *Server) handleClearLogs(w http.ResponseWriter, _ *http.Request) {
	s.manager.ClearLogs()
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func (s *Server) handleStreamLogs(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeError(w, http.StatusInternalServerError, "streaming unsupported")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	ch, cancel := s.manager.Subscribe()
	defer cancel()

	// Send initial status snapshot immediately on connect.
	initEv := runner.StreamEvent{Type: "status", Status: ptrStatus(s.manager.GetStatus())}
	if b, err := json.Marshal(initEv); err == nil {
		_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
		flusher.Flush()
	}

	for {
		select {
		case <-r.Context().Done():
			return
		case ev, open := <-ch:
			if !open {
				return
			}
			b, err := json.Marshal(ev)
			if err != nil {
				continue
			}
			_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
			flusher.Flush()
		}
	}
}

func (s *Server) findConfig(id string) (config.RunConfig, error) {
	configs, err := config.LoadAllRunConfigs(s.configsDir)
	if err != nil {
		return config.RunConfig{}, err
	}
	for _, rc := range configs {
		if rc.ID == id {
			return rc, nil
		}
	}
	return config.RunConfig{}, errors.New("config not found: " + id)
}

func ptrStatus(st runner.Status) *runner.Status {
	return &st
}

func decodeJSONBody(w http.ResponseWriter, r *http.Request, dst any) error {
	r.Body = http.MaxBytesReader(w, r.Body, 2<<20)
	return json.NewDecoder(r.Body).Decode(dst)
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]string{"error": msg})
}

func (s *Server) handleBenchSuites(w http.ResponseWriter, _ *http.Request) {
	if s.bench == nil {
		writeJSON(w, http.StatusOK, map[string]any{"suites": []any{}})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"suites": s.bench.ListSuites()})
}

func (s *Server) handleBenchReloadSuites(w http.ResponseWriter, _ *http.Request) {
	if s.bench == nil {
		writeJSON(w, http.StatusOK, map[string]any{"suites": []any{}})
		return
	}
	if err := s.bench.ReloadSuites(); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"suites": s.bench.ListSuites()})
}

func (s *Server) handleBenchState(w http.ResponseWriter, _ *http.Request) {
	if s.bench == nil {
		writeJSON(w, http.StatusOK, map[string]any{"active": nil, "history": []any{}})
		return
	}
	active, history := s.bench.GetState()
	writeJSON(w, http.StatusOK, map[string]any{
		"active":  active,
		"history": history,
	})
}

func (s *Server) handleBenchRun(w http.ResponseWriter, r *http.Request) {
	if s.bench == nil {
		writeError(w, http.StatusServiceUnavailable, "benchmark manager not initialized")
		return
	}
	var body struct {
		SuiteID string `json:"suite_id"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil || strings.TrimSpace(body.SuiteID) == "" {
		writeError(w, http.StatusBadRequest, "missing suite_id")
		return
	}
	st := s.manager.GetStatus()
	rc, err := s.findConfig(st.ActiveConfigID)
	if err != nil {
		writeError(w, http.StatusBadRequest, "no active healthy config found: "+err.Error())
		return
	}
	run, err := s.bench.Start(strings.TrimSpace(body.SuiteID), st, rc, s.appCfg)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusAccepted, run)
}

func (s *Server) handleBenchCancel(w http.ResponseWriter, _ *http.Request) {
	if s.bench == nil {
		writeError(w, http.StatusServiceUnavailable, "benchmark manager not initialized")
		return
	}
	if err := s.bench.Cancel(); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	active, _ := s.bench.GetState()
	writeJSON(w, http.StatusOK, map[string]any{"active": active})
}

func (s *Server) handleBenchClearHistory(w http.ResponseWriter, _ *http.Request) {
	if s.bench == nil {
		writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
		return
	}
	if err := s.bench.ClearHistory(); err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}
