package web

import (
	"context"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/adowdy/llamawatcher/internal/auth"
	"github.com/adowdy/llamawatcher/internal/autostart"
	"github.com/adowdy/llamawatcher/internal/bench"
	"github.com/adowdy/llamawatcher/internal/config"
	"github.com/adowdy/llamawatcher/internal/forensics"
	"github.com/adowdy/llamawatcher/internal/gpu"
	"github.com/adowdy/llamawatcher/internal/models"
	"github.com/adowdy/llamawatcher/internal/power"
	"github.com/adowdy/llamawatcher/internal/recommend"
	"github.com/adowdy/llamawatcher/internal/router"
	"github.com/adowdy/llamawatcher/internal/runner"
	"github.com/adowdy/llamawatcher/internal/runtimes"
	"github.com/adowdy/llamawatcher/internal/secrets"
	"github.com/adowdy/llamawatcher/internal/settings"
	"github.com/adowdy/llamawatcher/internal/sysinfo"
	"github.com/adowdy/llamawatcher/internal/updater"
	"github.com/adowdy/llamawatcher/internal/version"
)

//go:embed static/*
var staticFS embed.FS

// ConfigPerfSummary captures the strongest benchmark summary observed for a RunConfig.
type ConfigPerfSummary struct {
	ValueScore      float64              `json:"value_score"`
	Intelligence    float64              `json:"intelligence"`
	MaxIntelligence float64              `json:"max_intelligence,omitempty"`
	SpeedScore      float64              `json:"speed_score"`
	AvgTTFTMs       int64                `json:"avg_ttft_ms,omitempty"`
	AvgGenTPS       float64              `json:"avg_gen_tps"`
	SpeedTier       *bench.SpeedTierInfo `json:"speed_tier,omitempty"`
	SuiteID         string               `json:"suite_id,omitempty"`
	SuiteName       string               `json:"suite_name,omitempty"`
	IsFullSuite     bool                 `json:"is_full_suite,omitempty"`
}

type ConfigView struct {
	Config    config.RunConfig      `json:"config"`
	Preview   config.CommandPreview `json:"preview"`
	LastRunAt *time.Time            `json:"last_run_at,omitempty"`
	BestPerf  *ConfigPerfSummary    `json:"best_perf,omitempty"`
}

// UpdaterController abstracts the in-app self-updater for HTTP endpoints and tests.
type UpdaterController interface {
	Status() updater.Status
	CheckNow(ctx context.Context) updater.Status
	StartApply() error
}

type Server struct {
	mu                sync.RWMutex
	configsDir        string
	appCfg            config.AppConfig
	manager           *runner.Manager
	bench             *bench.Manager
	settingsStore     *settings.Store
	stateStore        *autostart.StateStore
	runtimes          *runtimes.Manager
	models            *models.Manager
	forensicsStore    *forensics.Store
	secretStore       *secrets.Store
	routerProxy       *router.Proxy
	powerMgr          *power.Manager
	updater                UpdaterController
	onSettingsChanged      func()
	onDashboardHostChanged func(newHost string) error
	gpuNamesFn             func() []string
}

func NewServer(configsDir string, appCfg config.AppConfig, manager *runner.Manager, benchMgr *bench.Manager, settingsStore *settings.Store) *Server {
	s := &Server{
		configsDir:    configsDir,
		appCfg:        appCfg,
		manager:       manager,
		bench:         benchMgr,
		settingsStore: settingsStore,
		gpuNamesFn:    gpu.CachedGPUNames,
	}
	s.runtimes = runtimes.NewManager(func() string {
		if s.settingsStore != nil {
			return s.settingsStore.Load().RuntimesDir
		}
		return s.currentAppCfg().Defaults.RuntimeDir
	})
	s.runtimes.SetEngineRuntimesDirFunc(func(eng string) string {
		if s.settingsStore != nil {
			st := s.settingsStore.Load()
			if eng != "" && eng != config.EngineLlamaCpp && st.EngineRuntimeDirs != nil {
				if dir := strings.TrimSpace(st.EngineRuntimeDirs[eng]); dir != "" {
					return dir
				}
			}
			return st.RuntimesDir
		}
		app := s.currentAppCfg()
		if eng != "" && eng != config.EngineLlamaCpp && app.Defaults.EngineRuntimeDirs != nil {
			if dir := strings.TrimSpace(app.Defaults.EngineRuntimeDirs[eng]); dir != "" {
				return dir
			}
		}
		return app.Defaults.RuntimeDir
	})
	s.runtimes.SetExtraRuntimesDirsFunc(func() []string {
		if s.settingsStore != nil {
			return s.settingsStore.Load().ExtraRuntimesDirs
		}
		return s.currentAppCfg().Defaults.ExtraRuntimesDirs
	})
	if manager != nil {
		s.powerMgr = power.NewManager(manager.Shutdown)
	} else {
		s.powerMgr = power.NewManager(nil)
	}
	s.models = models.NewManager(func() string {
		if s.settingsStore != nil {
			return s.settingsStore.Load().ModelsDir
		}
		return filepath.Join(filepath.Dir(configsDir), "models")
	})
	s.models.SetExtraModelsDirsFunc(func() []string {
		if s.settingsStore != nil {
			return s.settingsStore.Load().ExtraModelsDirs
		}
		return s.currentAppCfg().Defaults.ExtraModelsDirs
	})
	var rCfg router.Config
	if s.settingsStore != nil {
		rs := s.settingsStore.Load().Router
		rCfg = router.Config{
			Enabled:       rs.Enabled,
			Routes:        rs.Routes,
			IdleUnloadSec: rs.IdleUnloadSec,
			APIKey:        rs.APIKey,
			ModelsINIPath: rs.ModelsINIPath,
		}
	}
	s.routerProxy = router.NewProxy(manager, s.findConfig, rCfg)
	return s
}

// Router returns the OpenAI-compatible /v1 proxy handler.
func (s *Server) Router() *router.Proxy {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.routerProxy
}

// SetModelManager overrides the model library manager (useful in tests).
func (s *Server) SetModelManager(mm *models.Manager) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.models = mm
}

// SetForensicsStore attaches a crash history store for /api/crashes endpoints.
func (s *Server) SetForensicsStore(fsStore *forensics.Store) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.forensicsStore = fsStore
}

// SetStateStore attaches the autostart/runner state store for per-config last-run tracking.
func (s *Server) SetStateStore(store *autostart.StateStore) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.stateStore = store
}

// SetUpdater attaches the in-app self-updater service (release builds only).
func (s *Server) SetUpdater(u UpdaterController) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.updater = u
}

// SetOnDashboardHostChanged registers a live listener rebind callback for dashboard network access toggles.
func (s *Server) SetOnDashboardHostChanged(fn func(newHost string) error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.onDashboardHostChanged = fn
}

func (s *Server) appStateStore() *autostart.StateStore {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.stateStore
}

func (s *Server) crashStore() *forensics.Store {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.forensicsStore
}

// SetSecretStore attaches a secrets store for /api/secrets endpoints and wires router/bench key resolution.
func (s *Server) SetSecretStore(store *secrets.Store) {
	s.mu.Lock()
	s.secretStore = store
	rp := s.routerProxy
	bm := s.bench
	s.mu.Unlock()

	if store == nil {
		return
	}
	if rp != nil {
		rp.SetSecretResolver(func(raw string) string {
			resolved, _, err := secrets.ResolveString(raw, store, "")
			if err != nil {
				return raw
			}
			return resolved
		})
		rp.SetUpstreamKeyFunc(func(configID string) string {
			rc, err := s.findConfig(configID)
			if err != nil {
				return ""
			}
			if secrets.UsesSecret(rc, secrets.EngineAPIKeyName) {
				if v, ok := store.Get(secrets.EngineAPIKeyName); ok {
					return v
				}
			}
			return ""
		})
	}
	if bm != nil {
		bm.SetAPIKeyResolver(func(rc config.RunConfig) string {
			if secrets.UsesSecret(rc, secrets.EngineAPIKeyName) {
				if v, ok := store.Get(secrets.EngineAPIKeyName); ok {
					return v
				}
			}
			return ""
		})
	}
}

func (s *Server) secrets() *secrets.Store {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.secretStore
}

func (s *Server) modelMgr() *models.Manager {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.models
}

// SetPowerManager overrides the host power manager (useful in tests).
func (s *Server) SetPowerManager(pm *power.Manager) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.powerMgr = pm
}

func (s *Server) powerManager() *power.Manager {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.powerMgr
}

// SetRuntimeManager overrides the runtime manager (useful in tests).
func (s *Server) SetRuntimeManager(rm *runtimes.Manager) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.runtimes = rm
}

func (s *Server) runtimeMgr() *runtimes.Manager {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.runtimes
}

// SetGPUNamesFunc overrides the GPU name lookup used for engine preflight warnings (useful in tests).
func (s *Server) SetGPUNamesFunc(fn func() []string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.gpuNamesFn = fn
}

func (s *Server) gpuNames() []string {
	s.mu.RLock()
	fn := s.gpuNamesFn
	s.mu.RUnlock()
	if fn == nil {
		return nil
	}
	return fn()
}

// SetOnSettingsChanged registers a callback notified after settings or default-config updates.
func (s *Server) SetOnSettingsChanged(fn func()) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.onSettingsChanged = fn
}

func (s *Server) notifySettingsChanged() {
	s.mu.RLock()
	fn := s.onSettingsChanged
	s.mu.RUnlock()
	if fn != nil {
		fn()
	}
}

func (s *Server) currentConfigsDir() string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.configsDir
}

func (s *Server) allConfigsDirs() []string {
	primary := s.currentConfigsDir()
	var dirs []string
	seen := map[string]bool{}
	add := func(raw string) {
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" {
			return
		}
		clean := filepath.Clean(trimmed)
		key := strings.ToLower(clean)
		if seen[key] {
			return
		}
		seen[key] = true
		dirs = append(dirs, clean)
	}
	add(primary)
	if s.settingsStore != nil {
		for _, extra := range s.settingsStore.Load().ExtraConfigsDirs {
			add(extra)
		}
	}
	return dirs
}

func (s *Server) loadAllRunConfigs() ([]config.RunConfig, error) {
	return config.LoadAllRunConfigsMulti(s.allConfigsDirs())
}

func (s *Server) dirForConfigID(id string) string {
	if configs, err := s.loadAllRunConfigs(); err == nil {
		for _, rc := range configs {
			if rc.ID == id && strings.TrimSpace(rc.FilePath) != "" {
				return filepath.Dir(rc.FilePath)
			}
		}
	}
	return s.currentConfigsDir()
}

func (s *Server) effectiveAppCfg(base config.AppConfig) config.AppConfig {
	if s.settingsStore != nil {
		st := s.settingsStore.Load()
		merged := config.MergeWorkspaceDirs(base, st.RuntimesDir, st.ModelsDir, st.EngineRuntimeDirs, st.ExtraModelsDirs)
		return config.MergeExtraRuntimesDirs(merged, st.ExtraRuntimesDirs)
	}
	return base
}

func (s *Server) currentModelsDirs() (primary string, extras []string) {
	appCfg := s.currentAppCfg()
	primary = strings.TrimSpace(appCfg.Defaults.ModelsDir)
	extras = appCfg.Defaults.ExtraModelsDirs
	if s.settingsStore != nil {
		st := s.settingsStore.Load()
		if md := strings.TrimSpace(st.ModelsDir); md != "" {
			primary = md
		}
		extras = st.ExtraModelsDirs
	}
	return primary, settings.NormalizeExtraModelsDirs(primary, extras)
}

type starterModelStatus struct {
	Repo      string `json:"repo"`
	File      string `json:"file"`
	Name      string `json:"name"`
	Engine    string `json:"engine"`
	InLibrary bool   `json:"in_library"`
	LocalPath string `json:"local_path,omitempty"`
}

func (s *Server) quickStarterModelStatuses() []starterModelStatus {
	starters := []starterModelStatus{
		{
			Repo:   "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
			File:   "qwen2.5-0.5b-instruct-q4_k_m.gguf",
			Name:   "Qwen2.5 0.5B Instruct (Q4_K_M, ~400 MB)",
			Engine: config.EngineLlamaCpp,
		},
		{
			Repo:   "jesdga/Gemma-4-Basalt",
			File:   "Gemma-4-12B-it-F8.basalt",
			Name:   "Gemma-4-12B-it (FP8, ~13.4 GB)",
			Engine: config.EngineBasalt,
		},
	}
	mm := s.modelMgr()
	if mm == nil {
		return starters
	}
	for i := range starters {
		if foundPath, ok := mm.FindLocalFile(starters[i].Repo, starters[i].File); ok {
			starters[i].InLibrary = true
			starters[i].LocalPath = foundPath
		}
	}
	return starters
}

func (s *Server) currentAppCfg() config.AppConfig {
	s.mu.RLock()
	base := s.appCfg
	s.mu.RUnlock()
	return s.effectiveAppCfg(base)
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("GET /api/status", s.handleStatus)
	mux.HandleFunc("GET /api/system", s.handleSystem)
	mux.HandleFunc("GET /api/system/power", s.handleGetPowerStatus)
	mux.HandleFunc("POST /api/system/power", s.handleTriggerPower)
	mux.HandleFunc("POST /api/system/power/cancel", s.handleCancelPower)
	mux.HandleFunc("GET /api/updater/status", s.handleUpdaterStatus)
	mux.HandleFunc("POST /api/updater/check", s.handleUpdaterCheck)
	mux.HandleFunc("POST /api/updater/apply", s.handleUpdaterApply)
	mux.HandleFunc("GET /api/gpus", s.handleGPUs)
	mux.HandleFunc("GET /api/hardware/profile", s.handleHardwareProfile)
	mux.HandleFunc("GET /api/recommendations", s.handleRecommendations)
	mux.HandleFunc("POST /api/recommendations/create-config", s.handleCreateRecommendedConfig)
	mux.HandleFunc("GET /api/settings", s.handleGetSettings)
	mux.HandleFunc("PUT /api/settings", s.handleUpdateSettings)
	mux.HandleFunc("GET /api/settings/dashboard-network", s.handleGetDashboardNetwork)
	mux.HandleFunc("PUT /api/settings/dashboard-network", s.handleUpdateDashboardNetwork)
	mux.HandleFunc("POST /api/settings/open-folder", s.handleOpenFolder)
	mux.HandleFunc("POST /api/settings/test-webhook", s.handleTestWebhook)
	mux.HandleFunc("GET /api/crashes", s.handleListCrashes)
	mux.HandleFunc("POST /api/crashes/clear", s.handleClearCrashes)
	mux.HandleFunc("GET /api/onboarding/status", s.handleOnboardingStatus)
	mux.HandleFunc("POST /api/onboarding/complete", s.handleOnboardingComplete)
	mux.HandleFunc("POST /api/onboarding/reset", s.handleOnboardingReset)
	mux.HandleFunc("POST /api/onboarding/hello-world", s.handleOnboardingHelloWorld)
	mux.HandleFunc("GET /api/engines", s.handleListEngines)
	mux.HandleFunc("GET /api/runtimes", s.handleListRuntimes)
	mux.HandleFunc("GET /api/runtimes/catalog", s.handleRuntimeCatalog)
	mux.HandleFunc("POST /api/runtimes/install", s.handleRuntimeInstall)
	mux.HandleFunc("POST /api/runtimes/install/cancel", s.handleRuntimeInstallCancel)
	mux.HandleFunc("DELETE /api/runtimes/{id}", s.handleDeleteRuntime)
	mux.HandleFunc("GET /api/models", s.handleListModels)
	mux.HandleFunc("GET /api/models/hf", s.handleBrowseHF)
	mux.HandleFunc("POST /api/models/download", s.handleDownloadModel)
	mux.HandleFunc("POST /api/models/download/cancel", s.handleCancelModelDownload)
	mux.HandleFunc("DELETE /api/models", s.handleDeleteModel)
	mux.HandleFunc("POST /api/models/create-config", s.handleCreateConfigFromModel)
	mux.HandleFunc("GET /api/runtime/schema", s.handleRuntimeSchema)
	mux.HandleFunc("GET /api/app-config", s.handleAppConfig)
	mux.HandleFunc("GET /api/configs", s.handleListConfigs)
	mux.HandleFunc("GET /api/configs/templates", s.handleListTemplates)
	mux.HandleFunc("POST /api/configs", s.handleCreateConfig)
	mux.HandleFunc("POST /api/configs/import", s.handleImportConfig)
	mux.HandleFunc("POST /api/configs/reload", s.handleReloadConfigs)
	mux.HandleFunc("PUT /api/configs/{id}", s.handleSaveConfig)
	mux.HandleFunc("POST /api/configs/{id}/duplicate", s.handleDuplicateConfig)
	mux.HandleFunc("POST /api/configs/{id}/rename", s.handleRenameConfig)
	mux.HandleFunc("GET /api/configs/{id}/agent-context", s.handleAgentContext)
	mux.HandleFunc("POST /api/configs/{id}/apply-and-test", s.handleApplyAndTest)
	mux.HandleFunc("POST /api/configs/{id}/remote-approval", s.handleSetRemoteApproval)
	mux.HandleFunc("GET /llms.txt", s.handleLLMsTxt)
	mux.HandleFunc("GET /api/agent/env", s.handleAgentEnv)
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
	mux.HandleFunc("POST /api/bench/suites", s.handleCreateCustomSuite)
	mux.HandleFunc("PUT /api/bench/suites/{id}", s.handleSaveCustomSuite)
	mux.HandleFunc("DELETE /api/bench/suites/{id}", s.handleDeleteCustomSuite)
	mux.HandleFunc("GET /api/bench/state", s.handleBenchState)
	mux.HandleFunc("POST /api/bench/run", s.handleBenchRun)
	mux.HandleFunc("POST /api/bench/cancel", s.handleBenchCancel)
	mux.HandleFunc("POST /api/bench/history/clear", s.handleBenchClearHistory)
	mux.HandleFunc("GET /api/router", s.handleGetRouter)
	mux.HandleFunc("PUT /api/router", s.handleUpdateRouter)
	mux.HandleFunc("POST /api/router/import-ini", s.handleImportRouterINI)
	mux.HandleFunc("GET /api/secrets", s.handleListSecrets)
	mux.HandleFunc("GET /api/secrets/{name}/reveal", s.handleRevealSecret)
	mux.HandleFunc("PUT /api/secrets/{name}", s.handleSetSecret)
	mux.HandleFunc("POST /api/secrets/engine_api_key/generate", s.handleGenerateEngineAPIKey)
	mux.HandleFunc("DELETE /api/secrets/{name}", s.handleDeleteSecret)

	sub, err := fs.Sub(staticFS, "static")
	if err == nil {
		mux.Handle("GET /", http.FileServer(http.FS(sub)))
	}

	protectedMux := s.enforceRolePolicy(mux)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/v1/") || r.URL.Path == "/v1" {
			if rp := s.Router(); rp != nil {
				rp.ServeHTTP(w, r)
				return
			}
		}
		protectedMux.ServeHTTP(w, r)
	})
}

func (s *Server) handleStatus(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.manager.GetStatus())
}

func (s *Server) handleSystem(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, sysinfo.Query())
}

func (s *Server) handleGPUs(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, gpu.Query(r.Context()))
}

func (s *Server) detectCapabilities(ctx context.Context) recommend.SystemCapabilities {
	var hw runtimes.HardwareProfile
	if rm := s.runtimeMgr(); rm != nil {
		hw = rm.Hardware(ctx, false)
	} else {
		hw = runtimes.DetectHardware(ctx)
	}
	gpuSnap := gpu.Query(ctx)
	sysSnap := sysinfo.Query()
	return recommend.DetectSystemCapabilities(ctx, hw, gpuSnap, sysSnap)
}

func parseHardwareOverrideQuery(r *http.Request) recommend.HardwareOverride {
	q := r.URL.Query()
	ov := recommend.HardwareOverride{
		Preset:    strings.TrimSpace(q.Get("preset")),
		Vendor:    strings.TrimSpace(q.Get("vendor")),
		OSProfile: strings.TrimSpace(q.Get("os_profile")),
	}
	if v, err := strconv.Atoi(strings.TrimSpace(q.Get("vram_gb"))); err == nil && v > 0 {
		ov.VRAMGiB = v
	}
	if v, err := strconv.Atoi(strings.TrimSpace(q.Get("ram_gb"))); err == nil && v > 0 {
		ov.RAMGiB = v
	}
	if v, err := strconv.Atoi(strings.TrimSpace(q.Get("cores"))); err == nil && v > 0 {
		ov.PhysicalCores = v
	}
	if raw := strings.ToLower(strings.TrimSpace(q.Get("blackwell"))); raw == "true" || raw == "1" || raw == "false" || raw == "0" {
		b := raw == "true" || raw == "1"
		ov.Blackwell = &b
	}
	if raw := strings.ToLower(strings.TrimSpace(q.Get("unified"))); raw == "true" || raw == "1" || raw == "false" || raw == "0" {
		b := raw == "true" || raw == "1"
		ov.UnifiedMemory = &b
	}
	return ov
}

func (s *Server) handleHardwareProfile(w http.ResponseWriter, r *http.Request) {
	caps := s.detectCapabilities(r.Context())
	ov := parseHardwareOverrideQuery(r)
	if ov.Preset != "" || ov.VRAMGiB > 0 || ov.RAMGiB > 0 || ov.Vendor != "" || ov.OSProfile != "" || ov.Blackwell != nil || ov.UnifiedMemory != nil || ov.PhysicalCores > 0 {
		caps = recommend.ApplyOverride(caps, ov)
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"profile": caps,
		"presets": recommend.ListHardwarePresets(),
	})
}

func (s *Server) loadRecommendationCatalog() (*recommend.Catalog, error) {
	overridePath := ""
	if s.settingsStore != nil {
		overridePath = recommend.DefaultCatalogOverridePath(s.settingsStore.BaseDir())
	}
	return recommend.LoadCatalog(overridePath)
}

func (s *Server) installedEngineMap() map[string]bool {
	out := map[string]bool{
		config.EngineLlamaCpp: false,
		config.EngineBasalt:   false,
		config.EngineStrata:   false,
	}
	rm := s.runtimeMgr()
	if rm != nil {
		for eng := range out {
			if dir := strings.TrimSpace(rm.PreferredRuntimeDir(eng)); dir != "" {
				if info, err := os.Stat(dir); err == nil && info.IsDir() {
					out[eng] = true
				}
			}
		}
	}
	appCfg := s.currentAppCfg()
	for eng := range out {
		if out[eng] {
			continue
		}
		if dir := strings.TrimSpace(appCfg.Defaults.EngineRuntimeDirs[eng]); dir != "" {
			if info, err := os.Stat(dir); err == nil && info.IsDir() {
				out[eng] = true
			}
		}
	}
	if !out[config.EngineLlamaCpp] && strings.TrimSpace(appCfg.Defaults.RuntimeDir) != "" {
		if info, err := os.Stat(appCfg.Defaults.RuntimeDir); err == nil && info.IsDir() {
			out[config.EngineLlamaCpp] = true
		}
	}
	return out
}

func (s *Server) handleRecommendations(w http.ResponseWriter, r *http.Request) {
	caps := s.detectCapabilities(r.Context())
	ov := parseHardwareOverrideQuery(r)
	if ov.Preset != "" || ov.VRAMGiB > 0 || ov.RAMGiB > 0 || ov.Vendor != "" || ov.OSProfile != "" || ov.Blackwell != nil || ov.UnifiedMemory != nil || ov.PhysicalCores > 0 {
		caps = recommend.ApplyOverride(caps, ov)
	}
	cat, err := s.loadRecommendationCatalog()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "load recommendation catalog: "+err.Error())
		return
	}

	q := r.URL.Query()
	includeVision := strings.EqualFold(strings.TrimSpace(q.Get("include_vision")), "true") || strings.TrimSpace(q.Get("include_vision")) == "1"
	modelsDir, extraModelsDirs := s.currentModelsDirs()
	res := recommend.Solve(cat, caps, recommend.SolveOptions{
		Engine:          strings.TrimSpace(q.Get("engine")),
		IncludeVision:   includeVision,
		ModelsDir:       modelsDir,
		ExtraModelsDirs: extraModelsDirs,
	})

	allDirs := []string{}
	if modelsDir != "" {
		allDirs = append(allDirs, modelsDir)
	}
	allDirs = append(allDirs, extraModelsDirs...)

	writeJSON(w, http.StatusOK, map[string]any{
		"result":                res,
		"presets":               recommend.ListHardwarePresets(),
		"models_dir":            modelsDir,
		"extra_models_dirs":     extraModelsDirs,
		"all_models_dirs":       allDirs,
		"models_dir_free_bytes": sysinfo.FreeDiskBytes(modelsDir),
		"installed_engines":     s.installedEngineMap(),
	})
}

func (s *Server) newConfigNetworkDefaults(explicitPort int) (host string, port int, attachAPIKey bool) {
	port = explicitPort
	var explicitAttach *bool
	if s.settingsStore != nil {
		st := s.settingsStore.Load()
		host = strings.TrimSpace(st.DefaultEngineHost)
		if port <= 0 && st.DefaultEnginePort > 0 && st.DefaultEnginePort <= 65535 {
			port = st.DefaultEnginePort
		}
		explicitAttach = st.AutoAttachEngineAPIKey
	}
	if explicitAttach != nil {
		attachAPIKey = *explicitAttach
	} else {
		isNonLoopback := host != "" && host != "127.0.0.1" && host != "localhost" && host != "::1"
		_, hasManagedKey := s.secretStore.Get(secrets.EngineAPIKeyName)
		attachAPIKey = isNonLoopback && hasManagedKey
	}
	return host, port, attachAPIKey
}

func (s *Server) handleCreateRecommendedConfig(w http.ResponseWriter, r *http.Request) {
	var body struct {
		ModelID           string `json:"model_id"`
		QuantID           string `json:"quant_id"`
		Engine            string `json:"engine"`
		Variant           string `json:"variant"` // baseline_64k | high_intelligence_32k | floor_32k
		IncludeVision     bool   `json:"include_vision"`
		Name              string `json:"name"`
		ID                string `json:"id"`
		Port              int    `json:"port"`
		DownloadIfMissing bool   `json:"download_if_missing"`
		Preset            string `json:"preset"`
		VRAMGiB           int    `json:"vram_gb"`
		RAMGiB            int    `json:"ram_gb"`
		OSProfile         string `json:"os_profile"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON payload")
		return
	}
	if strings.TrimSpace(body.ModelID) == "" {
		writeError(w, http.StatusBadRequest, "model_id is required")
		return
	}

	caps := s.detectCapabilities(r.Context())
	ov := recommend.HardwareOverride{
		Preset:    strings.TrimSpace(body.Preset),
		VRAMGiB:   body.VRAMGiB,
		RAMGiB:    body.RAMGiB,
		OSProfile: strings.TrimSpace(body.OSProfile),
	}
	if ov.Preset != "" || ov.VRAMGiB > 0 || ov.RAMGiB > 0 || ov.OSProfile != "" {
		caps = recommend.ApplyOverride(caps, ov)
	}
	cat, err := s.loadRecommendationCatalog()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "load recommendation catalog: "+err.Error())
		return
	}

	appCfg := s.currentAppCfg()
	modelsDir, extraModelsDirs := s.currentModelsDirs()
	unifiedRes := recommend.Solve(cat, caps, recommend.SolveOptions{
		IncludeVision:   body.IncludeVision,
		ModelsDir:       modelsDir,
		ExtraModelsDirs: extraModelsDirs,
	})

	findChosen := func(solveRes recommend.SolveResponse) *recommend.Recommendation {
		wantAllRounder := strings.EqualFold(strings.TrimSpace(body.Variant), recommend.VariantAllRounder)
		wantAlt := strings.EqualFold(strings.TrimSpace(body.Variant), recommend.VariantHighIntel32K)
		wantSubagent := strings.EqualFold(strings.TrimSpace(body.Variant), recommend.VariantSubagent32K)
		wantSharedPair := strings.EqualFold(strings.TrimSpace(body.Variant), recommend.VariantSharedPair)
		wantPair := strings.EqualFold(strings.TrimSpace(body.Variant), recommend.VariantPair)
		if wantAllRounder {
			for i := range solveRes.Recommendations {
				rec := &solveRes.Recommendations[i]
				if rec.Slot == recommend.SlotAllRounder && rec.ModelID == body.ModelID &&
					(body.QuantID == "" || strings.EqualFold(rec.Quant.ID, body.QuantID)) {
					return rec
				}
			}
			return nil
		}
		if wantSharedPair {
			for i := range solveRes.Recommendations {
				rec := &solveRes.Recommendations[i]
				if rec.Slot == recommend.SlotSharedPair && rec.ModelID == body.ModelID &&
					(body.QuantID == "" || strings.EqualFold(rec.Quant.ID, body.QuantID)) {
					return rec
				}
			}
			return nil
		}
		if wantPair {
			for i := range solveRes.Recommendations {
				rec := &solveRes.Recommendations[i]
				if rec.Slot == recommend.SlotPair && rec.ModelID == body.ModelID &&
					(body.QuantID == "" || strings.EqualFold(rec.Quant.ID, body.QuantID)) {
					return rec
				}
			}
			return nil
		}
		if wantSubagent {
			for i := range solveRes.Recommendations {
				rec := &solveRes.Recommendations[i]
				if rec.Slot == recommend.SlotSubagent && rec.ModelID == body.ModelID &&
					(body.QuantID == "" || strings.EqualFold(rec.Quant.ID, body.QuantID)) {
					return rec
				}
			}
			return nil
		}
		for i := range solveRes.Recommendations {
			rec := &solveRes.Recommendations[i]
			if rec.Slot == recommend.SlotAllRounder || rec.Slot == recommend.SlotSharedPair || rec.Slot == recommend.SlotPair {
				continue
			}
			if wantAlt && rec.ShortContextAlternate != nil && rec.ShortContextAlternate.ModelID == body.ModelID {
				if body.QuantID == "" || strings.EqualFold(rec.ShortContextAlternate.Quant.ID, body.QuantID) {
					return rec.ShortContextAlternate
				}
			}
			if rec.ModelID == body.ModelID && (body.QuantID == "" || strings.EqualFold(rec.Quant.ID, body.QuantID)) {
				if wantAlt && rec.ShortContextAlternate != nil {
					return rec.ShortContextAlternate
				}
				return rec
			}
			if rec.ShortContextAlternate != nil && rec.ShortContextAlternate.ModelID == body.ModelID &&
				(body.QuantID == "" || strings.EqualFold(rec.ShortContextAlternate.Quant.ID, body.QuantID)) {
				return rec.ShortContextAlternate
			}
		}
		return nil
	}

	chosen := findChosen(unifiedRes)
	if chosen == nil && strings.TrimSpace(body.Engine) != "" {
		engRes := recommend.Solve(cat, caps, recommend.SolveOptions{
			Engine:          strings.TrimSpace(body.Engine),
			IncludeVision:   body.IncludeVision,
			ModelsDir:       modelsDir,
			ExtraModelsDirs: extraModelsDirs,
		})
		chosen = findChosen(engRes)
	}
	if chosen == nil {
		writeError(w, http.StatusBadRequest, fmt.Sprintf("recommended model %q (quant %q) is not eligible for the selected hardware/engine", body.ModelID, body.QuantID))
		return
	}

	recCopy := *chosen
	if strings.TrimSpace(body.Name) != "" {
		recCopy.SuggestedConfigName = strings.TrimSpace(body.Name)
	}

	targetRuntimeDir := ""
	subagentRuntimeDir := ""
	if rm := s.runtimeMgr(); rm != nil {
		targetRuntimeDir = rm.PreferredRuntimeDir(recCopy.Engine)
		if recCopy.PairCompanion != nil {
			subagentRuntimeDir = rm.PreferredRuntimeDir(recCopy.PairCompanion.Engine)
		}
	}
	defHost, port, attachKey := s.newConfigNetworkDefaults(body.Port)
	if port <= 0 {
		if adapter, aerr := config.ResolveEngine(recCopy.Engine); aerr == nil && adapter.Info().Defaults.Port > 0 {
			port = adapter.Info().Defaults.Port
		} else {
			port = 8080
		}
	}

	var rawYAML string
	if recCopy.Slot == recommend.SlotAllRounder || recCopy.Slot == recommend.SlotSharedPair {
		rawYAML = recommend.RenderSharedPairYAML(recCopy, caps, targetRuntimeDir, port)
	} else if recCopy.PairCompanion != nil {
		rawYAML = recommend.RenderPairYAML(recCopy, *recCopy.PairCompanion, caps, targetRuntimeDir, subagentRuntimeDir, port)
	} else {
		rawYAML = recommend.RenderRecommendedYAML(recCopy, caps, targetRuntimeDir, port)
	}
	rawYAML = config.ApplyNetworkAndAuthDefaults(rawYAML, recCopy.Engine, defHost, port, attachKey)
	configsDir := s.currentConfigsDir()
	_ = os.MkdirAll(configsDir, 0o755)

	newID := strings.TrimSpace(body.ID)
	if newID == "" {
		newID = config.NextAvailableID(configsDir, recCopy.SuggestedConfigID)
	} else if err := config.ValidateID(newID); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	rc, err := config.SaveRunConfigYAML(configsDir, newID, rawYAML)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	var dlJob any
	var dlJobs []any
	var dlNotes []string
	queueDownload := func(target recommend.Recommendation, roleLabel string) {
		if !body.DownloadIfMissing || target.AlreadyDownloaded {
			return
		}
		if target.Engine == config.EngineStrata && target.Quant.StrataFamily != "" && target.Quant.StrataModel != "" {
			dlNotes = append(dlNotes, fmt.Sprintf("%s: Strata automatically downloads and verifies this native pack on first launch.", roleLabel))
			return
		}
		if mm := s.modelMgr(); mm != nil && target.Quant.Repo != "" && len(target.Quant.Files) > 0 {
			files := make([]string, 0, len(target.Quant.Files)+1)
			if target.LocalModelPath == "" {
				for _, f := range target.Quant.Files {
					files = append(files, f.Path)
				}
			}
			if target.IncludeVision && target.MMProj != nil && target.MMProj.Repo == target.Quant.Repo && target.MMProj.File != "" && target.LocalMMProjPath == "" {
				files = append(files, target.MMProj.File)
			}
			if len(files) == 0 {
				return
			}
			job, derr := mm.StartDownload(models.DownloadRequest{
				Repo:  target.Quant.Repo,
				Files: files,
			})
			if derr != nil {
				dlNotes = append(dlNotes, fmt.Sprintf("%s download did not start: %v", roleLabel, derr))
			} else {
				if dlJob == nil {
					dlJob = job
				}
				dlJobs = append(dlJobs, job)
			}
		}
	}

	if recCopy.PairCompanion != nil {
		// Re-check planner's individual AlreadyDownloaded flag because pair.AlreadyDownloaded is the AND of both.
		plannerOnly := recCopy
		plannerOnly.AlreadyDownloaded = recCopy.LocalModelPath != ""
		queueDownload(plannerOnly, "Planner")
		queueDownload(*recCopy.PairCompanion, "Subagent")
	} else {
		queueDownload(recCopy, "Model")
	}
	dlNote := strings.Join(dlNotes, " ")

	view := s.buildConfigView(appCfg, rc)
	writeJSON(w, http.StatusCreated, map[string]any{
		"config":         view.Config,
		"preview":        view.Preview,
		"recommendation": recCopy,
		"download_job":   dlJob,
		"download_jobs":  dlJobs,
		"download_note":  dlNote,
	})
}

func isBetterConfigPerf(cand, cur ConfigPerfSummary) bool {
	if cand.IsFullSuite != cur.IsFullSuite {
		return cand.IsFullSuite
	}
	if cand.ValueScore != cur.ValueScore {
		return cand.ValueScore > cur.ValueScore
	}
	if cand.Intelligence != cur.Intelligence {
		return cand.Intelligence > cur.Intelligence
	}
	return cand.AvgGenTPS > cur.AvgGenTPS
}

func updateMaxTime(dst map[string]time.Time, configID string, ts time.Time) {
	if configID == "" || ts.IsZero() {
		return
	}
	utc := ts.UTC()
	if prev, ok := dst[configID]; !ok || utc.After(prev) {
		dst[configID] = utc
	}
}

func (s *Server) configActivitySnapshot() (map[string]time.Time, map[string]ConfigPerfSummary) {
	lastRun := make(map[string]time.Time)
	bestPerf := make(map[string]ConfigPerfSummary)

	if stStore := s.appStateStore(); stStore != nil {
		st := stStore.Load()
		for id, ts := range st.LastRunAt {
			updateMaxTime(lastRun, id, ts)
		}
		if st.LastRunningConfigID != "" && !st.UpdatedAt.IsZero() {
			if _, ok := lastRun[st.LastRunningConfigID]; !ok {
				updateMaxTime(lastRun, st.LastRunningConfigID, st.UpdatedAt)
			}
		}
	}

	if s.manager != nil {
		st := s.manager.GetStatus()
		if st.ActiveConfigID != "" && !st.StartedAt.IsZero() {
			updateMaxTime(lastRun, st.ActiveConfigID, st.StartedAt)
		}
	}

	if s.bench != nil {
		_, history := s.bench.GetState()
		for _, r := range history {
			if r.ConfigID == "" {
				continue
			}
			ts := r.CompletedAt
			if ts.IsZero() {
				ts = r.StartedAt
			}
			updateMaxTime(lastRun, r.ConfigID, ts)
			if r.Status != "completed" {
				continue
			}
			stTier := bench.NormalizeSpeedTier(r.Summary.SpeedTier, r.Summary.AvgGenTPS)
			cand := ConfigPerfSummary{
				ValueScore:      r.Summary.ValueScore,
				Intelligence:    r.Summary.Intelligence,
				MaxIntelligence: r.Summary.MaxIntelligence,
				SpeedScore:      r.Summary.SpeedScore,
				AvgTTFTMs:       r.Summary.AvgTTFTMs,
				AvgGenTPS:       r.Summary.AvgGenTPS,
				SpeedTier:       stTier,
				SuiteID:         r.SuiteID,
				SuiteName:       r.SuiteName,
				IsFullSuite:     r.SuiteID == "all" || r.SuiteID == "practical-rigor" || r.SuiteID == "frontier-hard" || r.SuiteID == "deep-context" || r.SuiteCategory == "rigor" || r.SuiteCategory == "frontier" || r.SuiteCategory == "stress",
			}
			if cur, exists := bestPerf[r.ConfigID]; !exists || isBetterConfigPerf(cand, cur) {
				bestPerf[r.ConfigID] = cand
			}
		}
	}

	return lastRun, bestPerf
}

func (s *Server) buildConfigView(appCfg config.AppConfig, rc config.RunConfig) ConfigView {
	lastRun, bestPerf := s.configActivitySnapshot()
	return s.buildConfigViewWithMeta(appCfg, rc, lastRun, bestPerf)
}

func (s *Server) buildConfigViewWithMeta(appCfg config.AppConfig, rc config.RunConfig, lastRun map[string]time.Time, bestPerf map[string]ConfigPerfSummary) ConfigView {
	preview := config.BuildCommand(appCfg, rc)
	st := s.manager.GetStatus()
	sameActive := s.manager.IsRunning() && st.ActiveConfigID == rc.ID && st.Port == rc.Port
	if !sameActive && config.CheckPortInUse(rc.Host, rc.Port) {
		preview.Warnings = append(preview.Warnings, fmt.Sprintf("Port %d is already in use by another process", rc.Port))
	}
	if schema := config.LoadRuntimeSchemaForExecutableWithEngine(preview.Engine, preview.ExePath); schema != nil && schema.Available {
		preview.Warnings = append(preview.Warnings, config.ValidateArgsForEngine(rc, schema)...)
	}
	if adapter, err := config.ResolveEngine(preview.Engine); err == nil {
		preview.Warnings = append(preview.Warnings, adapter.PreflightWarnings(rc, s.gpuNames())...)
	}
	preview.Warnings = append(preview.Warnings, secrets.DetectInlineCredentialWarnings(rc)...)
	view := ConfigView{
		Config:  rc,
		Preview: preview,
	}
	if ts, ok := lastRun[rc.ID]; ok && !ts.IsZero() {
		tCopy := ts
		view.LastRunAt = &tCopy
	}
	if perf, ok := bestPerf[rc.ID]; ok {
		pCopy := perf
		view.BestPerf = &pCopy
	}
	return view
}

func (s *Server) handleListEngines(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"engines":        config.ListEngines(),
		"default_engine": config.EngineDefault,
	})
}

func (s *Server) handleRuntimeSchema(w http.ResponseWriter, r *http.Request) {
	rawEngine := strings.TrimSpace(r.URL.Query().Get("engine"))
	eng := config.NormalizeEngine(rawEngine)
	if rawEngine != "" {
		if _, err := config.ResolveEngine(eng); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
	}
	if exe := strings.TrimSpace(r.URL.Query().Get("exe")); exe != "" {
		writeJSON(w, http.StatusOK, config.LoadRuntimeSchemaForExecutableWithEngine(eng, exe))
		return
	}
	appCfg := s.currentAppCfg()
	dir := strings.TrimSpace(r.URL.Query().Get("dir"))
	bin := strings.TrimSpace(r.URL.Query().Get("binary"))
	if adapter, err := config.ResolveEngine(eng); err == nil {
		dir = adapter.ResolveRuntimeDir(appCfg, config.RunConfig{Engine: eng, RuntimeDir: dir})
		if bin == "" {
			if eng == config.EngineLlamaCpp && strings.TrimSpace(appCfg.Defaults.Binary) != "" {
				bin = appCfg.Defaults.Binary
			} else {
				bin = adapter.DefaultBinary()
			}
		}
	} else {
		if dir == "" {
			dir = appCfg.Defaults.RuntimeDir
		}
		if bin == "" {
			bin = appCfg.Defaults.Binary
		}
	}
	writeJSON(w, http.StatusOK, config.LoadRuntimeSchemaForEngine(eng, dir, bin))
}

func (s *Server) handleAppConfig(w http.ResponseWriter, _ *http.Request) {
	configsDir := s.currentConfigsDir()
	appCfg, err := config.LoadAppConfig(configsDir)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	appCfg = s.effectiveAppCfg(appCfg)
	s.mu.Lock()
	s.appCfg = appCfg
	s.mu.Unlock()
	s.manager.UpdateAppConfig(appCfg)
	writeJSON(w, http.StatusOK, map[string]any{
		"configs_dir": configsDir,
		"app_config":  appCfg,
	})
}

func (s *Server) handleListConfigs(w http.ResponseWriter, r *http.Request) {
	configsDir := s.currentConfigsDir()
	appCfg, err := config.LoadAppConfig(configsDir)
	if err == nil {
		appCfg = s.effectiveAppCfg(appCfg)
		s.mu.Lock()
		s.appCfg = appCfg
		s.mu.Unlock()
		s.manager.UpdateAppConfig(appCfg)
	} else {
		appCfg = s.currentAppCfg()
	}

	configs, err := s.loadAllRunConfigs()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}

	isAdmin := callerPrincipal(r).Role == auth.RoleAdmin
	lastRun, bestPerf := s.configActivitySnapshot()
	views := make([]ConfigView, 0, len(configs))
	for _, rc := range configs {
		view := s.buildConfigViewWithMeta(appCfg, rc, lastRun, bestPerf)
		if !isAdmin {
			view = redactConfigView(view)
		}
		views = append(views, view)
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"configs_dir": configsDir,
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
	writeJSON(w, http.StatusOK, s.buildConfigView(s.currentAppCfg(), rc))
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
	configsDir := s.dirForConfigID(id)
	rc, err := config.SaveRunConfigYAML(configsDir, id, body.RawYAML)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, s.buildConfigView(s.currentAppCfg(), rc))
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
	configsDir := s.currentConfigsDir()
	targetPath := filepath.Join(configsDir, newID+".yaml")
	if _, err := os.Stat(targetPath); err == nil {
		writeError(w, http.StatusConflict, fmt.Sprintf("config %q already exists", newID))
		return
	}
	rc, err := config.SaveRunConfigYAML(configsDir, newID, srcCfg.RawYAML)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, s.buildConfigView(s.currentAppCfg(), rc))
}

func (s *Server) handleListTemplates(w http.ResponseWriter, r *http.Request) {
	rawEng := strings.TrimSpace(r.URL.Query().Get("engine"))
	if rawEng == "all" || rawEng == "*" {
		writeJSON(w, http.StatusOK, map[string]any{
			"engine":    "all",
			"templates": config.ListTemplatesForEngine("all"),
		})
		return
	}
	eng := config.NormalizeEngine(rawEng)
	if rawEng != "" {
		if _, err := config.ResolveEngine(eng); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"engine":    eng,
		"templates": config.ListTemplatesForEngine(eng),
	})
}

func (s *Server) handleCreateConfig(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Engine     string `json:"engine"`
		TemplateID string `json:"template_id"`
		ID         string `json:"id"`
		Name       string `json:"name"`
		RuntimeDir string `json:"runtime_dir"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body")
		return
	}
	rawEng := strings.TrimSpace(body.Engine)
	eng := ""
	if rawEng != "" {
		eng = config.NormalizeEngine(rawEng)
		if _, err := config.ResolveEngine(eng); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
	}

	tplID := strings.TrimSpace(body.TemplateID)
	tpl, adapter, ok := config.FindTemplateForEngine(eng, tplID)
	if !ok {
		writeError(w, http.StatusBadRequest, fmt.Sprintf("unknown template %q", tplID))
		return
	}
	if eng == "" {
		eng = adapter.Info().ID
	}

	configsDir := s.currentConfigsDir()
	if err := os.MkdirAll(configsDir, 0o755); err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}

	newID := strings.TrimSpace(body.ID)
	if newID == "" {
		base := tpl.SuggestedID
		if strings.TrimSpace(body.Name) != "" {
			base = body.Name
		}
		newID = config.NextAvailableID(configsDir, base)
	} else {
		if err := config.ValidateID(newID); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		for _, ext := range []string{".yaml", ".yml"} {
			if _, err := os.Stat(filepath.Join(configsDir, newID+ext)); err == nil {
				writeError(w, http.StatusConflict, fmt.Sprintf("config %q already exists", newID))
				return
			}
		}
	}

	var modelsDir string
	if s.settingsStore != nil {
		modelsDir = s.settingsStore.Load().ModelsDir
	}
	displayName := strings.TrimSpace(body.Name)
	if displayName == "" {
		displayName = tpl.DefaultName
	}
	rawYAML, err := config.RenderTemplateYAMLForEngine(eng, tpl.ID, displayName, modelsDir)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	targetRuntimeDir := strings.TrimSpace(body.RuntimeDir)
	hasGPU := len(s.gpuNames()) > 0
	if rm := s.runtimeMgr(); rm != nil {
		if targetRuntimeDir == "" {
			targetRuntimeDir = rm.PreferredRuntimeDir(eng)
		}
		if !hasGPU {
			hw := rm.Hardware(r.Context(), false)
			hasGPU = hw.PrimaryVendor != "" && hw.PrimaryVendor != "cpu"
		}
	}
	rawYAML = config.ApplyTemplateDefaults(rawYAML, targetRuntimeDir, hasGPU)
	defHost, defPort, attachKey := s.newConfigNetworkDefaults(0)
	rawYAML = config.ApplyNetworkAndAuthDefaults(rawYAML, eng, defHost, defPort, attachKey)
	rc, err := config.SaveRunConfigYAML(configsDir, newID, rawYAML)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, s.buildConfigView(s.currentAppCfg(), rc))
}

func (s *Server) handleImportConfig(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Command string `json:"command"`
		Engine  string `json:"engine"`
		Save    bool   `json:"save"`
		ID      string `json:"id"`
		Name    string `json:"name"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body")
		return
	}

	appCfg := s.currentAppCfg()
	res, err := config.ImportCommandWithEngine(body.Command, body.Engine, appCfg.Defaults)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	configsDir := s.currentConfigsDir()
	targetID := strings.TrimSpace(body.ID)
	if targetID == "" {
		base := res.SuggestedID
		if strings.TrimSpace(body.Name) != "" {
			base = body.Name
		}
		targetID = config.NextAvailableID(configsDir, base)
	} else if err := config.ValidateID(targetID); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	rawYAML := res.RawYAML
	if customName := strings.TrimSpace(body.Name); customName != "" {
		rawYAML = strings.Replace(rawYAML, "name: "+res.Config.Name, "name: "+customName, 1)
	}

	rc, err := config.ParseRunConfigYAML(rawYAML, targetID)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	if !body.Save {
		view := s.buildConfigView(appCfg, rc)
		writeJSON(w, http.StatusOK, map[string]any{
			"config":       view.Config,
			"preview":      view.Preview,
			"raw_yaml":     rawYAML,
			"suggested_id": targetID,
			"warnings":     res.Warnings,
		})
		return
	}

	if err := os.MkdirAll(configsDir, 0o755); err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	for _, ext := range []string{".yaml", ".yml"} {
		if _, statErr := os.Stat(filepath.Join(configsDir, targetID+ext)); statErr == nil {
			writeError(w, http.StatusConflict, fmt.Sprintf("config %q already exists", targetID))
			return
		}
	}

	saved, err := config.SaveRunConfigYAML(configsDir, targetID, rawYAML)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	view := s.buildConfigView(appCfg, saved)
	writeJSON(w, http.StatusCreated, map[string]any{
		"config":       view.Config,
		"preview":      view.Preview,
		"suggested_id": targetID,
		"warnings":     res.Warnings,
	})
}

func (s *Server) handleRenameConfig(w http.ResponseWriter, r *http.Request) {
	oldID := r.PathValue("id")
	var body struct {
		NewID string `json:"new_id"`
		Name  string `json:"name"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body")
		return
	}

	st := s.manager.GetStatus()
	if st.ActiveConfigID == oldID && s.manager.IsRunning() {
		writeError(w, http.StatusConflict, "stop the running server before renaming its config")
		return
	}

	newID := strings.TrimSpace(body.NewID)
	if newID == "" && strings.TrimSpace(body.Name) != "" {
		newID = config.SlugifyID(body.Name)
	}
	if newID == "" {
		newID = oldID
	}

	renamed, err := config.RenameRunConfig(s.dirForConfigID(oldID), oldID, newID, body.Name)
	if err != nil {
		switch {
		case errors.Is(err, os.ErrNotExist):
			writeError(w, http.StatusNotFound, err.Error())
		case config.IsExistsErr(err):
			writeError(w, http.StatusConflict, err.Error())
		default:
			writeError(w, http.StatusBadRequest, err.Error())
		}
		return
	}

	if s.settingsStore != nil && newID != oldID && s.settingsStore.Load().DefaultConfigID == oldID {
		_, _ = s.settingsStore.Update(func(st *settings.Settings) {
			if st.DefaultConfigID == oldID {
				st.DefaultConfigID = newID
			}
		})
		s.notifySettingsChanged()
	}
	writeJSON(w, http.StatusOK, s.buildConfigView(s.currentAppCfg(), renamed))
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
	if s.settingsStore != nil && s.settingsStore.Load().DefaultConfigID == id {
		_, _ = s.settingsStore.Update(func(st *settings.Settings) {
			if st.DefaultConfigID == id {
				st.DefaultConfigID = ""
			}
		})
		s.notifySettingsChanged()
	}
	writeJSON(w, http.StatusOK, map[string]string{"deleted": id})
}

func (s *Server) handleAgentContext(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	rc, err := s.findConfig(id)
	if err != nil {
		writeError(w, http.StatusNotFound, err.Error())
		return
	}
	appCfg := s.currentAppCfg()
	view := s.buildConfigView(appCfg, rc)
	schema := config.LoadRuntimeSchemaForExecutableWithEngine(view.Preview.Engine, view.Preview.ExePath)
	sysSnap := sysinfo.Query()
	gpuSnap := gpu.Query(r.Context())
	caps := s.detectCapabilities(r.Context())

	var b strings.Builder
	b.WriteString("# LlamaWatcher AI Config Optimization Context\n\n")
	fmt.Fprintf(&b, "- **Config ID**: `%s` (`%s`)\n", rc.ID, rc.Name)
	fmt.Fprintf(&b, "- **Engine**: `%s`\n", view.Preview.Engine)
	if schema != nil && schema.Version != "" {
		fmt.Fprintf(&b, "- **Runtime Version**: `%s`\n", schema.Version)
	}
	fmt.Fprintf(&b, "- **Host CPU/RAM**: %d physical / %d logical CPUs (recommended `threads: %d`, %.1f%% load) · %.1f / %.1f GiB RAM (%s band)\n",
		caps.CPUPhysical, sysSnap.CPUCount, caps.RecommendedThreads, sysSnap.CPUPercent,
		float64(sysSnap.MemUsedMiB)/1024.0, float64(sysSnap.MemTotalMiB)/1024.0, caps.RAMBand)
	if gpuSnap.Available && len(gpuSnap.GPUs) > 0 {
		for _, g := range gpuSnap.GPUs {
			fmt.Fprintf(&b, "- **GPU %d**: %s (%d / %d MiB VRAM, %d%% util, %d°C)\n",
				g.Index, g.Name, g.MemoryUsedMiB, g.MemoryTotalMiB, g.UtilPercent, g.TempC)
		}
	} else if names := s.gpuNames(); len(names) > 0 {
		fmt.Fprintf(&b, "- **GPUs**: %s\n", strings.Join(names, ", "))
	}

	b.WriteString("\n## Detected Hardware Tier & Default Sizing Constraints\n")
	if caps.TargetGPU != nil {
		multiNote := ""
		if caps.MultiGPUDetected {
			multiNote = " (single largest GPU targeted by default; secondary GPU left untouched for desktop)"
		}
		fmt.Fprintf(&b, "- **Target GPU**: `%s` (GPU %d, %.1f GiB total VRAM)%s\n",
			caps.TargetGPU.Name, caps.TargetGPU.Index, float64(caps.TargetGPU.TotalVRAMMiB)/1024.0, multiNote)
	}
	fmt.Fprintf(&b, "- **Sizing Tier**: `%s` (`%s`)\n", caps.VRAMTier, caps.VRAMTierLabel)
	fmt.Fprintf(&b, "- **Headroom Reserve (`%s`)**: Reserves %.1f GiB VRAM + %.1f GiB RAM for OS/desktop/browser -> **%.1f GiB usable VRAM** & **%.1f GiB usable RAM** (relaxable on headless Linux or a dedicated GPU).\n",
		caps.Headroom.OSProfile,
		float64(caps.Headroom.VRAMReserveMiB)/1024.0,
		float64(caps.Headroom.RAMReserveMiB)/1024.0,
		float64(caps.Headroom.UsableVRAMMiB)/1024.0,
		float64(caps.Headroom.UsableRAMMiB)/1024.0)
	fmt.Fprintf(&b, "- **Recommended Engine**: `%s` — %s\n", caps.RecommendedEngine, caps.RecommendedEngineReason)
	b.WriteString("- **Baseline Policy**: `parallel: 1` / `max-running: 1`, 64K agentic context baseline (32K floor on 8 GB or explicit 32K high-intelligence alternate), Q4-class sweet-spot quants.\n")

	b.WriteString("\n## Current YAML Config\n```yaml\n")
	b.WriteString(strings.TrimRight(secrets.RedactYAML(rc.RawYAML), "\n"))
	b.WriteString("\n```\n")

	fmt.Fprintf(&b, "\n## Resolved CLI Command\n```\n%s\n```\n", secrets.RedactCommandLine(view.Preview.CommandLine))
	if len(view.Preview.Warnings) > 0 {
		b.WriteString("\n## Preflight / Schema Warnings\n")
		for _, wmsg := range view.Preview.Warnings {
			fmt.Fprintf(&b, "- %s\n", wmsg)
		}
	}
	if len(view.Preview.LaunchErrors) > 0 {
		b.WriteString("\n## Launch Errors\n")
		for _, emsg := range view.Preview.LaunchErrors {
			fmt.Fprintf(&b, "- %s\n", emsg)
		}
	}

	if s.bench != nil {
		_, history := s.bench.GetState()
		var matching []bench.RunRecord
		for _, rec := range history {
			if rec.ConfigID == id {
				matching = append(matching, rec)
				if len(matching) >= 3 {
					break
				}
			}
		}
		if len(matching) > 0 {
			b.WriteString("\n## Recent Benchmarks for This Config\n")
			for _, rec := range matching {
				tierLabel := ""
				st := bench.NormalizeSpeedTier(rec.Summary.SpeedTier, rec.Summary.AvgGenTPS)
				if st != nil {
					tierLabel = fmt.Sprintf(", SpeedTier=`%s` (%s)", st.Label, st.Range)
				}
				vramNote := ""
				if len(rec.GPUSnapshot) > 0 {
					bestGPU := rec.GPUSnapshot[0]
					for _, g := range rec.GPUSnapshot[1:] {
						if g.MemoryTotalMiB > bestGPU.MemoryTotalMiB {
							bestGPU = g
						}
					}
					if bestGPU.MemoryTotalMiB > 0 {
						freeMiB := bestGPU.MemoryTotalMiB - bestGPU.MemoryUsedMiB
						vramNote = fmt.Sprintf(", ObservedVRAM=%d/%d MiB (%.1f GiB free headroom)",
							bestGPU.MemoryUsedMiB, bestGPU.MemoryTotalMiB, float64(freeMiB)/1024.0)
					}
				}
				fmt.Fprintf(&b, "- `%s` (%s): Intelligence=%.1f, Speed=%.1f, Value=%.1f, AvgTTFT=%dms, Gen=%.1f tok/s%s%s, Flags=%v\n",
					rec.SuiteName, rec.Status, rec.Summary.Intelligence, rec.Summary.SpeedScore,
					rec.Summary.ValueScore, rec.Summary.AvgTTFTMs, rec.Summary.AvgGenTPS, tierLabel, vramNote, rec.Summary.Flags)
			}
		}
	}

	if cat, cerr := s.loadRecommendationCatalog(); cerr == nil {
		modelsDir := strings.TrimSpace(appCfg.Defaults.ModelsDir)
		if s.settingsStore != nil {
			if md := strings.TrimSpace(s.settingsStore.Load().ModelsDir); md != "" {
				modelsDir = md
			}
		}
		enginesToList := []string{view.Preview.Engine}
		if caps.RecommendedEngine != "" && caps.RecommendedEngine != view.Preview.Engine {
			enginesToList = append(enginesToList, caps.RecommendedEngine)
		}
		b.WriteString("\n## Catalog Sibling Options for This Hardware\n")
		for _, eng := range enginesToList {
			solved := recommend.Solve(cat, caps, recommend.SolveOptions{Engine: eng, ModelsDir: modelsDir})
			if len(solved.Recommendations) == 0 {
				continue
			}
			fmt.Fprintf(&b, "### Engine: `%s`\n", eng)
			for _, rec := range solved.Recommendations {
				vbNote := ""
				if rec.VerifiedBenchmark != nil && rec.VerifiedBenchmark.AvgGenTPS > 0 {
					stTag := ""
					if rec.VerifiedBenchmark.SpeedTier != nil {
						stTag = fmt.Sprintf(" [%s]", rec.VerifiedBenchmark.SpeedTier.Label)
					}
					vbNote = fmt.Sprintf(" · Calibrated: IQ=%.1f, Val=%.1f, %.1f t/s%s, Peak=%.1f GiB",
						rec.VerifiedBenchmark.Intelligence, rec.VerifiedBenchmark.ValueScore,
						rec.VerifiedBenchmark.AvgGenTPS, stTag, float64(rec.VerifiedBenchmark.PeakVRAMMiB)/1024.0)
				}
				fmt.Fprintf(&b, "- **[%s]** %s (`%s`, %dK ctx, `kv:%s`, `parallel:%d`) — %s%s\n",
					rec.Slot, rec.ModelName, rec.Quant.ID, rec.ContextSize/1024, rec.KVDtype, rec.Parallel, rec.Memory.Summary, vbNote)
				if alt := rec.ShortContextAlternate; alt != nil {
					fmt.Fprintf(&b, "  - *32K Higher-Intelligence Alternate*: %s (`%s`, %dK ctx, `kv:%s`) — %s\n",
						alt.ModelName, alt.Quant.ID, alt.ContextSize/1024, alt.KVDtype, alt.Memory.Summary)
				}
			}
		}
	}

	logs := s.manager.GetLogs()
	if len(logs) > 40 {
		logs = logs[len(logs)-40:]
	}
	if len(logs) > 0 {
		b.WriteString("\n## Recent Server Logs\n```\n")
		for _, l := range logs {
			fmt.Fprintf(&b, "[%s] %s\n", l.Stream, l.Message)
		}
		b.WriteString("```\n")
	}

	b.WriteString("\n## Request\nPlease tune this YAML config for higher throughput/context efficiency, better real-world time-to-task-completion, and fewer reasoning loops or warnings while respecting (or explicitly relaxing with justification) the hardware constraints above. Return a single updated ```yaml block ready to paste into LlamaWatcher.\n")

	writeJSON(w, http.StatusOK, map[string]any{
		"config_id": id,
		"engine":    view.Preview.Engine,
		"prompt":    b.String(),
	})
}

func extractYAMLFromAgentPaste(raw string) string {
	trimmed := strings.TrimSpace(strings.ReplaceAll(raw, "\r\n", "\n"))
	if !strings.HasPrefix(trimmed, "```") {
		return trimmed
	}
	lines := strings.Split(trimmed, "\n")
	if len(lines) < 2 {
		return trimmed
	}
	start := 1
	end := len(lines)
	for i := len(lines) - 1; i >= start; i-- {
		if strings.TrimSpace(lines[i]) == "```" {
			end = i
			break
		}
	}
	if end <= start {
		return trimmed
	}
	return strings.TrimSpace(strings.Join(lines[start:end], "\n"))
}

func (s *Server) handleApplyAndTest(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	var body struct {
		RawYAML string `json:"raw_yaml"`
		Restart bool   `json:"restart"`
		SuiteID string `json:"suite_id"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body")
		return
	}
	cleanedYAML := extractYAMLFromAgentPaste(body.RawYAML)
	rc, err := config.SaveRunConfigYAML(s.dirForConfigID(id), id, cleanedYAML)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	appCfg := s.currentAppCfg()
	view := s.buildConfigView(appCfg, rc)

	if body.Restart {
		if err := s.manager.Start(rc); err != nil {
			writeError(w, http.StatusBadRequest, "config saved, but restart failed: "+err.Error())
			return
		}
	}

	suiteID := strings.TrimSpace(body.SuiteID)
	if suiteID != "" && s.bench != nil {
		st := s.manager.GetStatus()
		if st.State == runner.StateHealthy && st.ActiveConfigID == id {
			_, _ = s.bench.Start(suiteID, st, rc, appCfg)
		} else {
			go func(targetID, sid string, cfg config.RunConfig, app config.AppConfig) {
				deadline := time.Now().Add(180 * time.Second)
				ticker := time.NewTicker(500 * time.Millisecond)
				defer ticker.Stop()
				for time.Now().Before(deadline) {
					cur := s.manager.GetStatus()
					if cur.ActiveConfigID != targetID {
						return
					}
					if cur.State == runner.StateStopped || cur.State == runner.StateCrashed {
						return
					}
					if cur.State == runner.StateHealthy {
						_, _ = s.bench.Start(sid, cur, cfg, app)
						return
					}
					<-ticker.C
				}
			}(id, suiteID, rc, appCfg)
		}
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"config":           view.Config,
		"preview":          view.Preview,
		"status":           s.manager.GetStatus(),
		"pending_suite_id": suiteID,
	})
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
	p := callerPrincipal(r)
	if p.Role == auth.RoleRunner {
		if !rc.AllowRemoteRun {
			writeCodedError(w, http.StatusForbidden,
				fmt.Sprintf("config %q is not approved for remote run", rc.ID),
				"approval_required", rc.ID)
			return
		}
		cur := s.manager.GetStatus()
		if cur.ActiveConfigID != "" && cur.ActiveConfigID != rc.ID && cur.State != runner.StateStopped && cur.State != runner.StateCrashed {
			activeRC, aerr := s.findConfig(cur.ActiveConfigID)
			if aerr != nil || !activeRC.AllowRemoteRun {
				writeCodedError(w, http.StatusConflict,
					fmt.Sprintf("cannot preempt active config %q which is not approved for remote run", cur.ActiveConfigID),
					"active_config_protected", cur.ActiveConfigID)
				return
			}
		}
	}
	if err := s.manager.Start(rc); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if isTruthyQuery(r, "wait", "healthy") {
		timeoutSec := parseWaitTimeoutSec(r, 180, 300)
		st, ok := s.waitForHealthyOrExit(r, rc.ID, time.Duration(timeoutSec)*time.Second)
		if !ok {
			resp := map[string]any{
				"error":  fmt.Sprintf("config %q failed to reach healthy state (%s)", rc.ID, st.State),
				"status": st,
			}
			for k, v := range s.recentFailureDetails() {
				resp[k] = v
			}
			writeJSON(w, http.StatusBadGateway, resp)
			return
		}
		writeJSON(w, http.StatusOK, st)
		return
	}
	writeJSON(w, http.StatusOK, s.manager.GetStatus())
}

func (s *Server) handleStop(w http.ResponseWriter, r *http.Request) {
	if callerPrincipal(r).Role == auth.RoleRunner {
		cur := s.manager.GetStatus()
		if cur.ActiveConfigID != "" && cur.State != runner.StateStopped && cur.State != runner.StateCrashed {
			activeRC, err := s.findConfig(cur.ActiveConfigID)
			if err != nil || !activeRC.AllowRemoteRun {
				writeCodedError(w, http.StatusForbidden,
					fmt.Sprintf("active config %q is not approved for remote stop", cur.ActiveConfigID),
					"approval_required", cur.ActiveConfigID)
				return
			}
		}
	}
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
	if callerPrincipal(r).Role == auth.RoleRunner {
		if !rc.AllowRemoteRun {
			writeCodedError(w, http.StatusForbidden,
				fmt.Sprintf("config %q is not approved for remote run", rc.ID),
				"approval_required", rc.ID)
			return
		}
		cur := s.manager.GetStatus()
		if cur.ActiveConfigID != "" && cur.ActiveConfigID != rc.ID && cur.State != runner.StateStopped && cur.State != runner.StateCrashed {
			activeRC, aerr := s.findConfig(cur.ActiveConfigID)
			if aerr != nil || !activeRC.AllowRemoteRun {
				writeCodedError(w, http.StatusConflict,
					fmt.Sprintf("cannot preempt active config %q which is not approved for remote run", cur.ActiveConfigID),
					"active_config_protected", cur.ActiveConfigID)
				return
			}
		}
	}
	if err := s.manager.Start(rc); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if isTruthyQuery(r, "wait", "healthy") {
		timeoutSec := parseWaitTimeoutSec(r, 180, 300)
		st, ok := s.waitForHealthyOrExit(r, rc.ID, time.Duration(timeoutSec)*time.Second)
		if !ok {
			resp := map[string]any{
				"error":  fmt.Sprintf("config %q failed to reach healthy state (%s)", rc.ID, st.State),
				"status": st,
			}
			for k, v := range s.recentFailureDetails() {
				resp[k] = v
			}
			writeJSON(w, http.StatusBadGateway, resp)
			return
		}
		writeJSON(w, http.StatusOK, st)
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
	configs, err := s.loadAllRunConfigs()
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

func (s *Server) handleGetSettings(w http.ResponseWriter, _ *http.Request) {
	exePath, _ := os.Executable()
	if s.settingsStore == nil {
		baseDir := settings.AppBaseDir()
		writeJSON(w, http.StatusOK, map[string]any{
			"settings":       settings.Settings{ConfigsDir: s.currentConfigsDir()},
			"defaults":       settings.DefaultSettings(baseDir),
			"base_dir":       baseDir,
			"local_data_dir": settings.LocalDataDir(baseDir),
			"data_dir":       filepath.Join(baseDir, "data"),
			"exe_path":       exePath,
		})
		return
	}
	baseDir := s.settingsStore.BaseDir()
	st := s.settingsStore.Load()
	st.ConfigsDir = s.currentConfigsDir()
	writeJSON(w, http.StatusOK, map[string]any{
		"settings":       st,
		"defaults":       settings.DefaultSettings(baseDir),
		"settings_path":  s.settingsStore.Path(),
		"base_dir":       baseDir,
		"local_data_dir": settings.LocalDataDir(baseDir),
		"data_dir":       filepath.Join(baseDir, "data"),
		"exe_path":       exePath,
	})
}

func (s *Server) handleUpdateSettings(w http.ResponseWriter, r *http.Request) {
	if s.settingsStore == nil {
		writeError(w, http.StatusServiceUnavailable, "settings store not initialized")
		return
	}
	var body struct {
		ResetPaths             bool              `json:"reset_paths"`
		ConfigsDir             *string           `json:"configs_dir"`
		ExtraConfigsDirs       *[]string         `json:"extra_configs_dirs"`
		RuntimesDir            *string           `json:"runtimes_dir"`
		ExtraRuntimesDirs      *[]string         `json:"extra_runtimes_dirs"`
		EngineRuntimeDirs      map[string]string `json:"engine_runtime_dirs"`
		ModelsDir              *string           `json:"models_dir"`
		ExtraModelsDirs        *[]string         `json:"extra_models_dirs"`
		SuitesDir              *string           `json:"suites_dir"`
		ExtraSuitesDirs        *[]string         `json:"extra_suites_dirs"`
		DefaultConfigID        *string           `json:"default_config_id"`
		AutoStartDefault       *bool             `json:"auto_start_default"`
		DefaultEngineHost      *string           `json:"default_engine_host"`
		DefaultEnginePort      *int              `json:"default_engine_port"`
		AutoAttachEngineAPIKey *bool             `json:"auto_attach_engine_api_key"`
		WebhookURL             *string           `json:"webhook_url"`
		CrashToastEnabled      *bool             `json:"crash_toast_enabled"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid settings payload")
		return
	}

	var updated settings.Settings
	var err error
	if body.ResetPaths {
		updated, err = s.settingsStore.ResetDefaults()
	} else {
		updated, err = s.settingsStore.Update(func(st *settings.Settings) {
			if body.ConfigsDir != nil && strings.TrimSpace(*body.ConfigsDir) != "" {
				if abs, absErr := filepath.Abs(strings.TrimSpace(*body.ConfigsDir)); absErr == nil {
					st.ConfigsDir = abs
				} else {
					st.ConfigsDir = strings.TrimSpace(*body.ConfigsDir)
				}
			}
			if body.ExtraConfigsDirs != nil {
				st.ExtraConfigsDirs = settings.NormalizeExtraConfigsDirs(st.ConfigsDir, *body.ExtraConfigsDirs)
			}
			if body.RuntimesDir != nil && strings.TrimSpace(*body.RuntimesDir) != "" {
				st.RuntimesDir = strings.TrimSpace(*body.RuntimesDir)
			}
			if body.ExtraRuntimesDirs != nil {
				st.ExtraRuntimesDirs = settings.NormalizeExtraRuntimesDirs(st.RuntimesDir, *body.ExtraRuntimesDirs)
			}
			if len(body.EngineRuntimeDirs) > 0 {
				if st.EngineRuntimeDirs == nil {
					st.EngineRuntimeDirs = map[string]string{}
				}
				for k, v := range body.EngineRuntimeDirs {
					engKey := config.NormalizeEngine(k)
					if engKey == "" || engKey == config.EngineLlamaCpp {
						continue
					}
					st.EngineRuntimeDirs[engKey] = strings.TrimSpace(v)
				}
			}
			if body.ModelsDir != nil && strings.TrimSpace(*body.ModelsDir) != "" {
				st.ModelsDir = strings.TrimSpace(*body.ModelsDir)
			}
			if body.ExtraModelsDirs != nil {
				st.ExtraModelsDirs = settings.NormalizeExtraModelsDirs(st.ModelsDir, *body.ExtraModelsDirs)
			}
			if body.SuitesDir != nil && strings.TrimSpace(*body.SuitesDir) != "" {
				st.SuitesDir = strings.TrimSpace(*body.SuitesDir)
			}
			if body.ExtraSuitesDirs != nil {
				st.ExtraSuitesDirs = settings.NormalizeExtraSuitesDirs(st.SuitesDir, *body.ExtraSuitesDirs)
			}
			if body.DefaultConfigID != nil {
				st.DefaultConfigID = strings.TrimSpace(*body.DefaultConfigID)
			}
			if body.AutoStartDefault != nil {
				st.AutoStartDefault = *body.AutoStartDefault
			}
			if body.DefaultEngineHost != nil {
				st.DefaultEngineHost = strings.TrimSpace(*body.DefaultEngineHost)
			}
			if body.DefaultEnginePort != nil {
				if *body.DefaultEnginePort <= 0 {
					st.DefaultEnginePort = 0
				} else if *body.DefaultEnginePort <= 65535 {
					st.DefaultEnginePort = *body.DefaultEnginePort
				}
			}
			if body.AutoAttachEngineAPIKey != nil {
				v := *body.AutoAttachEngineAPIKey
				st.AutoAttachEngineAPIKey = &v
			}
			if body.WebhookURL != nil {
				st.WebhookURL = strings.TrimSpace(*body.WebhookURL)
			}
			if body.CrashToastEnabled != nil {
				v := *body.CrashToastEnabled
				st.CrashToastEnabled = &v
			}
		})
	}
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}

	if err := os.MkdirAll(updated.ConfigsDir, 0o755); err != nil {
		writeError(w, http.StatusBadRequest, "cannot access configs directory: "+err.Error())
		return
	}

	s.mu.Lock()
	s.configsDir = updated.ConfigsDir
	if appCfg, appErr := config.LoadAppConfig(updated.ConfigsDir); appErr == nil {
		appCfg = config.MergeWorkspaceDirs(appCfg, updated.RuntimesDir, updated.ModelsDir, updated.EngineRuntimeDirs, updated.ExtraModelsDirs)
		appCfg = config.MergeExtraRuntimesDirs(appCfg, updated.ExtraRuntimesDirs)
		s.appCfg = appCfg
		s.manager.UpdateAppConfig(appCfg)
	} else {
		merged := config.MergeWorkspaceDirs(s.appCfg, updated.RuntimesDir, updated.ModelsDir, updated.EngineRuntimeDirs, updated.ExtraModelsDirs)
		s.appCfg = config.MergeExtraRuntimesDirs(merged, updated.ExtraRuntimesDirs)
		s.manager.UpdateAppConfig(s.appCfg)
	}
	s.mu.Unlock()
	if s.bench != nil && (updated.SuitesDir != "" || body.ExtraSuitesDirs != nil || body.ResetPaths) {
		_ = s.bench.SetAllSuitesDirs(updated.SuitesDir, updated.ExtraSuitesDirs)
	}
	s.notifySettingsChanged()

	writeJSON(w, http.StatusOK, map[string]any{
		"settings":      updated,
		"defaults":      settings.DefaultSettings(s.settingsStore.BaseDir()),
		"settings_path": s.settingsStore.Path(),
	})
}

func (s *Server) handleOpenFolder(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Kind string `json:"kind"`
		ID   string `json:"id"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body")
		return
	}
	var st settings.Settings
	if s.settingsStore != nil {
		st = s.settingsStore.Load()
	} else {
		st.ConfigsDir = s.currentConfigsDir()
	}
	kind := strings.TrimSpace(body.Kind)
	var target string
	switch kind {
	case "configs":
		target = s.currentConfigsDir()
	case "extra_config":
		wantPath := filepath.Clean(strings.TrimSpace(body.ID))
		for _, extra := range st.ExtraConfigsDirs {
			if strings.EqualFold(filepath.Clean(extra), wantPath) {
				target = extra
				break
			}
		}
		if target == "" {
			writeError(w, http.StatusBadRequest, "folder is not in configured additional run config folders")
			return
		}
	case "runtimes":
		target = st.RuntimesDir
	case "runtime":
		cleanID := strings.TrimSpace(body.ID)
		if cleanID == "" || cleanID == "." || cleanID == ".." || strings.ContainsAny(cleanID, `/\`) {
			writeError(w, http.StatusBadRequest, "invalid runtime id")
			return
		}
		if rm := s.runtimeMgr(); rm != nil {
			if rt, ok := rm.FindInstalledByID(cleanID); ok {
				target = rt.Path
				break
			}
		}
		if cleanID == "_root" {
			target = st.RuntimesDir
		} else if strings.HasPrefix(cleanID, "_root_") {
			engKey := config.NormalizeEngine(strings.TrimPrefix(cleanID, "_root_"))
			if st.EngineRuntimeDirs != nil && st.EngineRuntimeDirs[engKey] != "" {
				target = st.EngineRuntimeDirs[engKey]
			} else {
				target = st.RuntimesDir
			}
		} else {
			base := filepath.Clean(st.RuntimesDir)
			cand := filepath.Clean(filepath.Join(base, cleanID))
			if !strings.HasPrefix(cand, base+string(filepath.Separator)) {
				writeError(w, http.StatusBadRequest, "invalid runtime path")
				return
			}
			target = cand
		}
	case "extra_runtime":
		wantPath := filepath.Clean(strings.TrimSpace(body.ID))
		for _, extra := range st.ExtraRuntimesDirs {
			if strings.EqualFold(filepath.Clean(extra), wantPath) {
				target = extra
				break
			}
		}
		if target == "" {
			writeError(w, http.StatusBadRequest, "folder is not in configured additional runtime folders")
			return
		}
	case "models":
		target = st.ModelsDir
	case "extra_model":
		wantPath := filepath.Clean(strings.TrimSpace(body.ID))
		for _, extra := range st.ExtraModelsDirs {
			if strings.EqualFold(filepath.Clean(extra), wantPath) {
				target = extra
				break
			}
		}
		if target == "" {
			writeError(w, http.StatusBadRequest, "folder is not in configured additional model folders")
			return
		}
	case "suites":
		target = st.SuitesDir
	case "extra_suite":
		wantPath := filepath.Clean(strings.TrimSpace(body.ID))
		for _, extra := range st.ExtraSuitesDirs {
			if strings.EqualFold(filepath.Clean(extra), wantPath) {
				target = extra
				break
			}
		}
		if target == "" {
			writeError(w, http.StatusBadRequest, "folder is not in configured additional custom tests folders")
			return
		}
	case "basalt":
		target = st.EngineRuntimeDirs[config.EngineBasalt]
	case "strata":
		target = st.EngineRuntimeDirs[config.EngineStrata]
	default:
		if strings.HasPrefix(kind, "engine:") {
			engKey := config.NormalizeEngine(strings.TrimPrefix(kind, "engine:"))
			target = st.EngineRuntimeDirs[engKey]
		}
		if target == "" {
			writeError(w, http.StatusBadRequest, "unsupported folder kind")
			return
		}
	}
	if err := settings.OpenFolder(target); err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"opened": target})
}

func (s *Server) handleListRuntimes(w http.ResponseWriter, r *http.Request) {
	rm := s.runtimeMgr()
	if rm == nil {
		writeError(w, http.StatusServiceUnavailable, "runtime manager not initialized")
		return
	}
	refresh := r.URL.Query().Get("refresh") == "1"
	engineFilter := strings.TrimSpace(r.URL.Query().Get("engine"))
	runtimesDir := s.currentAppCfg().Defaults.RuntimeDir
	var extraRuntimeDirs []string
	var engineDirs map[string]string
	if s.settingsStore != nil {
		st := s.settingsStore.Load()
		runtimesDir = st.RuntimesDir
		extraRuntimeDirs = st.ExtraRuntimesDirs
		engineDirs = st.EngineRuntimeDirs
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"hardware":            rm.Hardware(r.Context(), refresh),
		"installed":           rm.ListInstalled(engineFilter),
		"job":                 rm.GetJob(),
		"runtimes_dir":        runtimesDir,
		"extra_runtimes_dirs": extraRuntimeDirs,
		"engine_runtime_dirs": engineDirs,
	})
}

func (s *Server) handleRuntimeCatalog(w http.ResponseWriter, r *http.Request) {
	rm := s.runtimeMgr()
	if rm == nil {
		writeError(w, http.StatusServiceUnavailable, "runtime manager not initialized")
		return
	}
	eng := config.NormalizeEngine(r.URL.Query().Get("engine"))
	refresh := r.URL.Query().Get("refresh") == "1"
	cat, err := rm.GetCatalog(r.Context(), eng, refresh)
	if err != nil {
		writeError(w, http.StatusBadGateway, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, cat)
}

func (s *Server) handleRuntimeInstall(w http.ResponseWriter, r *http.Request) {
	rm := s.runtimeMgr()
	if rm == nil {
		writeError(w, http.StatusServiceUnavailable, "runtime manager not initialized")
		return
	}
	var body struct {
		Engine    string `json:"engine"`
		VariantID string `json:"variant_id"`
	}
	_ = decodeJSONBody(w, r, &body)
	job, err := rm.StartInstall(body.Engine, body.VariantID)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusAccepted, job)
}

func (s *Server) handleRuntimeInstallCancel(w http.ResponseWriter, _ *http.Request) {
	rm := s.runtimeMgr()
	if rm == nil {
		writeError(w, http.StatusServiceUnavailable, "runtime manager not initialized")
		return
	}
	if err := rm.CancelInstall(); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"job": rm.GetJob()})
}

func (s *Server) handleDeleteRuntime(w http.ResponseWriter, r *http.Request) {
	rm := s.runtimeMgr()
	if rm == nil {
		writeError(w, http.StatusServiceUnavailable, "runtime manager not initialized")
		return
	}
	id := r.PathValue("id")
	activeWorkingDir := ""
	if s.manager.IsRunning() {
		st := s.manager.GetStatus()
		if rc, err := s.findConfig(st.ActiveConfigID); err == nil {
			activeWorkingDir = config.BuildCommand(s.currentAppCfg(), rc).WorkingDir
		}
	}
	if err := rm.DeleteInstalled(id, activeWorkingDir); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"deleted": id})
}

func (s *Server) handleListModels(w http.ResponseWriter, _ *http.Request) {
	mm := s.modelMgr()
	if mm == nil {
		writeError(w, http.StatusServiceUnavailable, "model manager not initialized")
		return
	}
	modelsDir, extraModelsDirs := s.currentModelsDirs()
	writeJSON(w, http.StatusOK, map[string]any{
		"models_dir":        modelsDir,
		"extra_models_dirs": extraModelsDirs,
		"all_models_dirs":   mm.AllModelsDirs(),
		"local":             mm.ListLocal(),
		"starter_models":    s.quickStarterModelStatuses(),
		"job":               mm.GetJob(),
	})
}

func (s *Server) handleBrowseHF(w http.ResponseWriter, r *http.Request) {
	mm := s.modelMgr()
	if mm == nil {
		writeError(w, http.StatusServiceUnavailable, "model manager not initialized")
		return
	}
	repo := strings.TrimSpace(r.URL.Query().Get("repo"))
	listing, err := mm.BrowseRepo(r.Context(), repo)
	if err != nil {
		writeError(w, http.StatusBadGateway, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, listing)
}

func (s *Server) handleDownloadModel(w http.ResponseWriter, r *http.Request) {
	mm := s.modelMgr()
	if mm == nil {
		writeError(w, http.StatusServiceUnavailable, "model manager not initialized")
		return
	}
	var payload struct {
		models.DownloadRequest
		RejectIfInLibrary bool `json:"reject_if_in_library"`
	}
	if err := decodeJSONBody(w, r, &payload); err != nil {
		writeError(w, http.StatusBadRequest, "invalid download request")
		return
	}
	if payload.RejectIfInLibrary && len(payload.Files) > 0 {
		allPresent := true
		var foundPath string
		for _, f := range payload.Files {
			p, ok := mm.FindLocalFile(payload.Repo, f)
			if !ok {
				allPresent = false
				break
			}
			if foundPath == "" {
				foundPath = p
			}
		}
		if allPresent {
			writeError(w, http.StatusConflict, fmt.Sprintf("model is already in your local model library (%s)", foundPath))
			return
		}
	}
	job, err := mm.StartDownload(payload.DownloadRequest)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusAccepted, job)
}

func (s *Server) handleCancelModelDownload(w http.ResponseWriter, _ *http.Request) {
	mm := s.modelMgr()
	if mm == nil {
		writeError(w, http.StatusServiceUnavailable, "model manager not initialized")
		return
	}
	if err := mm.CancelDownload(); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"job": mm.GetJob()})
}

func (s *Server) handleDeleteModel(w http.ResponseWriter, r *http.Request) {
	mm := s.modelMgr()
	if mm == nil {
		writeError(w, http.StatusServiceUnavailable, "model manager not initialized")
		return
	}
	var body struct {
		RelPath string `json:"rel_path"`
		Path    string `json:"path"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil || (strings.TrimSpace(body.RelPath) == "" && strings.TrimSpace(body.Path) == "") {
		writeError(w, http.StatusBadRequest, "missing rel_path or path")
		return
	}
	if err := mm.DeleteLocalByPath(body.RelPath, body.Path); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	deleted := body.RelPath
	if deleted == "" {
		deleted = body.Path
	}
	writeJSON(w, http.StatusOK, map[string]string{"deleted": deleted})
}

func (s *Server) handleCreateConfigFromModel(w http.ResponseWriter, r *http.Request) {
	var body struct {
		ModelPath  string `json:"model_path"`
		MMProjPath string `json:"mmproj_path"`
		Engine     string `json:"engine"`
		Name       string `json:"name"`
		ID         string `json:"id"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil || strings.TrimSpace(body.ModelPath) == "" {
		writeError(w, http.StatusBadRequest, "missing model_path")
		return
	}
	modelPath := strings.TrimSpace(body.ModelPath)
	eng := config.NormalizeEngine(body.Engine)
	lowModelPath := strings.ToLower(modelPath)
	if strings.TrimSpace(body.Engine) == "" {
		if strings.HasSuffix(lowModelPath, ".basalt") {
			eng = config.EngineBasalt
		} else if strings.HasSuffix(lowModelPath, ".strata") {
			eng = config.EngineStrata
		}
	}
	tplID := inferTemplateForModel(eng, filepath.Base(modelPath), strings.TrimSpace(body.MMProjPath) != "")
	tpl, _, ok := config.FindTemplateForEngine(eng, tplID)
	if !ok {
		writeError(w, http.StatusBadRequest, "no starter template available for engine "+eng)
		return
	}

	displayName := strings.TrimSpace(body.Name)
	if displayName == "" {
		base := strings.TrimSuffix(filepath.Base(modelPath), filepath.Ext(modelPath))
		base = strings.TrimSuffix(base, "-00001-of-00002")
		displayName = base
	}
	configsDir := s.currentConfigsDir()
	_ = os.MkdirAll(configsDir, 0o755)

	newID := strings.TrimSpace(body.ID)
	if newID == "" {
		newID = config.NextAvailableID(configsDir, displayName)
	} else if err := config.ValidateID(newID); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	var modelsDir string
	if s.settingsStore != nil {
		modelsDir = s.settingsStore.Load().ModelsDir
	}
	rawYAML, err := config.RenderTemplateYAMLForEngine(eng, tpl.ID, displayName, modelsDir)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	targetRuntimeDir := ""
	hasGPU := len(s.gpuNames()) > 0
	if rm := s.runtimeMgr(); rm != nil {
		targetRuntimeDir = rm.PreferredRuntimeDir(eng)
		if !hasGPU {
			hw := rm.Hardware(r.Context(), false)
			hasGPU = hw.PrimaryVendor != "" && hw.PrimaryVendor != "cpu"
		}
	}
	rawYAML = config.ApplyTemplateDefaults(rawYAML, targetRuntimeDir, hasGPU)
	rawYAML = config.ApplyModelPaths(rawYAML, modelPath, strings.TrimSpace(body.MMProjPath))
	defHost, defPort, attachKey := s.newConfigNetworkDefaults(0)
	rawYAML = config.ApplyNetworkAndAuthDefaults(rawYAML, eng, defHost, defPort, attachKey)
	rc, err := config.SaveRunConfigYAML(configsDir, newID, rawYAML)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, s.buildConfigView(s.currentAppCfg(), rc))
}

func inferTemplateForModel(eng, filename string, hasMMProj bool) string {
	low := strings.ToLower(filename)
	if eng == config.EngineBasalt {
		if hasMMProj || strings.Contains(low, "vl") || strings.Contains(low, "vision") {
			return "basalt-vision"
		}
		if strings.Contains(low, "moe") || strings.Contains(low, "a3b") || strings.Contains(low, "qwen4") {
			return "basalt-moe"
		}
		return "basalt-moe"
	}
	if eng == config.EngineStrata {
		if strings.Contains(low, "qwen4") {
			return "strata-qwen4"
		}
		return "strata-moe"
	}
	switch {
	case strings.Contains(low, "gemma"):
		return "gemma"
	case strings.Contains(low, "qwen"):
		return "qwen-moe"
	case strings.Contains(low, "llama"):
		return "llama"
	case strings.Contains(low, "mistral") || strings.Contains(low, "devstral"):
		return "mistral"
	case strings.Contains(low, "r1") || strings.Contains(low, "qwq") || strings.Contains(low, "thinking"):
		return "reasoning"
	default:
		return "generic"
	}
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

func (s *Server) buildSuitesResponse() map[string]any {
	if s.bench == nil {
		return map[string]any{
			"suites":       []any{},
			"warnings":     []any{},
			"custom_files": []any{},
			"suites_dir":   "",
		}
	}
	dir := s.bench.SuitesDir()
	dirs := s.bench.AllSuitesDirs()
	files, _ := bench.ListCustomSuiteFilesFromDirs(dirs)
	return map[string]any{
		"suites":       s.bench.ListSuites(),
		"warnings":     s.bench.SuiteWarnings(),
		"custom_files": files,
		"suites_dir":   dir,
		"suites_dirs":  dirs,
	}
}

func (s *Server) handleBenchSuites(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.buildSuitesResponse())
}

func (s *Server) handleBenchReloadSuites(w http.ResponseWriter, _ *http.Request) {
	if s.bench == nil {
		writeJSON(w, http.StatusOK, s.buildSuitesResponse())
		return
	}
	if err := s.bench.ReloadSuites(); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, s.buildSuitesResponse())
}

func (s *Server) handleCreateCustomSuite(w http.ResponseWriter, r *http.Request) {
	if s.bench == nil {
		writeError(w, http.StatusServiceUnavailable, "benchmark manager not initialized")
		return
	}
	var body struct {
		ID      string `json:"id"`
		RawYAML string `json:"raw_yaml"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body")
		return
	}
	id := strings.TrimSpace(body.ID)
	if id == "" {
		writeError(w, http.StatusBadRequest, "missing suite id")
		return
	}
	dir := s.bench.SuitesDir()
	for _, ext := range []string{".yaml", ".yml"} {
		if _, err := os.Stat(filepath.Join(dir, id+ext)); err == nil {
			writeError(w, http.StatusConflict, fmt.Sprintf("custom suite %q already exists", id))
			return
		}
	}
	saved, err := bench.SaveCustomSuiteYAML(dir, id, body.RawYAML)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	_ = s.bench.ReloadSuites()
	resp := s.buildSuitesResponse()
	resp["saved"] = saved
	writeJSON(w, http.StatusCreated, resp)
}

func (s *Server) handleSaveCustomSuite(w http.ResponseWriter, r *http.Request) {
	if s.bench == nil {
		writeError(w, http.StatusServiceUnavailable, "benchmark manager not initialized")
		return
	}
	id := r.PathValue("id")
	var body struct {
		RawYAML string `json:"raw_yaml"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body")
		return
	}
	saved, err := bench.SaveCustomSuiteYAML(s.bench.SuitesDir(), id, body.RawYAML)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	_ = s.bench.ReloadSuites()
	resp := s.buildSuitesResponse()
	resp["saved"] = saved
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleDeleteCustomSuite(w http.ResponseWriter, r *http.Request) {
	if s.bench == nil {
		writeError(w, http.StatusServiceUnavailable, "benchmark manager not initialized")
		return
	}
	id := r.PathValue("id")
	if err := bench.DeleteCustomSuiteFile(s.bench.SuitesDir(), id); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	_ = s.bench.ReloadSuites()
	resp := s.buildSuitesResponse()
	resp["deleted"] = id
	writeJSON(w, http.StatusOK, resp)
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
	run, err := s.bench.Start(strings.TrimSpace(body.SuiteID), st, rc, s.currentAppCfg())
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if isTruthyQuery(r, "wait") {
		timeoutSec := parseWaitTimeoutSec(r, 600, 900)
		finalRec, ok := s.waitForBenchCompletion(r, run.RunID, time.Duration(timeoutSec)*time.Second)
		if !ok {
			writeJSON(w, http.StatusGatewayTimeout, map[string]any{
				"error": "timed out waiting for benchmark completion",
				"run":   finalRec,
			})
			return
		}
		writeJSON(w, http.StatusOK, finalRec)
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

func (s *Server) handleGetPowerStatus(w http.ResponseWriter, _ *http.Request) {
	pm := s.powerManager()
	if pm == nil {
		writeJSON(w, http.StatusOK, power.PowerStatus{State: "idle"})
		return
	}
	writeJSON(w, http.StatusOK, pm.GetStatus())
}

func (s *Server) handleTriggerPower(w http.ResponseWriter, r *http.Request) {
	pm := s.powerManager()
	if pm == nil {
		writeError(w, http.StatusServiceUnavailable, "power manager not initialized")
		return
	}
	var body struct {
		Action     string `json:"action"`
		TimeoutSec int    `json:"timeout_sec"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body")
		return
	}
	st, err := pm.Trigger(body.Action, body.TimeoutSec)
	if err != nil {
		if strings.Contains(err.Error(), "already") {
			writeError(w, http.StatusConflict, err.Error())
			return
		}
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusAccepted, st)
}

func (s *Server) handleCancelPower(w http.ResponseWriter, _ *http.Request) {
	pm := s.powerManager()
	if pm == nil {
		writeError(w, http.StatusServiceUnavailable, "power manager not initialized")
		return
	}
	st, err := pm.Cancel()
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, st)
}

func (s *Server) handleOnboardingStatus(w http.ResponseWriter, r *http.Request) {
	var st settings.Settings
	if s.settingsStore != nil {
		st = s.settingsStore.Load()
	} else {
		st = settings.DefaultSettings(settings.AppBaseDir())
	}
	st.ConfigsDir = s.currentConfigsDir()
	cfgs, _ := s.loadAllRunConfigs()

	var installedRuntimes []runtimes.InstalledRuntime
	var hw runtimes.HardwareProfile
	if rm := s.runtimeMgr(); rm != nil {
		installedRuntimes = rm.ListInstalled("")
		hw = rm.Hardware(r.Context(), false)
	}
	var localModels []models.LocalModel
	if mm := s.modelMgr(); mm != nil {
		localModels = mm.ListLocal()
	}

	starters := s.quickStarterModelStatuses()
	primaryStarter := starters[0]
	hasEngineAPIKey := false
	if ss := s.secrets(); ss != nil {
		_, hasEngineAPIKey = ss.Get(secrets.EngineAPIKeyName)
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"completed":          st.OnboardingCompleted,
		"has_configs":        len(cfgs) > 0,
		"has_runtimes":       len(installedRuntimes) > 0,
		"has_models":         len(localModels) > 0,
		"has_engine_api_key": hasEngineAPIKey,
		"settings":           st,
		"hardware":           hw,
		"starter_models":     starters,
		"starter_model":      primaryStarter,
	})
}

func (s *Server) handleOnboardingHelloWorld(w http.ResponseWriter, _ *http.Request) {
	configsDir := s.currentConfigsDir()
	appCfg := s.effectiveAppCfg(s.currentAppCfg())

	// Pick the universal ~491 MB Hello World GGUF if present in any configured model folder,
	// otherwise fall back to the smallest local llama.cpp GGUF model.
	modelPath := ""
	modelTitle := "Qwen2.5 0.5B"
	starters := s.quickStarterModelStatuses()
	if len(starters) > 0 && starters[0].InLibrary && starters[0].LocalPath != "" {
		modelPath = starters[0].LocalPath
	} else if mm := s.modelMgr(); mm != nil {
		var smallest *models.LocalModel
		for i := range mm.ListLocal() {
			m := mm.ListLocal()[i]
			if m.Engine != config.EngineLlamaCpp {
				continue
			}
			if smallest == nil || (m.SizeBytes > 0 && m.SizeBytes < smallest.SizeBytes) {
				cp := m
				smallest = &cp
			}
		}
		if smallest != nil {
			modelPath = smallest.Path
			modelTitle = strings.TrimSuffix(smallest.Name, filepath.Ext(smallest.Name))
		}
	}

	runtimeDir := ""
	if rm := s.runtimeMgr(); rm != nil {
		runtimeDir = rm.PreferredRuntimeDir(config.EngineLlamaCpp)
	}
	if runtimeDir == "" {
		runtimeDir = config.ResolveDefaultRuntimeDir(appCfg, config.EngineLlamaCpp, config.DefaultBinaryName(), appCfg.Defaults.RuntimeDir)
	}

	// Pick a free loopback port starting at 8080 so first-time users never collide with existing services.
	port := 8080
	for _, cand := range []int{8080, 8081, 8083, 8084, 8085, 8086, 8087, 8088, 8089} {
		if !config.CheckPortInUse("127.0.0.1", cand) {
			port = cand
			break
		}
	}

	displayName := "Hello World (" + modelTitle + ")"
	if modelPath == "" {
		modelPath = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
	}

	rawYAML := fmt.Sprintf(`# Universal Hello World starter created by the LlamaWatcher Setup Wizard.
# Open http://127.0.0.1:%d in your browser once Ready to test local chat!
engine: llama.cpp
name: %q
description: Universal Hello World chat starter that runs on virtually any PC (CPU or GPU).
runtime_dir: %q
binary: %q

priority: below_normal
auto_restart: false

host: 127.0.0.1
port: %d
model: %q

args:
  ctx-size: 4096
  n-gpu-layers: 99
  # parallel: 2
  flash-attn: on
  jinja: true
  timeout: 120
  # api-key-file: ${secret_file:engine_api_key}

extra_args: []
`, port, displayName, runtimeDir, config.DefaultBinaryName(), port, modelPath)

	const id = "hello-world"
	saved, err := config.SaveRunConfigYAML(configsDir, id, rawYAML)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	preview := config.BuildCommand(appCfg, saved)
	writeJSON(w, http.StatusCreated, map[string]any{
		"config":  saved,
		"preview": preview,
		"port":    port,
	})
}

func (s *Server) handleOnboardingComplete(w http.ResponseWriter, _ *http.Request) {
	if s.settingsStore == nil {
		writeJSON(w, http.StatusOK, map[string]any{"completed": true})
		return
	}
	st, err := s.settingsStore.Update(func(cur *settings.Settings) {
		cur.OnboardingCompleted = true
	})
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"completed": st.OnboardingCompleted})
}

func (s *Server) handleOnboardingReset(w http.ResponseWriter, _ *http.Request) {
	if s.settingsStore == nil {
		writeJSON(w, http.StatusOK, map[string]any{"completed": false})
		return
	}
	st, err := s.settingsStore.Update(func(cur *settings.Settings) {
		cur.OnboardingCompleted = false
	})
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"completed": st.OnboardingCompleted})
}

func (s *Server) handleListCrashes(w http.ResponseWriter, _ *http.Request) {
	cs := s.crashStore()
	if cs == nil {
		writeJSON(w, http.StatusOK, map[string]any{"crashes": []any{}})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"crashes": cs.List()})
}

func (s *Server) handleClearCrashes(w http.ResponseWriter, _ *http.Request) {
	cs := s.crashStore()
	if cs == nil {
		writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
		return
	}
	if err := cs.Clear(); err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func (s *Server) handleTestWebhook(w http.ResponseWriter, r *http.Request) {
	var body struct {
		WebhookURL string `json:"webhook_url"`
	}
	_ = decodeJSONBody(w, r, &body)
	target := strings.TrimSpace(body.WebhookURL)
	if target == "" && s.settingsStore != nil {
		target = strings.TrimSpace(s.settingsStore.Load().WebhookURL)
	}
	if target == "" {
		writeError(w, http.StatusBadRequest, "enter a webhook URL first")
		return
	}
	testRec := forensics.CrashRecord{
		EventType: "test",
		ConfigID:  s.manager.GetStatus().ActiveConfigID,
		Category:  "test",
		Summary:   "Test notification from LlamaWatcher",
		Timestamp: time.Now().UTC(),
	}
	if testRec.ConfigID == "" {
		testRec.ConfigID = "llamawatcher"
	}
	if err := forensics.SendWebhook(r.Context(), nil, target, testRec); err != nil {
		writeError(w, http.StatusBadGateway, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
}

func (s *Server) handleGetRouter(w http.ResponseWriter, _ *http.Request) {
	rp := s.Router()
	if rp == nil {
		writeJSON(w, http.StatusOK, map[string]any{
			"config": router.Config{},
			"status": router.Status{},
		})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"config": rp.GetConfig(),
		"status": rp.Status(),
	})
}

func (s *Server) handleUpdateRouter(w http.ResponseWriter, r *http.Request) {
	var body router.Config
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid router config")
		return
	}
	if body.Routes == nil {
		body.Routes = map[string]string{}
	}
	if s.settingsStore != nil {
		if _, err := s.settingsStore.Update(func(st *settings.Settings) {
			st.Router = settings.RouterSettings{
				Enabled:       body.Enabled,
				Routes:        body.Routes,
				IdleUnloadSec: body.IdleUnloadSec,
				APIKey:        strings.TrimSpace(body.APIKey),
				ModelsINIPath: strings.TrimSpace(body.ModelsINIPath),
			}
		}); err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
	}
	if rp := s.Router(); rp != nil {
		rp.UpdateConfig(body)
		writeJSON(w, http.StatusOK, map[string]any{
			"config": rp.GetConfig(),
			"status": rp.Status(),
		})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"config": body})
}

func (s *Server) handleImportRouterINI(w http.ResponseWriter, r *http.Request) {
	var body struct {
		RawINI string `json:"raw_ini"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request body")
		return
	}
	parsed := router.ParseModelsINI(body.RawINI)
	if len(parsed) == 0 {
		writeError(w, http.StatusBadRequest, "no [alias] sections found in models.ini text")
		return
	}
	rp := s.Router()
	if rp == nil {
		writeJSON(w, http.StatusOK, map[string]any{"routes": parsed})
		return
	}
	cfg := rp.GetConfig()
	if cfg.Routes == nil {
		cfg.Routes = map[string]string{}
	}
	for k, v := range parsed {
		cfg.Routes[k] = v
	}
	rp.UpdateConfig(cfg)
	if s.settingsStore != nil {
		_, _ = s.settingsStore.Update(func(st *settings.Settings) {
			st.Router.Routes = cfg.Routes
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"config": rp.GetConfig(),
		"status": rp.Status(),
	})
}

func (s *Server) handleListSecrets(w http.ResponseWriter, _ *http.Request) {
	ss := s.secrets()
	if ss == nil {
		writeJSON(w, http.StatusOK, map[string]any{
			"names":              []string{},
			"has_engine_api_key": false,
		})
		return
	}
	names := ss.Names()
	_, hasEngineKey := ss.Get(secrets.EngineAPIKeyName)
	writeJSON(w, http.StatusOK, map[string]any{
		"names":              names,
		"has_engine_api_key": hasEngineKey,
	})
}

func (s *Server) handleRevealSecret(w http.ResponseWriter, r *http.Request) {
	ss := s.secrets()
	if ss == nil {
		writeError(w, http.StatusServiceUnavailable, "secrets store not initialized")
		return
	}
	name := strings.TrimSpace(r.PathValue("name"))
	if err := secrets.ValidateName(name); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	val, ok := ss.Get(name)
	if !ok {
		writeError(w, http.StatusNotFound, "secret not found: "+name)
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{
		"name":  name,
		"value": val,
	})
}

func (s *Server) handleSetSecret(w http.ResponseWriter, r *http.Request) {
	ss := s.secrets()
	if ss == nil {
		writeError(w, http.StatusServiceUnavailable, "secrets store not initialized")
		return
	}
	name := strings.TrimSpace(r.PathValue("name"))
	var body struct {
		Value string `json:"value"`
	}
	if err := decodeJSONBody(w, r, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid secret payload")
		return
	}
	if err := ss.Set(name, body.Value); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	_, hasEngineKey := ss.Get(secrets.EngineAPIKeyName)
	writeJSON(w, http.StatusOK, map[string]any{
		"name":               name,
		"names":              ss.Names(),
		"has_engine_api_key": hasEngineKey,
	})
}

func (s *Server) handleGenerateEngineAPIKey(w http.ResponseWriter, _ *http.Request) {
	ss := s.secrets()
	if ss == nil {
		writeError(w, http.StatusServiceUnavailable, "secrets store not initialized")
		return
	}
	key, err := ss.GenerateEngineAPIKey()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"name":               secrets.EngineAPIKeyName,
		"value":              key,
		"names":              ss.Names(),
		"has_engine_api_key": true,
	})
}

func (s *Server) handleDeleteSecret(w http.ResponseWriter, r *http.Request) {
	ss := s.secrets()
	if ss == nil {
		writeError(w, http.StatusServiceUnavailable, "secrets store not initialized")
		return
	}
	name := strings.TrimSpace(r.PathValue("name"))
	if err := ss.Delete(name); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	_, hasEngineKey := ss.Get(secrets.EngineAPIKeyName)
	writeJSON(w, http.StatusOK, map[string]any{
		"deleted":            name,
		"names":              ss.Names(),
		"has_engine_api_key": hasEngineKey,
	})
}

func (s *Server) updaterCtrl() UpdaterController {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.updater
}

func devUpdaterStatus() updater.Status {
	return updater.Status{
		Enabled:        false,
		CurrentVersion: version.Display(),
		CurrentHash:    version.Commit,
		CurrentBuiltAt: version.BuiltAt,
		Phase:          "disabled",
	}
}

func (s *Server) handleUpdaterStatus(w http.ResponseWriter, _ *http.Request) {
	u := s.updaterCtrl()
	if u == nil {
		writeJSON(w, http.StatusOK, devUpdaterStatus())
		return
	}
	writeJSON(w, http.StatusOK, u.Status())
}

func (s *Server) handleUpdaterCheck(w http.ResponseWriter, r *http.Request) {
	u := s.updaterCtrl()
	if u == nil {
		writeJSON(w, http.StatusOK, devUpdaterStatus())
		return
	}
	writeJSON(w, http.StatusOK, u.CheckNow(r.Context()))
}

func (s *Server) handleUpdaterApply(w http.ResponseWriter, _ *http.Request) {
	u := s.updaterCtrl()
	if u == nil {
		writeError(w, http.StatusBadRequest, "In-app updates are only available on GitHub release builds")
		return
	}
	if err := u.StartApply(); err != nil {
		if strings.Contains(strings.ToLower(err.Error()), "already in progress") {
			writeError(w, http.StatusConflict, err.Error())
			return
		}
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusAccepted, u.Status())
}

func isWildcardHost(host string) bool {
	h := strings.TrimSpace(host)
	return h == "0.0.0.0" || h == "::"
}

func (s *Server) handleGetDashboardNetwork(w http.ResponseWriter, _ *http.Request) {
	s.mu.RLock()
	host := strings.TrimSpace(s.appCfg.Server.Host)
	port := s.appCfg.Server.Port
	rebindSupported := s.onDashboardHostChanged != nil
	s.mu.RUnlock()
	if host == "" {
		host = "127.0.0.1"
	}
	if port <= 0 {
		port = 7860
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"host":                  host,
		"port":                  port,
		"lan_access":            isWildcardHost(host),
		"live_rebind_supported": rebindSupported,
	})
}

func (s *Server) handleUpdateDashboardNetwork(w http.ResponseWriter, r *http.Request) {
	var body struct {
		LANAccess *bool  `json:"lan_access"`
		Host      string `json:"host"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON payload")
		return
	}
	targetHost := strings.TrimSpace(body.Host)
	if body.LANAccess != nil {
		if *body.LANAccess {
			targetHost = "0.0.0.0"
		} else {
			targetHost = "127.0.0.1"
		}
	}
	if targetHost == "" {
		writeError(w, http.StatusBadRequest, "missing lan_access or host")
		return
	}
	if strings.EqualFold(targetHost, "localhost") {
		targetHost = "127.0.0.1"
	}
	if err := config.SaveAppServerHost(s.currentConfigsDir(), targetHost); err != nil {
		if strings.Contains(strings.ToLower(err.Error()), "invalid dashboard host") {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	s.mu.Lock()
	prevHost := strings.TrimSpace(s.appCfg.Server.Host)
	if prevHost == "" {
		prevHost = "127.0.0.1"
	}
	s.appCfg.Server.Host = targetHost
	port := s.appCfg.Server.Port
	if port <= 0 {
		port = 7860
	}
	rebindFn := s.onDashboardHostChanged
	s.mu.Unlock()

	rebinding := prevHost != targetHost && rebindFn != nil
	writeJSON(w, http.StatusOK, map[string]any{
		"host":       targetHost,
		"port":       port,
		"lan_access": isWildcardHost(targetHost),
		"rebinding":  rebinding,
	})
	if rebinding {
		go func() {
			time.Sleep(150 * time.Millisecond)
			if err := rebindFn(targetHost); err != nil {
				log.Printf("dashboard rebind to %s failed: %v", targetHost, err)
			}
		}()
	}
}
