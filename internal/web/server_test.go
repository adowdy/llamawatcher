package web

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/adowdy/llamawatcher/internal/auth"
	"github.com/adowdy/llamawatcher/internal/autostart"
	"github.com/adowdy/llamawatcher/internal/bench"
	"github.com/adowdy/llamawatcher/internal/config"
	"github.com/adowdy/llamawatcher/internal/forensics"
	"github.com/adowdy/llamawatcher/internal/models"
	"github.com/adowdy/llamawatcher/internal/power"
	"github.com/adowdy/llamawatcher/internal/runner"
	"github.com/adowdy/llamawatcher/internal/runtimes"
	"github.com/adowdy/llamawatcher/internal/secrets"
	"github.com/adowdy/llamawatcher/internal/settings"
	"github.com/adowdy/llamawatcher/internal/updater"
)

func newTestServer(t *testing.T) (*Server, string, string) {
	t.Helper()
	base := t.TempDir()
	configsDir := filepath.Join(base, "configs")
	if err := os.MkdirAll(configsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	store := settings.NewStore(base)
	_, err := store.Update(func(st *settings.Settings) {
		st.ConfigsDir = configsDir
		st.ModelsDir = filepath.Join(base, "models")
		st.RuntimesDir = filepath.Join(base, "runtimes")
		st.SuitesDir = filepath.Join(base, "suites")
	})
	if err != nil {
		t.Fatal(err)
	}

	appCfg := config.DefaultAppConfig()
	mgr := runner.NewManager(appCfg, nil)
	benchMgr := bench.NewManager(filepath.Join(base, "history.jsonl"), filepath.Join(base, "suites"))
	srv := NewServer(configsDir, appCfg, mgr, benchMgr, store)
	return srv, base, configsDir
}

func doJSONReq(t *testing.T, handler http.Handler, method, target string, payload any) *httptest.ResponseRecorder {
	t.Helper()
	var body *bytes.Reader
	if payload != nil {
		b, err := json.Marshal(payload)
		if err != nil {
			t.Fatal(err)
		}
		body = bytes.NewReader(b)
	} else {
		body = bytes.NewReader(nil)
	}
	req := httptest.NewRequest(method, target, body)
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	return rec
}

func TestAPIListEnginesAndTemplates(t *testing.T) {
	srv, _, _ := newTestServer(t)
	h := srv.Handler()

	rec := doJSONReq(t, h, http.MethodGet, "/api/engines", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /api/engines status=%d body=%s", rec.Code, rec.Body.String())
	}
	var engResp struct {
		DefaultEngine string              `json:"default_engine"`
		Engines       []config.EngineInfo `json:"engines"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &engResp); err != nil {
		t.Fatal(err)
	}
	if engResp.DefaultEngine != config.EngineLlamaCpp || len(engResp.Engines) == 0 || engResp.Engines[0].ID != config.EngineLlamaCpp {
		t.Fatalf("unexpected /api/engines response: %+v", engResp)
	}

	tplRec := doJSONReq(t, h, http.MethodGet, "/api/configs/templates?engine=llama.cpp", nil)
	if tplRec.Code != http.StatusOK {
		t.Fatalf("GET /api/configs/templates status=%d body=%s", tplRec.Code, tplRec.Body.String())
	}
	var tplResp struct {
		Engine    string                  `json:"engine"`
		Templates []config.ConfigTemplate `json:"templates"`
	}
	if err := json.Unmarshal(tplRec.Body.Bytes(), &tplResp); err != nil {
		t.Fatal(err)
	}
	if tplResp.Engine != config.EngineLlamaCpp || len(tplResp.Templates) < 6 {
		t.Fatalf("unexpected templates response: %+v", tplResp)
	}

	badRec := doJSONReq(t, h, http.MethodGet, "/api/configs/templates?engine=unknown-xyz", nil)
	if badRec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for unknown engine, got %d", badRec.Code)
	}
}

func TestAPICreatePreviewAndRuntimeSchema(t *testing.T) {
	srv, base, _ := newTestServer(t)
	h := srv.Handler()

	createRec := doJSONReq(t, h, http.MethodPost, "/api/configs", map[string]any{
		"engine":      "llama.cpp",
		"template_id": "gemma",
		"name":        "Gemma Test",
		"id":          "gemma-test",
	})
	if createRec.Code != http.StatusCreated {
		t.Fatalf("POST /api/configs status=%d body=%s", createRec.Code, createRec.Body.String())
	}
	var view ConfigView
	if err := json.Unmarshal(createRec.Body.Bytes(), &view); err != nil {
		t.Fatal(err)
	}
	if view.Config.Engine != config.EngineLlamaCpp || view.Preview.Engine != config.EngineLlamaCpp {
		t.Fatalf("expected llama.cpp engine in ConfigView, got cfg=%q preview=%q", view.Config.Engine, view.Preview.Engine)
	}

	binDir := filepath.Join(base, "bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	binName := "llama-server"
	if runtime.GOOS == "windows" {
		binName = "llama-server.exe"
	}
	if err := os.WriteFile(filepath.Join(binDir, binName), []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}

	prevRec := doJSONReq(t, h, http.MethodPost, "/api/configs/preview", map[string]any{
		"id":       "gemma-test",
		"raw_yaml": "name: Gemma Test\nruntime_dir: " + binDir + "\nmodel: test.gguf\n",
	})
	if prevRec.Code != http.StatusOK {
		t.Fatalf("POST /api/configs/preview status=%d body=%s", prevRec.Code, prevRec.Body.String())
	}
	var prevView ConfigView
	if err := json.Unmarshal(prevRec.Body.Bytes(), &prevView); err != nil {
		t.Fatal(err)
	}
	if prevView.Preview.Engine != config.EngineLlamaCpp || len(prevView.Preview.LaunchErrors) != 0 {
		t.Fatalf("unexpected preview response: %+v", prevView.Preview)
	}

	schemaRec := doJSONReq(t, h, http.MethodGet, "/api/runtime/schema?engine=llama.cpp&exe="+filepath.Join(binDir, "missing-exe"), nil)
	if schemaRec.Code != http.StatusOK {
		t.Fatalf("GET /api/runtime/schema status=%d body=%s", schemaRec.Code, schemaRec.Body.String())
	}
	var schema config.RuntimeSchema
	if err := json.Unmarshal(schemaRec.Body.Bytes(), &schema); err != nil {
		t.Fatal(err)
	}
	if schema.Engine != config.EngineLlamaCpp || schema.Available {
		t.Fatalf("expected unavailable llama.cpp schema for missing exe, got %+v", schema)
	}
}

func TestAPIBasaltTemplatesSettingsAndPreflight(t *testing.T) {
	srv, base, _ := newTestServer(t)
	srv.SetGPUNamesFunc(func() []string {
		return []string{"NVIDIA GeForce RTX 4090"}
	})
	h := srv.Handler()

	// /api/engines includes both llama.cpp and basalt.
	engRec := doJSONReq(t, h, http.MethodGet, "/api/engines", nil)
	if engRec.Code != http.StatusOK {
		t.Fatalf("GET /api/engines status=%d", engRec.Code)
	}
	var engResp struct {
		Engines []config.EngineInfo `json:"engines"`
	}
	if err := json.Unmarshal(engRec.Body.Bytes(), &engResp); err != nil {
		t.Fatal(err)
	}
	if len(engResp.Engines) < 2 || engResp.Engines[0].ID != config.EngineLlamaCpp || engResp.Engines[1].ID != config.EngineBasalt {
		t.Fatalf("expected [llama.cpp, basalt], got %+v", engResp.Engines)
	}

	// /api/configs/templates?engine=basalt returns Basalt templates.
	tplRec := doJSONReq(t, h, http.MethodGet, "/api/configs/templates?engine=basalt", nil)
	if tplRec.Code != http.StatusOK {
		t.Fatalf("GET /api/configs/templates?engine=basalt status=%d", tplRec.Code)
	}
	var tplResp struct {
		Engine    string                  `json:"engine"`
		Templates []config.ConfigTemplate `json:"templates"`
	}
	if err := json.Unmarshal(tplRec.Body.Bytes(), &tplResp); err != nil {
		t.Fatal(err)
	}
	if tplResp.Engine != config.EngineBasalt || len(tplResp.Templates) != 3 {
		t.Fatalf("unexpected basalt templates response: %+v", tplResp)
	}

	// PUT /api/settings persists engine_runtime_dirs.basalt.
	basaltDir := filepath.Join(base, "basalt-bin")
	if err := os.MkdirAll(basaltDir, 0o755); err != nil {
		t.Fatal(err)
	}
	putRec := doJSONReq(t, h, http.MethodPut, "/api/settings", map[string]any{
		"engine_runtime_dirs": map[string]string{
			"basalt": basaltDir,
		},
	})
	if putRec.Code != http.StatusOK {
		t.Fatalf("PUT /api/settings status=%d body=%s", putRec.Code, putRec.Body.String())
	}

	// POST /api/configs/preview uses updated basalt dir and injects Blackwell GPU preflight warning.
	prevRec := doJSONReq(t, h, http.MethodPost, "/api/configs/preview", map[string]any{
		"id":       "basalt-test",
		"raw_yaml": "engine: basalt\nname: Basalt Test\nmodel: model.basalt\n",
	})
	if prevRec.Code != http.StatusOK {
		t.Fatalf("POST /api/configs/preview status=%d body=%s", prevRec.Code, prevRec.Body.String())
	}
	var view ConfigView
	if err := json.Unmarshal(prevRec.Body.Bytes(), &view); err != nil {
		t.Fatal(err)
	}
	if view.Preview.Engine != config.EngineBasalt || view.Preview.WorkingDir != basaltDir {
		t.Fatalf("expected basalt preview with WorkingDir=%q, got %+v", basaltDir, view.Preview)
	}
	if !strings.Contains(strings.Join(view.Preview.Warnings, "\n"), "Blackwell") {
		t.Fatalf("expected Blackwell preflight warning for RTX 4090, got %v", view.Preview.Warnings)
	}
}

func TestUIAssetsAndMultiEngineWorkflow(t *testing.T) {
	srv, base, _ := newTestServer(t)
	h := srv.Handler()

	// Verify static index.html exposes multi-engine UI controls and schema cache keying.
	idxRec := doJSONReq(t, h, http.MethodGet, "/", nil)
	if idxRec.Code != http.StatusOK {
		t.Fatalf("GET / status=%d", idxRec.Code)
	}
	html := idxRec.Body.String()
	for _, marker := range []string{
		"newCfgEnginePicker",
		"newCfgEngineNote",
		"configDirsList",
		"engineDirsList",
		"modelWeightDirsList",
		"customTestDirsList",
		"Custom Tests Directories",
		"/api/engines",
		"/api/configs/templates?engine=",
		"${eng}|${exe}",
		"engine-basalt",
		"btnMobileDrawer",
		"drawerBackdrop",
		"btnToggleTelemetry",
		"telemetrySummaryText",
		"@media (max-width: 900px)",
		"btnMoreActions",
		"moreActionsMenu",
		"btnHostRestart",
		"btnHostShutdown",
		"powerConfirmModal",
		"powerBanner",
		"httpsGuideModal",
		"btnOpenHttpsGuide",
		"btnHttpsGuideSettings",
		"tlsStatusBadge",
		"docs/https-homelab.md",
	} {
		if !strings.Contains(html, marker) {
			t.Errorf("expected index.html to contain %q", marker)
		}
	}

	// Full multi-engine workflow: create Basalt config -> preview -> schema -> settings update.
	basaltDir := filepath.Join(base, "basalt-runtime")
	if err := os.MkdirAll(basaltDir, 0o755); err != nil {
		t.Fatal(err)
	}
	putRec := doJSONReq(t, h, http.MethodPut, "/api/settings", map[string]any{
		"engine_runtime_dirs": map[string]string{
			"basalt": basaltDir,
		},
	})
	if putRec.Code != http.StatusOK {
		t.Fatalf("PUT /api/settings status=%d body=%s", putRec.Code, putRec.Body.String())
	}

	createRec := doJSONReq(t, h, http.MethodPost, "/api/configs", map[string]any{
		"engine":      "basalt",
		"template_id": "basalt-moe",
		"name":        "Qwen3 MoE Blackwell",
		"id":          "qwen3-basalt",
	})
	if createRec.Code != http.StatusCreated {
		t.Fatalf("POST /api/configs status=%d body=%s", createRec.Code, createRec.Body.String())
	}
	var created ConfigView
	if err := json.Unmarshal(createRec.Body.Bytes(), &created); err != nil {
		t.Fatal(err)
	}
	if created.Config.Engine != config.EngineBasalt || created.Preview.Engine != config.EngineBasalt {
		t.Fatalf("expected basalt engine, got cfg=%q preview=%q", created.Config.Engine, created.Preview.Engine)
	}
	if created.Preview.WorkingDir != basaltDir {
		t.Fatalf("expected WorkingDir=%q from settings, got %q", basaltDir, created.Preview.WorkingDir)
	}

	prevRec := doJSONReq(t, h, http.MethodPost, "/api/configs/preview", map[string]any{
		"id":       "qwen3-basalt",
		"raw_yaml": created.Config.RawYAML,
	})
	if prevRec.Code != http.StatusOK {
		t.Fatalf("POST /api/configs/preview status=%d body=%s", prevRec.Code, prevRec.Body.String())
	}

	schemaRec := doJSONReq(t, h, http.MethodGet, "/api/runtime/schema?engine=basalt", nil)
	if schemaRec.Code != http.StatusOK {
		t.Fatalf("GET /api/runtime/schema?engine=basalt status=%d", schemaRec.Code)
	}
	var schema config.RuntimeSchema
	if err := json.Unmarshal(schemaRec.Body.Bytes(), &schema); err != nil {
		t.Fatal(err)
	}
	if schema.Engine != config.EngineBasalt {
		t.Fatalf("expected basalt schema engine, got %q", schema.Engine)
	}
	if schema.EnumDocs["gpu-mode"]["peer"] == "" {
		t.Fatalf("expected basalt enum_docs populated even before binary install, got %+v", schema.EnumDocs)
	}
}

func TestAPIRuntimesAndTemplateAutoFill(t *testing.T) {
	srv, base, _ := newTestServer(t)
	srv.SetGPUNamesFunc(func() []string { return []string{"NVIDIA GeForce RTX 5090"} })

	runtimesDir := filepath.Join(base, "runtimes")
	rtFolder := filepath.Join(runtimesDir, "llama-b13355-win-cuda-12.4-x64")
	if err := os.MkdirAll(rtFolder, 0o755); err != nil {
		t.Fatal(err)
	}
	adapter, _ := config.ResolveEngine(config.EngineLlamaCpp)
	if err := os.WriteFile(filepath.Join(rtFolder, adapter.DefaultBinary()), []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(rtFolder, ".llamawatcher-runtime.json"),
		[]byte(`{"engine":"llama.cpp","tag":"b13355","backend":"cuda","cuda_version":"12.4"}`), 0o644); err != nil {
		t.Fatal(err)
	}

	rm := runtimes.NewManager(func() string { return runtimesDir })
	srv.SetRuntimeManager(rm)
	h := srv.Handler()

	// GET /api/runtimes lists our installed runtime.
	rtRec := doJSONReq(t, h, http.MethodGet, "/api/runtimes", nil)
	if rtRec.Code != http.StatusOK {
		t.Fatalf("GET /api/runtimes status=%d body=%s", rtRec.Code, rtRec.Body.String())
	}
	var rtResp struct {
		Installed []runtimes.InstalledRuntime `json:"installed"`
	}
	if err := json.Unmarshal(rtRec.Body.Bytes(), &rtResp); err != nil {
		t.Fatal(err)
	}
	if len(rtResp.Installed) != 1 || rtResp.Installed[0].ID != "llama-b13355-win-cuda-12.4-x64" {
		t.Fatalf("unexpected installed runtimes: %+v", rtResp.Installed)
	}

	// POST /api/configs auto-populates runtime_dir with the installed runtime.
	createRec := doJSONReq(t, h, http.MethodPost, "/api/configs", map[string]any{
		"engine":      "llama.cpp",
		"template_id": "gemma",
		"name":        "Auto Runtime Gemma",
		"id":          "auto-rt-gemma",
	})
	if createRec.Code != http.StatusCreated {
		t.Fatalf("POST /api/configs status=%d body=%s", createRec.Code, createRec.Body.String())
	}
	var view ConfigView
	if err := json.Unmarshal(createRec.Body.Bytes(), &view); err != nil {
		t.Fatal(err)
	}
	if view.Config.RuntimeDir != rtFolder {
		t.Fatalf("expected auto-filled RuntimeDir=%q, got %q", rtFolder, view.Config.RuntimeDir)
	}
	if view.Preview.WorkingDir != rtFolder {
		t.Fatalf("expected Preview.WorkingDir=%q, got %q", rtFolder, view.Preview.WorkingDir)
	}

	// DELETE /api/runtimes/{id} removes the runtime folder.
	delRec := doJSONReq(t, h, http.MethodDelete, "/api/runtimes/llama-b13355-win-cuda-12.4-x64", nil)
	if delRec.Code != http.StatusOK {
		t.Fatalf("DELETE /api/runtimes status=%d body=%s", delRec.Code, delRec.Body.String())
	}
	if _, err := os.Stat(rtFolder); !os.IsNotExist(err) {
		t.Fatalf("expected runtime folder deleted, stat err=%v", err)
	}

	// Basalt installed inside EngineRuntimeDirs["basalt"] auto-fills runtime_dir on Basalt config creation.
	basaltBase := filepath.Join(runtimesDir, "basalt")
	basaltFolder := filepath.Join(basaltBase, "basalt-v0.8.0-windows-x64")
	if err := os.MkdirAll(basaltFolder, 0o755); err != nil {
		t.Fatal(err)
	}
	basaltAdapter, _ := config.ResolveEngine(config.EngineBasalt)
	if err := os.WriteFile(filepath.Join(basaltFolder, basaltAdapter.DefaultBinary()), []byte("basalt"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(basaltFolder, ".llamawatcher-runtime.json"),
		[]byte(`{"engine":"basalt","tag":"v0.8.0","backend":"blackwell"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	rm.SetEngineRuntimesDirFunc(func(eng string) string {
		if eng == config.EngineBasalt {
			return basaltBase
		}
		return runtimesDir
	})
	basaltCreateRec := doJSONReq(t, h, http.MethodPost, "/api/configs", map[string]any{
		"engine":      "basalt",
		"template_id": "basalt-moe",
		"name":        "Auto Basalt Qwen4",
		"id":          "auto-basalt-qwen4",
	})
	if basaltCreateRec.Code != http.StatusCreated {
		t.Fatalf("POST /api/configs (basalt) status=%d body=%s", basaltCreateRec.Code, basaltCreateRec.Body.String())
	}
	var basaltView ConfigView
	if err := json.Unmarshal(basaltCreateRec.Body.Bytes(), &basaltView); err != nil {
		t.Fatal(err)
	}
	if basaltView.Config.RuntimeDir != basaltFolder {
		t.Fatalf("expected auto-filled Basalt RuntimeDir=%q, got %q", basaltFolder, basaltView.Config.RuntimeDir)
	}
}

type stubPowerExec struct{}

func (stubPowerExec) RequestGracefulClose(_ context.Context) (int, error) { return 1, nil }
func (stubPowerExec) CountOpenApps(_ context.Context) int                  { return 1 }
func (stubPowerExec) ExecutePower(_ context.Context, _ string, _ bool) error {
	return nil
}
func (stubPowerExec) AbortOS(_ context.Context) error { return nil }

func TestAPIPowerEndpoints(t *testing.T) {
	srv, _, _ := newTestServer(t)
	pm := power.NewManager(nil)
	pm.SetExecutor(stubPowerExec{})
	pm.SetTimings(500*time.Millisecond, 50*time.Millisecond)
	srv.SetPowerManager(pm)
	h := srv.Handler()

	// Initial idle state.
	getRec := doJSONReq(t, h, http.MethodGet, "/api/system/power", nil)
	if getRec.Code != http.StatusOK {
		t.Fatalf("GET /api/system/power status=%d", getRec.Code)
	}
	var st power.PowerStatus
	if err := json.Unmarshal(getRec.Body.Bytes(), &st); err != nil {
		t.Fatal(err)
	}
	if st.State != "idle" {
		t.Fatalf("expected idle state, got %+v", st)
	}

	// Reject invalid action.
	badRec := doJSONReq(t, h, http.MethodPost, "/api/system/power", map[string]any{"action": "hibernate"})
	if badRec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for invalid action, got %d", badRec.Code)
	}

	// Trigger restart (mocked executor).
	trigRec := doJSONReq(t, h, http.MethodPost, "/api/system/power", map[string]any{"action": "restart", "timeout_sec": 60})
	if trigRec.Code != http.StatusAccepted {
		t.Fatalf("POST /api/system/power status=%d body=%s", trigRec.Code, trigRec.Body.String())
	}
	if err := json.Unmarshal(trigRec.Body.Bytes(), &st); err != nil {
		t.Fatal(err)
	}
	if st.State != "pending" || st.Action != "restart" {
		t.Fatalf("expected pending restart, got %+v", st)
	}

	// Duplicate trigger returns 409 Conflict.
	dupRec := doJSONReq(t, h, http.MethodPost, "/api/system/power", map[string]any{"action": "shutdown"})
	if dupRec.Code != http.StatusConflict {
		t.Fatalf("expected 409 conflict while pending, got %d", dupRec.Code)
	}

	// Cancel returns 200 cancelled.
	cancRec := doJSONReq(t, h, http.MethodPost, "/api/system/power/cancel", nil)
	if cancRec.Code != http.StatusOK {
		t.Fatalf("POST /api/system/power/cancel status=%d body=%s", cancRec.Code, cancRec.Body.String())
	}
	if err := json.Unmarshal(cancRec.Body.Bytes(), &st); err != nil {
		t.Fatal(err)
	}
	if st.State != "cancelled" {
		t.Fatalf("expected cancelled state, got %+v", st)
	}
}

func TestAPIModelsAndCreateConfig(t *testing.T) {
	srv, base, _ := newTestServer(t)
	modelsDir := filepath.Join(base, "models")
	if err := os.MkdirAll(filepath.Join(modelsDir, "org__demo"), 0o755); err != nil {
		t.Fatal(err)
	}
	modelPath := filepath.Join(modelsDir, "org__demo", "qwen4-35b-Q4_K_M.gguf")
	mmprojPath := filepath.Join(modelsDir, "org__demo", "mmproj-BF16.gguf")
	if err := os.WriteFile(modelPath, []byte("gguf"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(mmprojPath, []byte("mmproj"), 0o644); err != nil {
		t.Fatal(err)
	}

	mm := models.NewManager(func() string { return modelsDir })
	srv.SetModelManager(mm)
	h := srv.Handler()

	rec := doJSONReq(t, h, http.MethodGet, "/api/models", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /api/models status=%d body=%s", rec.Code, rec.Body.String())
	}
	var listResp struct {
		Local []models.LocalModel `json:"local"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &listResp); err != nil {
		t.Fatal(err)
	}
	if len(listResp.Local) != 1 || listResp.Local[0].PairedMMProj != mmprojPath {
		t.Fatalf("unexpected local models: %+v", listResp.Local)
	}

	cfgRec := doJSONReq(t, h, http.MethodPost, "/api/models/create-config", map[string]any{
		"model_path":  modelPath,
		"mmproj_path": mmprojPath,
		"engine":      "llama.cpp",
		"id":          "hf-qwen4",
	})
	if cfgRec.Code != http.StatusCreated {
		t.Fatalf("POST /api/models/create-config status=%d body=%s", cfgRec.Code, cfgRec.Body.String())
	}
	var view ConfigView
	if err := json.Unmarshal(cfgRec.Body.Bytes(), &view); err != nil {
		t.Fatal(err)
	}
	if view.Config.Model != modelPath || view.Config.MMProj != mmprojPath {
		t.Fatalf("expected model and mmproj populated, got %+v", view.Config)
	}
}

func TestAPIAgentContextAndApplyTest(t *testing.T) {
	srv, base, _ := newTestServer(t)
	cfgYAML := "name: Opt Target\nhost: 127.0.0.1\nport: 8089\nmodel: test.gguf\nargs:\n  ctx-size: 8192\n"
	if err := os.WriteFile(filepath.Join(base, "configs", "opt-target.yaml"), []byte(cfgYAML), 0o644); err != nil {
		t.Fatal(err)
	}
	srv.SetGPUNamesFunc(func() []string { return []string{"NVIDIA GeForce RTX 5090"} })
	h := srv.Handler()

	ctxRec := doJSONReq(t, h, http.MethodGet, "/api/configs/opt-target/agent-context", nil)
	if ctxRec.Code != http.StatusOK {
		t.Fatalf("GET /api/configs/opt-target/agent-context status=%d body=%s", ctxRec.Code, ctxRec.Body.String())
	}
	var ctxResp struct {
		ConfigID string `json:"config_id"`
		Engine   string `json:"engine"`
		Prompt   string `json:"prompt"`
	}
	if err := json.Unmarshal(ctxRec.Body.Bytes(), &ctxResp); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(ctxResp.Prompt, "ctx-size: 8192") || !strings.Contains(ctxResp.Prompt, "NVIDIA GeForce RTX 5090") {
		t.Fatalf("expected config and hardware details in prompt:\n%s", ctxResp.Prompt)
	}

	fenced := "```yaml\nname: Opt Target Tuned\nhost: 127.0.0.1\nport: 8089\nmodel: test.gguf\nargs:\n  ctx-size: 16384\n```"
	applyRec := doJSONReq(t, h, http.MethodPost, "/api/configs/opt-target/apply-and-test", map[string]any{
		"raw_yaml": fenced,
		"restart":  false,
		"suite_id": "",
	})
	if applyRec.Code != http.StatusOK {
		t.Fatalf("POST apply-and-test status=%d body=%s", applyRec.Code, applyRec.Body.String())
	}
	var applyResp ConfigView
	if err := json.Unmarshal(applyRec.Body.Bytes(), &applyResp); err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(applyResp.Config.Args["ctx-size"]) != "16384" || applyResp.Config.Name != "Opt Target Tuned" {
		t.Fatalf("expected updated config args, got %+v", applyResp.Config)
	}
}

func TestAPICustomSuiteCRUDAndWarnings(t *testing.T) {
	srv, base, _ := newTestServer(t)
	suitesDir := filepath.Join(base, "suites")
	if err := os.MkdirAll(suitesDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(suitesDir, "broken.yaml"), []byte("tasks: []\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	_ = srv.bench.ReloadSuites()
	h := srv.Handler()

	rec := doJSONReq(t, h, http.MethodGet, "/api/bench/suites", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /api/bench/suites status=%d body=%s", rec.Code, rec.Body.String())
	}
	var resp struct {
		Warnings []bench.SuiteWarning `json:"warnings"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if len(resp.Warnings) != 1 || resp.Warnings[0].File != "broken.yaml" {
		t.Fatalf("expected broken.yaml warning, got %+v", resp.Warnings)
	}

	validYAML := "id: api-custom\nname: API Custom\ntasks:\n  - id: t1\n    prompt: Say ok\n"
	createRec := doJSONReq(t, h, http.MethodPost, "/api/bench/suites", map[string]any{
		"id":       "api-custom",
		"raw_yaml": validYAML,
	})
	if createRec.Code != http.StatusCreated {
		t.Fatalf("POST /api/bench/suites status=%d body=%s", createRec.Code, createRec.Body.String())
	}

	delRec := doJSONReq(t, h, http.MethodDelete, "/api/bench/suites/broken", nil)
	if delRec.Code != http.StatusOK {
		t.Fatalf("DELETE /api/bench/suites/broken status=%d body=%s", delRec.Code, delRec.Body.String())
	}
}

func TestAPIOnboardingLifecycle(t *testing.T) {
	srv, _, _ := newTestServer(t)
	h := srv.Handler()

	rec := doJSONReq(t, h, http.MethodGet, "/api/onboarding/status", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /api/onboarding/status status=%d body=%s", rec.Code, rec.Body.String())
	}
	var st struct {
		Completed    bool `json:"completed"`
		HasConfigs   bool `json:"has_configs"`
		StarterModel struct {
			Repo string `json:"repo"`
		} `json:"starter_model"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &st); err != nil {
		t.Fatal(err)
	}
	if st.Completed || st.HasConfigs || st.StarterModel.Repo == "" {
		t.Fatalf("unexpected initial onboarding status: %+v", st)
	}

	compRec := doJSONReq(t, h, http.MethodPost, "/api/onboarding/complete", nil)
	if compRec.Code != http.StatusOK {
		t.Fatalf("POST /api/onboarding/complete status=%d", compRec.Code)
	}
	if err := json.Unmarshal(doJSONReq(t, h, http.MethodGet, "/api/onboarding/status", nil).Body.Bytes(), &st); err != nil {
		t.Fatal(err)
	}
	if !st.Completed {
		t.Fatal("expected onboarding completed=true")
	}

	resetRec := doJSONReq(t, h, http.MethodPost, "/api/onboarding/reset", nil)
	if resetRec.Code != http.StatusOK {
		t.Fatalf("POST /api/onboarding/reset status=%d", resetRec.Code)
	}
	if err := json.Unmarshal(doJSONReq(t, h, http.MethodGet, "/api/onboarding/status", nil).Body.Bytes(), &st); err != nil {
		t.Fatal(err)
	}
	if st.Completed {
		t.Fatal("expected onboarding completed=false after reset")
	}
}

func TestAPICrashForensicsAndWebhook(t *testing.T) {
	srv, base, _ := newTestServer(t)
	cs := forensics.NewStore(filepath.Join(base, "data", "crashes.jsonl"))
	if _, err := cs.Record(forensics.CrashRecord{
		EventType: "crash",
		ConfigID:  "demo-cfg",
		Category:  "cuda_oom",
		Summary:   "Out of VRAM",
		ExitCode:  139,
	}); err != nil {
		t.Fatal(err)
	}
	srv.SetForensicsStore(cs)
	h := srv.Handler()

	rec := doJSONReq(t, h, http.MethodGet, "/api/crashes", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /api/crashes status=%d", rec.Code)
	}
	var listResp struct {
		Crashes []forensics.CrashRecord `json:"crashes"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &listResp); err != nil {
		t.Fatal(err)
	}
	if len(listResp.Crashes) != 1 || listResp.Crashes[0].Category != "cuda_oom" {
		t.Fatalf("unexpected crash list: %+v", listResp.Crashes)
	}

	var gotWebhook bool
	whSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotWebhook = true
		w.WriteHeader(http.StatusOK)
	}))
	defer whSrv.Close()

	whRec := doJSONReq(t, h, http.MethodPost, "/api/settings/test-webhook", map[string]any{"webhook_url": whSrv.URL})
	if whRec.Code != http.StatusOK || !gotWebhook {
		t.Fatalf("POST /api/settings/test-webhook status=%d gotWebhook=%v body=%s", whRec.Code, gotWebhook, whRec.Body.String())
	}

	clrRec := doJSONReq(t, h, http.MethodPost, "/api/crashes/clear", nil)
	if clrRec.Code != http.StatusOK || len(cs.List()) != 0 {
		t.Fatalf("POST /api/crashes/clear failed status=%d len=%d", clrRec.Code, len(cs.List()))
	}
}

func TestAPIRouterConfigAndV1Models(t *testing.T) {
	srv, _, _ := newTestServer(t)
	if srv.Router() != nil {
		defer srv.Router().Close()
	}
	h := srv.Handler()

	putRec := doJSONReq(t, h, http.MethodPut, "/api/router", map[string]any{
		"enabled":         true,
		"idle_unload_sec": 120,
		"routes":          map[string]string{"fast": "gemma-4-e2b"},
	})
	if putRec.Code != http.StatusOK {
		t.Fatalf("PUT /api/router status=%d body=%s", putRec.Code, putRec.Body.String())
	}

	iniRec := doJSONReq(t, h, http.MethodPost, "/api/router/import-ini", map[string]any{
		"raw_ini": "[deep-coder]\nconfig = qwen4-35b-a3b\n",
	})
	if iniRec.Code != http.StatusOK {
		t.Fatalf("POST /api/router/import-ini status=%d body=%s", iniRec.Code, iniRec.Body.String())
	}

	v1Rec := doJSONReq(t, h, http.MethodGet, "/v1/models", nil)
	if v1Rec.Code != http.StatusOK || !strings.Contains(v1Rec.Body.String(), "deep-coder") || !strings.Contains(v1Rec.Body.String(), "fast") {
		t.Fatalf("GET /v1/models unexpected status=%d body=%s", v1Rec.Code, v1Rec.Body.String())
	}
}

func TestAPISecretsAndAgentContextRedaction(t *testing.T) {
	srv, _, configsDir := newTestServer(t)
	if srv.Router() != nil {
		defer srv.Router().Close()
	}
	ss, err := secrets.NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	srv.SetSecretStore(ss)
	h := srv.Handler()

	genRec := doJSONReq(t, h, http.MethodPost, "/api/secrets/engine_api_key/generate", nil)
	if genRec.Code != http.StatusOK {
		t.Fatalf("POST generate engine key status=%d body=%s", genRec.Code, genRec.Body.String())
	}
	var genResp struct {
		Value string `json:"value"`
	}
	_ = json.Unmarshal(genRec.Body.Bytes(), &genResp)
	if !strings.HasPrefix(genResp.Value, "lw_sk_") {
		t.Fatalf("expected lw_sk_ key, got %q", genResp.Value)
	}

	putRec := doJSONReq(t, h, http.MethodPut, "/api/secrets/hf_token", map[string]string{"value": "hf_abc123"})
	if putRec.Code != http.StatusOK {
		t.Fatalf("PUT secret status=%d body=%s", putRec.Code, putRec.Body.String())
	}
	listRec := doJSONReq(t, h, http.MethodGet, "/api/secrets", nil)
	if listRec.Code != http.StatusOK || strings.Contains(listRec.Body.String(), "hf_abc123") || !strings.Contains(listRec.Body.String(), "hf_token") {
		t.Fatalf("GET /api/secrets leaked or missed name: status=%d body=%s", listRec.Code, listRec.Body.String())
	}
	revRec := doJSONReq(t, h, http.MethodGet, "/api/secrets/hf_token/reveal", nil)
	if revRec.Code != http.StatusOK || !strings.Contains(revRec.Body.String(), "hf_abc123") {
		t.Fatalf("GET reveal failed: status=%d body=%s", revRec.Code, revRec.Body.String())
	}

	// Create config with inline credential and verify preview warning + agent-context redaction.
	unsafeYAML := "name: Secret Leak Test\nmodel: test.gguf\nenv:\n  HF_TOKEN: hf_secret_inline\nargs:\n  api-key: sk-inline-plain\n"
	if _, err := config.SaveRunConfigYAML(configsDir, "leak-test", unsafeYAML); err != nil {
		t.Fatal(err)
	}
	cfgsRec := doJSONReq(t, h, http.MethodGet, "/api/configs", nil)
	if cfgsRec.Code != http.StatusOK || !strings.Contains(cfgsRec.Body.String(), "Inline credential detected") {
		t.Fatalf("expected inline credential warning in /api/configs, got status=%d body=%s", cfgsRec.Code, cfgsRec.Body.String())
	}
	ctxRec := doJSONReq(t, h, http.MethodGet, "/api/configs/leak-test/agent-context", nil)
	if ctxRec.Code != http.StatusOK {
		t.Fatalf("GET agent-context status=%d body=%s", ctxRec.Code, ctxRec.Body.String())
	}
	if strings.Contains(ctxRec.Body.String(), "hf_secret_inline") || strings.Contains(ctxRec.Body.String(), "sk-inline-plain") {
		t.Fatalf("expected inline secrets redacted in agent-context, got %s", ctxRec.Body.String())
	}
}

func TestRemoteRolesApprovalAndLLMsTxt(t *testing.T) {
	srv, base, configsDir := newTestServer(t)
	if srv.Router() != nil {
		defer srv.Router().Close()
	}
	authMgr, err := auth.NewManager(filepath.Join(base, "data"))
	if err != nil {
		t.Fatal(err)
	}
	h := authMgr.Middleware(srv.Handler())

	// Bootstrap admin session via loopback setup.
	setupReq := httptest.NewRequest(http.MethodPost, "/api/auth/setup", strings.NewReader(`{"username":"admin","password":"StrongAdminPassword123"}`))
	setupReq.RemoteAddr = "127.0.0.1:4000"
	setupRec := httptest.NewRecorder()
	h.ServeHTTP(setupRec, setupReq)
	if setupRec.Code != http.StatusOK {
		t.Fatalf("setup failed: %d %s", setupRec.Code, setupRec.Body.String())
	}
	adminCookie := setupRec.Result().Cookies()[0]

	// Create approved and unapproved configs.
	if _, err := config.SaveRunConfigYAML(configsDir, "approved-cfg", "name: Approved Model\nmodel: a.gguf\nallow_remote_run: true\nenv:\n  HF_TOKEN: hf_super_secret\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := config.SaveRunConfigYAML(configsDir, "private-cfg", "name: Private Model\nmodel: b.gguf\n"); err != nil {
		t.Fatal(err)
	}

	obsTok, _, err := authMgr.CreateToken("obs", auth.RoleObserver, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	runNoBenchTok, _, err := authMgr.CreateToken("runner-nobench", auth.RoleRunner, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	runBenchTok, _, err := authMgr.CreateToken("runner-bench", auth.RoleRunner, true, 0)
	if err != nil {
		t.Fatal(err)
	}

	doAuthReq := func(method, target, tok string, cookie *http.Cookie, body string) *httptest.ResponseRecorder {
		var rBody *strings.Reader
		if body != "" {
			rBody = strings.NewReader(body)
		} else {
			rBody = strings.NewReader("")
		}
		req := httptest.NewRequest(method, target, rBody)
		if body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		if tok != "" {
			req.Header.Set("Authorization", "Bearer "+tok)
		}
		if cookie != nil {
			req.AddCookie(cookie)
		}
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		return rec
	}

	// 1. Observer can read /llms.txt, /api/agent/env, and /api/configs (with inline secrets redacted).
	llmsRec := doAuthReq(http.MethodGet, "/llms.txt", obsTok, nil, "")
	if llmsRec.Code != http.StatusOK || !strings.Contains(llmsRec.Body.String(), "approved-cfg") || !strings.Contains(llmsRec.Body.String(), "[needs admin approval]") {
		t.Fatalf("unexpected /llms.txt response: code=%d body=%s", llmsRec.Code, llmsRec.Body.String())
	}
	envRec := doAuthReq(http.MethodGet, "/api/agent/env", obsTok, nil, "")
	if envRec.Code != http.StatusOK || !strings.Contains(envRec.Body.String(), `"role":"observer"`) {
		t.Fatalf("unexpected /api/agent/env for observer: code=%d body=%s", envRec.Code, envRec.Body.String())
	}
	cfgsRec := doAuthReq(http.MethodGet, "/api/configs", obsTok, nil, "")
	if cfgsRec.Code != http.StatusOK || !strings.Contains(cfgsRec.Body.String(), "private-cfg") || strings.Contains(cfgsRec.Body.String(), "hf_super_secret") {
		t.Fatalf("observer /api/configs should see all configs with secrets redacted: code=%d body=%s", cfgsRec.Code, cfgsRec.Body.String())
	}
	// Observer cannot start or mutate anything.
	for _, tc := range []struct{ method, path, body string }{
		{http.MethodPost, "/api/runner/start", `{"id":"approved-cfg"}`},
		{http.MethodPut, "/api/configs/approved-cfg", `{"raw_yaml":"name: hack"}`},
		{http.MethodGet, "/api/secrets", ""},
		{http.MethodPost, "/api/system/power", `{"action":"shutdown"}`},
	} {
		rec := doAuthReq(tc.method, tc.path, obsTok, nil, tc.body)
		if rec.Code != http.StatusForbidden {
			t.Fatalf("observer %s %s expected 403, got %d (%s)", tc.method, tc.path, rec.Code, rec.Body.String())
		}
	}

	// 2. Runner gets 403 approval_required on private-cfg, 403 insufficient_role on config writes/settings/secrets.
	privStart := doAuthReq(http.MethodPost, "/api/runner/start", runNoBenchTok, nil, `{"id":"private-cfg"}`)
	if privStart.Code != http.StatusForbidden || !strings.Contains(privStart.Body.String(), "approval_required") {
		t.Fatalf("expected 403 approval_required for private-cfg, got %d %s", privStart.Code, privStart.Body.String())
	}
	for _, tc := range []struct{ method, path, body string }{
		{http.MethodPut, "/api/configs/approved-cfg", `{"raw_yaml":"name: hack"}`},
		{http.MethodPost, "/api/configs/private-cfg/remote-approval", `{"allow_remote_run":true}`},
		{http.MethodPut, "/api/settings", `{}`},
		{http.MethodPost, "/api/secrets/engine_api_key/generate", ""},
		{http.MethodPost, "/api/models/download", `{}`},
		{http.MethodPost, "/api/bench/run", `{"suite_id":"smoke"}`}, // runNoBenchTok has allow_bench=false
	} {
		rec := doAuthReq(tc.method, tc.path, runNoBenchTok, nil, tc.body)
		if rec.Code != http.StatusForbidden {
			t.Fatalf("runner(nobench) %s %s expected 403, got %d (%s)", tc.method, tc.path, rec.Code, rec.Body.String())
		}
	}

	// Runner with allow_bench=true passes role gate on /api/bench/run (reaches 400 no active healthy config).
	benchRec := doAuthReq(http.MethodPost, "/api/bench/run", runBenchTok, nil, `{"suite_id":"smoke"}`)
	if benchRec.Code != http.StatusBadRequest {
		t.Fatalf("runner(bench) /api/bench/run expected 400 (no healthy config), got %d %s", benchRec.Code, benchRec.Body.String())
	}

	// Runner passes approval gate for approved-cfg (reaches launch check 400 instead of 403).
	appStart := doAuthReq(http.MethodPost, "/api/runner/start", runBenchTok, nil, `{"id":"approved-cfg"}`)
	if appStart.Code == http.StatusForbidden {
		t.Fatalf("expected approved-cfg to pass remote approval gate, got 403: %s", appStart.Body.String())
	}

	// Admin cookie flips approval on private-cfg -> runner now passes approval gate too.
	approveRec := doAuthReq(http.MethodPost, "/api/configs/private-cfg/remote-approval", "", adminCookie, `{"allow_remote_run":true}`)
	if approveRec.Code != http.StatusOK || !strings.Contains(approveRec.Body.String(), `"allow_remote_run":true`) {
		t.Fatalf("admin remote-approval failed: %d %s", approveRec.Code, approveRec.Body.String())
	}
	nowAppStart := doAuthReq(http.MethodPost, "/api/runner/start", runBenchTok, nil, `{"id":"private-cfg"}`)
	if nowAppStart.Code == http.StatusForbidden {
		t.Fatalf("expected newly approved private-cfg to pass approval gate, got 403: %s", nowAppStart.Body.String())
	}
}

func TestListConfigsIncludesUpdatedLastRunAndBestPerf(t *testing.T) {
	base := t.TempDir()
	configsDir := filepath.Join(base, "configs")
	if err := os.MkdirAll(configsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := config.SaveRunConfigYAML(configsDir, "alpha", "name: Alpha\nmodel: a.gguf\nport: 8081\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := config.SaveRunConfigYAML(configsDir, "beta", "name: Beta\nmodel: b.gguf\nport: 8082\n"); err != nil {
		t.Fatal(err)
	}

	histPath := filepath.Join(base, "history.jsonl")
	smokeRec, _ := json.Marshal(bench.RunRecord{
		RunID:         "run-smoke",
		StartedAt:     time.Date(2026, 12, 17, 9, 0, 0, 0, time.UTC),
		CompletedAt:   time.Date(2026, 12, 17, 9, 0, 5, 0, time.UTC),
		Status:        "completed",
		SuiteID:       "smoke-fast",
		SuiteName:     "Smoke Test (Fast)",
		SuiteCategory: "smoke",
		ConfigID:      "alpha",
		Summary: bench.ScoreSummary{
			Intelligence: 100,
			SpeedScore:   100,
			ValueScore:   99.9,
			AvgGenTPS:    700,
		},
	})
	fullRec, _ := json.Marshal(bench.RunRecord{
		RunID:       "run-full",
		StartedAt:   time.Date(2026, 12, 17, 10, 0, 0, 0, time.UTC),
		CompletedAt: time.Date(2026, 12, 17, 10, 0, 15, 0, time.UTC),
		Status:      "completed",
		SuiteID:     "all",
		SuiteName:   "Full Benchmark Suite",
		ConfigID:    "alpha",
		Summary: bench.ScoreSummary{
			Intelligence: 100,
			SpeedScore:   95,
			ValueScore:   96.5,
			AvgGenTPS:    680,
		},
	})
	if err := os.WriteFile(histPath, []byte(string(smokeRec)+"\n"+string(fullRec)+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	store := settings.NewStore(base)
	_, _ = store.Update(func(st *settings.Settings) { st.ConfigsDir = configsDir })
	stateStore := autostart.NewStateStore(base)
	if err := stateStore.MarkStarted("beta"); err != nil {
		t.Fatal(err)
	}

	appCfg := config.DefaultAppConfig()
	mgr := runner.NewManager(appCfg, nil)
	benchMgr := bench.NewManager(histPath, filepath.Join(base, "suites"))
	srv := NewServer(configsDir, appCfg, mgr, benchMgr, store)
	srv.SetStateStore(stateStore)

	rec := doJSONReq(t, srv.Handler(), http.MethodGet, "/api/configs", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /api/configs status=%d body=%s", rec.Code, rec.Body.String())
	}
	var payload struct {
		Configs []ConfigView `json:"configs"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("unmarshal response: %v", err)
	}
	byID := map[string]ConfigView{}
	for _, v := range payload.Configs {
		byID[v.Config.ID] = v
	}

	alpha := byID["alpha"]
	if alpha.Config.UpdatedAt.IsZero() {
		t.Fatal("expected alpha UpdatedAt to be non-zero")
	}
	if alpha.LastRunAt == nil || !alpha.LastRunAt.Equal(time.Date(2026, 12, 17, 10, 0, 15, 0, time.UTC)) {
		t.Fatalf("expected alpha LastRunAt from latest bench run, got %v", alpha.LastRunAt)
	}
	if alpha.BestPerf == nil || !alpha.BestPerf.IsFullSuite || alpha.BestPerf.SuiteID != "all" || alpha.BestPerf.ValueScore != 96.5 {
		t.Fatalf("expected full suite to outrank smoke suite for alpha BestPerf, got %+v", alpha.BestPerf)
	}

	beta := byID["beta"]
	if beta.LastRunAt == nil || beta.LastRunAt.IsZero() {
		t.Fatalf("expected beta LastRunAt populated from stateStore, got %v", beta.LastRunAt)
	}
	if beta.BestPerf != nil {
		t.Fatalf("expected beta BestPerf nil when unbenchmarked, got %+v", beta.BestPerf)
	}
}

func TestStrataEngineEndpointsAndCreateConfigFromModel(t *testing.T) {
	base := t.TempDir()
	configsDir := filepath.Join(base, "configs")
	modelsDir := filepath.Join(base, "models")
	_ = os.MkdirAll(configsDir, 0o755)
	_ = os.MkdirAll(modelsDir, 0o755)
	strataPack := filepath.Join(modelsDir, "Qwen4-35B-A3B-Compact.strata")
	if err := os.WriteFile(strataPack, []byte("strata-pack"), 0o644); err != nil {
		t.Fatal(err)
	}

	store := settings.NewStore(base)
	_, _ = store.Update(func(st *settings.Settings) {
		st.ConfigsDir = configsDir
		st.ModelsDir = modelsDir
	})
	appCfg := config.DefaultAppConfig()
	mgr := runner.NewManager(appCfg, nil)
	srv := NewServer(configsDir, appCfg, mgr, nil, store)

	// 1. /api/engines includes strata.
	engRec := doJSONReq(t, srv.Handler(), http.MethodGet, "/api/engines", nil)
	if engRec.Code != http.StatusOK || !strings.Contains(engRec.Body.String(), `"id":"strata"`) {
		t.Fatalf("expected strata in /api/engines, got %d %s", engRec.Code, engRec.Body.String())
	}

	// 2. /api/configs/templates?engine=strata lists strata templates.
	tplRec := doJSONReq(t, srv.Handler(), http.MethodGet, "/api/configs/templates?engine=strata", nil)
	if tplRec.Code != http.StatusOK || !strings.Contains(tplRec.Body.String(), `"strata-moe"`) {
		t.Fatalf("expected strata-moe template, got %d %s", tplRec.Code, tplRec.Body.String())
	}

	// 3. /api/models/create-config auto-detects .strata -> strata engine & strata-qwen4 template.
	mkRec := doJSONReq(t, srv.Handler(), http.MethodPost, "/api/models/create-config", map[string]any{
		"model_path": strataPack,
	})
	if mkRec.Code != http.StatusCreated {
		t.Fatalf("create-config(.strata) status=%d body=%s", mkRec.Code, mkRec.Body.String())
	}
	var view ConfigView
	if err := json.Unmarshal(mkRec.Body.Bytes(), &view); err != nil {
		t.Fatalf("unmarshal ConfigView: %v", err)
	}
	if view.Config.Engine != config.EngineStrata {
		t.Fatalf("expected engine=strata, got %q", view.Config.Engine)
	}
	if view.Config.Model != strataPack {
		t.Fatalf("expected model=%q, got %q", strataPack, view.Config.Model)
	}
}

func TestHardwareProfileEndpointAndPresets(t *testing.T) {
	base := t.TempDir()
	configsDir := filepath.Join(base, "configs")
	_ = os.MkdirAll(configsDir, 0o755)
	store := settings.NewStore(base)
	appCfg := config.DefaultAppConfig()
	mgr := runner.NewManager(appCfg, nil)
	srv := NewServer(configsDir, appCfg, mgr, nil, store)

	rec := doJSONReq(t, srv.Handler(), http.MethodGet, "/api/hardware/profile?preset=win-16gb-64ram", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /api/hardware/profile status=%d body=%s", rec.Code, rec.Body.String())
	}
	body := rec.Body.String()
	for _, want := range []string{`"vram_tier":"16gb"`, `"ram_band":"64GB"`, `"recommended_engine":"strata"`, `"simulated":true`, `"presets":[`} {
		if !strings.Contains(body, want) {
			t.Fatalf("hardware profile response missing %s: %s", want, body)
		}
	}

	rec5090 := doJSONReq(t, srv.Handler(), http.MethodGet, "/api/hardware/profile?preset=win-32gb-5090", nil)
	if rec5090.Code != http.StatusOK || !strings.Contains(rec5090.Body.String(), `"recommended_engine":"basalt"`) {
		t.Fatalf("expected basalt recommendation for 5090 preset, got %d %s", rec5090.Code, rec5090.Body.String())
	}
}

func TestRecommendationsEndpointAndCreateConfig(t *testing.T) {
	base := t.TempDir()
	configsDir := filepath.Join(base, "configs")
	_ = os.MkdirAll(configsDir, 0o755)
	store := settings.NewStore(base)
	appCfg := config.DefaultAppConfig()
	mgr := runner.NewManager(appCfg, nil)
	srv := NewServer(configsDir, appCfg, mgr, nil, store)

	// 1. 16 GB Windows gaming preset on llama.cpp exposes recommendations + 32K high-intelligence alternate.
	rec16 := doJSONReq(t, srv.Handler(), http.MethodGet, "/api/recommendations?preset=win-16gb-32ram&engine=llama.cpp", nil)
	if rec16.Code != http.StatusOK {
		t.Fatalf("GET /api/recommendations status=%d body=%s", rec16.Code, rec16.Body.String())
	}
	body16 := rec16.Body.String()
	for _, want := range []string{`"recommendations":[`, `"short_context_alternate"`, `"high_intelligence_32k"`, `"installed_engines"`, `"presets":[`} {
		if !strings.Contains(body16, want) {
			t.Fatalf("expected %s in 16GB recommendations response: %s", want, body16)
		}
	}

	// 2. 32 GB RTX 5090 Basalt returns verified speed_tier (xfast) and creates a valid hardware-tuned YAML config.
	rec5090 := doJSONReq(t, srv.Handler(), http.MethodGet, "/api/recommendations?preset=win-32gb-5090&engine=basalt", nil)
	if rec5090.Code != http.StatusOK || !strings.Contains(rec5090.Body.String(), `"xfast"`) {
		t.Fatalf("expected xfast verified benchmark for 5090 basalt, got %d %s", rec5090.Code, rec5090.Body.String())
	}

	createPayload := map[string]any{
		"model_id":            "basalt-qwen4-35b-a3b",
		"quant_id":            "NVFP4",
		"engine":              "basalt",
		"variant":             "baseline_64k",
		"preset":              "win-32gb-5090",
		"download_if_missing": false,
	}
	cRec := doJSONReq(t, srv.Handler(), http.MethodPost, "/api/recommendations/create-config", createPayload)
	if cRec.Code != http.StatusCreated {
		t.Fatalf("POST /api/recommendations/create-config status=%d body=%s", cRec.Code, cRec.Body.String())
	}
	if !strings.Contains(cRec.Body.String(), `"engine":"basalt"`) || !strings.Contains(cRec.Body.String(), `# max-running: 2`) || strings.Contains(cRec.Body.String(), `"max-running":1`) {
		t.Fatalf("unexpected created recommended config payload (expected commented max-running: 2): %s", cRec.Body.String())
	}

	// 3. Observer token can read /api/recommendations (200) but cannot create-config (403).
	authMgr, err := auth.NewManager(filepath.Join(base, "data"))
	if err != nil {
		t.Fatal(err)
	}
	h := authMgr.Middleware(srv.Handler())
	setupReq := httptest.NewRequest(http.MethodPost, "/api/auth/setup", strings.NewReader(`{"username":"admin","password":"StrongAdminPassword123"}`))
	setupReq.RemoteAddr = "127.0.0.1:4000"
	setupRec := httptest.NewRecorder()
	h.ServeHTTP(setupRec, setupReq)
	if setupRec.Code != http.StatusOK {
		t.Fatalf("setup failed: %d %s", setupRec.Code, setupRec.Body.String())
	}
	obsTok, _, err := authMgr.CreateToken("obs-rec", auth.RoleObserver, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	getReq := httptest.NewRequest(http.MethodGet, "/api/recommendations?preset=win-8gb-16ram&engine=llama.cpp", nil)
	getReq.Header.Set("Authorization", "Bearer "+obsTok)
	getRes := httptest.NewRecorder()
	h.ServeHTTP(getRes, getReq)
	if getRes.Code != http.StatusOK {
		t.Fatalf("observer GET /api/recommendations = %d, want 200", getRes.Code)
	}
	postReq := httptest.NewRequest(http.MethodPost, "/api/recommendations/create-config", strings.NewReader(`{"model_id":"llamacpp-gemma4-e4b"}`))
	postReq.Header.Set("Content-Type", "application/json")
	postReq.Header.Set("Authorization", "Bearer "+obsTok)
	postRes := httptest.NewRecorder()
	h.ServeHTTP(postRes, postReq)
	if postRes.Code != http.StatusForbidden {
		t.Fatalf("observer POST /api/recommendations/create-config = %d, want 403", postRes.Code)
	}
}

func TestAgentContextAndSpringboardEnrichment(t *testing.T) {
	base := t.TempDir()
	configsDir := filepath.Join(base, "configs")
	_ = os.MkdirAll(configsDir, 0o755)
	histPath := filepath.Join(base, "benchmarks", "history.jsonl")
	_ = os.MkdirAll(filepath.Dir(histPath), 0o755)

	// Seed a real benchmark run with GPU snapshot & measured gen_tps so Copy AI Context surfaces both SpeedTier & observed VRAM headroom.
	recLine := `{"run_id":"run-calib-1","status":"completed","suite_id":"practical-rigor","suite_name":"Practical Rigor","config_id":"qwen4-test","config_name":"Qwen4 Test","engine":"llama.cpp","gpu_snapshot":[{"index":0,"name":"NVIDIA GeForce RTX 5090","memory_used_mib":25592,"memory_total_mib":32607}],"summary":{"intelligence":100,"speed_score":79.5,"efficiency":1,"value_score":94.9,"avg_ttft_ms":435,"avg_gen_tps":198.6}}` + "\n"
	if err := os.WriteFile(histPath, []byte(recLine), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := config.SaveRunConfigYAML(configsDir, "qwen4-test", "name: Qwen4 Test\nmodel: Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf\nargs:\n  ctx-size: 131072\n  parallel: 1\n"); err != nil {
		t.Fatal(err)
	}

	store := settings.NewStore(base)
	appCfg := config.DefaultAppConfig()
	mgr := runner.NewManager(appCfg, nil)
	bmgr := bench.NewManager(histPath, "")
	srv := NewServer(configsDir, appCfg, mgr, bmgr, store)

	// 1. Enriched Copy AI Context
	ctxRec := doJSONReq(t, srv.Handler(), http.MethodGet, "/api/configs/qwen4-test/agent-context", nil)
	if ctxRec.Code != http.StatusOK {
		t.Fatalf("GET /api/configs/qwen4-test/agent-context = %d %s", ctxRec.Code, ctxRec.Body.String())
	}
	var ctxResp struct {
		Prompt string `json:"prompt"`
	}
	if err := json.Unmarshal(ctxRec.Body.Bytes(), &ctxResp); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"## Detected Hardware Tier & Default Sizing Constraints",
		"Headroom Reserve",
		"SpeedTier=`xfast`",
		"ObservedVRAM=25592/32607 MiB",
		"## Catalog Sibling Options for This Hardware",
	} {
		if !strings.Contains(ctxResp.Prompt, want) {
			t.Fatalf("agent-context prompt missing %q:\n%s", want, ctxResp.Prompt)
		}
	}

	// 2. Enriched /api/agent/env
	envRec := doJSONReq(t, srv.Handler(), http.MethodGet, "/api/agent/env", nil)
	if envRec.Code != http.StatusOK {
		t.Fatalf("GET /api/agent/env = %d %s", envRec.Code, envRec.Body.String())
	}
	for _, want := range []string{`"hardware_profile":`, `"recommended_engine":`, `"best_perf":`, `"xfast"`} {
		if !strings.Contains(envRec.Body.String(), want) {
			t.Fatalf("/api/agent/env missing %s: %s", want, envRec.Body.String())
		}
	}

	// 3. Enriched /llms.txt
	llmsRec := doJSONReq(t, srv.Handler(), http.MethodGet, "/llms.txt", nil)
	if llmsRec.Code != http.StatusOK {
		t.Fatalf("GET /llms.txt = %d", llmsRec.Code)
	}
	for _, want := range []string{"**Hardware Tier**:", "GET /api/hardware/profile", "GET /api/recommendations"} {
		if !strings.Contains(llmsRec.Body.String(), want) {
			t.Fatalf("/llms.txt missing %q:\n%s", want, llmsRec.Body.String())
		}
	}
}

func TestExampleConfigsParseCleanly(t *testing.T) {
	exDir := filepath.Join("..", "..", "configs", "examples")
	cfgs, err := config.LoadAllRunConfigs(exDir)
	if err != nil {
		t.Fatalf("LoadAllRunConfigs(%s): %v", exDir, err)
	}
	wantIDs := map[string]bool{
		"qwen4-35b-a3b-windows-desktop":               false,
		"qwen4-35b-a3b-headless-linux":                false,
		"multi-gpu-tensor-split-example":              false,
		"strata-moe-qwen4-35b-compact":                false,
		"muse-glimmer-1.5-30b-basalt-nvfp4":           false,
		"muse-glimmer-1.5-30b-gsq-rco-iq3xxs":         false,
		"muse-glimmer-1.5-30b-gsq-rco-iq3xxs-dflash":  false,
		"tier-8gb-gemma4-e4b-64k":                     false,
		"tier-12gb-gemma4-12b-64k":                    false,
		"tier-16gb-basalt-gemma4-12b-fp8":             false,
		"tier-16gb-qwen38-27b-32k-high-intel":         false,
	}
	for _, rc := range cfgs {
		if _, ok := wantIDs[rc.ID]; ok {
			wantIDs[rc.ID] = true
		}
	}
	for id, found := range wantIDs {
		if !found {
			t.Fatalf("expected example config %q to load cleanly from configs/examples", id)
		}
	}

	// Every committed example run config must carry commented-out engine-appropriate API key and
	// either active 2 or commented-out 2 concurrency (never active 1 or active api-key).
	entries, err := os.ReadDir(exDir)
	if err != nil {
		t.Fatalf("ReadDir(%s): %v", exDir, err)
	}
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || strings.HasPrefix(name, "_") || !strings.HasSuffix(strings.ToLower(name), ".yaml") {
			continue
		}
		full := filepath.Join(exDir, name)
		rawBytes, err := os.ReadFile(full)
		if err != nil {
			t.Fatalf("ReadFile(%s): %v", full, err)
		}
		raw := string(rawBytes)
		id := strings.TrimSuffix(name, filepath.Ext(name))
		rc, err := config.LoadRunConfigFile(full, id)
		if err != nil {
			t.Fatalf("LoadRunConfigFile(%s): %v", name, err)
		}

		wantKeyComment := "# api-key-file: ${secret_file:engine_api_key}"
		concKey := "parallel"
		switch rc.Engine {
		case config.EngineStrata:
			wantKeyComment = "# api-key: ${secret:engine_api_key}"
		case config.EngineBasalt:
			concKey = "max-running"
		}
		if !strings.Contains(raw, wantKeyComment) {
			t.Errorf("example %s missing commented key line %q", name, wantKeyComment)
		}
		for _, activeKey := range []string{"api-key", "api-key-file"} {
			if _, ok := rc.Args[activeKey]; ok {
				t.Errorf("example %s must keep %q commented out by default", name, activeKey)
			}
		}

		if v, hasConc := rc.Args[concKey]; hasConc {
			if v != 2 {
				t.Errorf("example %s has active %s=%#v (expected 2 for Concurrent 2 or commented # %s: 2)", name, concKey, v, concKey)
			}
		} else if !strings.Contains(raw, "# "+concKey+": 2") {
			t.Errorf("example %s missing commented %q line", name, "# "+concKey+": 2")
		}
	}
}

func TestDefaultHostPortAndAutoEngineAPIKeyOnGeneratedConfigs(t *testing.T) {
	base := t.TempDir()
	configsDir := filepath.Join(base, "configs")
	_ = os.MkdirAll(configsDir, 0o755)
	store := settings.NewStore(base)
	appCfg := config.DefaultAppConfig()
	mgr := runner.NewManager(appCfg, nil)
	srv := NewServer(configsDir, appCfg, mgr, nil, store)
	secStore, err := secrets.NewStore(filepath.Join(base, "data"))
	if err != nil {
		t.Fatal(err)
	}
	if err := secStore.Set(secrets.EngineAPIKeyName, "test-hermes-key-placeholder"); err != nil {
		t.Fatal(err)
	}
	srv.SetSecretStore(secStore)

	// Persist LAN host 0.0.0.0, port 8082, and auto_attach_engine_api_key=true via PUT /api/settings.
	putRec := doJSONReq(t, srv.Handler(), http.MethodPut, "/api/settings", map[string]any{
		"default_engine_host":        "0.0.0.0",
		"default_engine_port":        8082,
		"auto_attach_engine_api_key": true,
	})
	if putRec.Code != http.StatusOK {
		t.Fatalf("PUT /api/settings = %d %s", putRec.Code, putRec.Body.String())
	}

	// 1. Recommended Basalt config should bind 0.0.0.0:8082 and wire api-key-file: ${secret_file:engine_api_key}.
	recBasalt := doJSONReq(t, srv.Handler(), http.MethodPost, "/api/recommendations/create-config", map[string]any{
		"model_id": "basalt-qwen4-35b-a3b",
		"quant_id": "NVFP4",
		"engine":   "basalt",
		"preset":   "win-32gb-5090",
	})
	if recBasalt.Code != http.StatusCreated {
		t.Fatalf("recommended basalt create = %d %s", recBasalt.Code, recBasalt.Body.String())
	}
	var basaltCreate struct {
		Config struct {
			Host    string `json:"host"`
			Port    int    `json:"port"`
			RawYAML string `json:"raw_yaml"`
		} `json:"config"`
	}
	if err := json.Unmarshal(recBasalt.Body.Bytes(), &basaltCreate); err != nil {
		t.Fatalf("decode basalt create: %v", err)
	}
	if basaltCreate.Config.Host != "0.0.0.0" || basaltCreate.Config.Port != 8082 ||
		!strings.Contains(basaltCreate.Config.RawYAML, "  api-key-file: ${secret_file:engine_api_key}") ||
		strings.Contains(basaltCreate.Config.RawYAML, "# api-key-file:") {
		t.Fatalf("expected 0.0.0.0:8082 + active secret_file:engine_api_key (no duplicate comment) on Basalt config, got:\n%s", basaltCreate.Config.RawYAML)
	}

	// 2. Recommended Strata config should bind 0.0.0.0:8082 and wire api-key: ${secret:engine_api_key}.
	recStrata := doJSONReq(t, srv.Handler(), http.MethodPost, "/api/recommendations/create-config", map[string]any{
		"model_id": "strata-qwen4-35b-a3b",
		"quant_id": "Compact",
		"engine":   "strata",
		"preset":   "win-16gb-64ram",
	})
	if recStrata.Code != http.StatusCreated {
		t.Fatalf("recommended strata create = %d %s", recStrata.Code, recStrata.Body.String())
	}
	var strataCreate struct {
		Config struct {
			Host    string `json:"host"`
			Port    int    `json:"port"`
			RawYAML string `json:"raw_yaml"`
		} `json:"config"`
	}
	if err := json.Unmarshal(recStrata.Body.Bytes(), &strataCreate); err != nil {
		t.Fatalf("decode strata create: %v", err)
	}
	if strataCreate.Config.Host != "0.0.0.0" || strataCreate.Config.Port != 8082 ||
		!strings.Contains(strataCreate.Config.RawYAML, "  api-key: ${secret:engine_api_key}") ||
		strings.Contains(strataCreate.Config.RawYAML, "# api-key:") {
		t.Fatalf("expected 0.0.0.0:8082 + active secret:engine_api_key (no duplicate comment) on Strata config, got:\n%s", strataCreate.Config.RawYAML)
	}

	// 3. Template-created llama.cpp config should also inherit 0.0.0.0:8082 and api-key-file.
	tplRec := doJSONReq(t, srv.Handler(), http.MethodPost, "/api/configs", map[string]any{
		"engine":      "llama.cpp",
		"template_id": "generic",
		"name":        "Hermes Ready Test",
	})
	if tplRec.Code != http.StatusCreated {
		t.Fatalf("template create = %d %s", tplRec.Code, tplRec.Body.String())
	}
	var tplCreate struct {
		Config struct {
			Host    string `json:"host"`
			Port    int    `json:"port"`
			RawYAML string `json:"raw_yaml"`
		} `json:"config"`
	}
	if err := json.Unmarshal(tplRec.Body.Bytes(), &tplCreate); err != nil {
		t.Fatalf("decode template create: %v", err)
	}
	if tplCreate.Config.Host != "0.0.0.0" || tplCreate.Config.Port != 8082 ||
		!strings.Contains(tplCreate.Config.RawYAML, "  api-key-file: ${secret_file:engine_api_key}") ||
		strings.Contains(tplCreate.Config.RawYAML, "# api-key-file:") {
		t.Fatalf("expected 0.0.0.0:8082 + active secret_file:engine_api_key (no duplicate comment) on llama.cpp template config, got:\n%s", tplCreate.Config.RawYAML)
	}
}

func TestDottedConfigIDSaveRenameDelete(t *testing.T) {
	srv, base, _ := newTestServer(t)
	h := srv.Handler()
	id := "muse-glimmer-1.5-30b-basalt-nvfp4"
	cfgPath := filepath.Join(base, "configs", id+".yaml")
	raw := "name: Muse-Glimmer-1.5-30B NVFP4 (Basalt · 128K)\nengine: basalt\nhost: 0.0.0.0\nport: 8082\nmodel: glimmer.basalt\n"
	if err := os.WriteFile(cfgPath, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}

	// Save edited YAML on dotted ID.
	saveRec := doJSONReq(t, h, http.MethodPut, "/api/configs/"+id, map[string]any{
		"raw_yaml": raw + "auto_restart: true\n",
	})
	if saveRec.Code != http.StatusOK {
		t.Fatalf("PUT /api/configs/%s status=%d body=%s", id, saveRec.Code, saveRec.Body.String())
	}

	// Rename dotted ID -> another dotted ID.
	renamedID := "muse-glimmer-1.5-30b-nvfp4"
	renRec := doJSONReq(t, h, http.MethodPost, "/api/configs/"+id+"/rename", map[string]any{
		"new_id": renamedID,
		"name":   "Muse-Glimmer-1.5-30B NVFP4",
	})
	if renRec.Code != http.StatusOK {
		t.Fatalf("POST /api/configs/%s/rename status=%d body=%s", id, renRec.Code, renRec.Body.String())
	}

	// Delete dotted ID.
	delRec := doJSONReq(t, h, http.MethodDelete, "/api/configs/"+renamedID, nil)
	if delRec.Code != http.StatusOK {
		t.Fatalf("DELETE /api/configs/%s status=%d body=%s", renamedID, delRec.Code, delRec.Body.String())
	}
	if _, err := os.Stat(filepath.Join(base, "configs", renamedID+".yaml")); !os.IsNotExist(err) {
		t.Fatalf("expected %s.yaml removed from disk, err=%v", renamedID, err)
	}
}

func TestUnifiedRecommendationsUIHasNoEngineTabs(t *testing.T) {
	srv, _, _ := newTestServer(t)
	idxRec := doJSONReq(t, srv.Handler(), http.MethodGet, "/", nil)
	if idxRec.Code != http.StatusOK {
		t.Fatalf("GET / status=%d", idxRec.Code)
	}
	html := idxRec.Body.String()
	if strings.Contains(html, "recEngineTabs") {
		t.Fatal("expected #recEngineTabs selector removed from unified Recommended for Your PC panel")
	}
	if !strings.Contains(html, "res.profile") || !strings.Contains(html, "res.selected_engine") {
		t.Fatal("expected UI to read res.profile and res.selected_engine from /api/recommendations")
	}
	if !strings.Contains(html, "Cloud-Paired") || !strings.Contains(html, "Best Subagent") {
		t.Fatal("expected UI to render Slot 4 Cloud-Paired Best Subagent pill")
	}

	// Verify creating Slot 4 (subagent_32k) produces a 32K subagent config cleanly even when the same model appears in Slot 2 at 64K.
	subRec := doJSONReq(t, srv.Handler(), http.MethodPost, "/api/recommendations/create-config", map[string]any{
		"model_id":            "llamacpp-gemma4-e4b",
		"quant_id":            "UD-Q4_K_XL",
		"engine":              "llama.cpp",
		"variant":             "subagent_32k",
		"preset":              "win-8gb-16ram",
		"download_if_missing": false,
	})
	if subRec.Code != http.StatusCreated {
		t.Fatalf("POST /api/recommendations/create-config (subagent_32k) status=%d body=%s", subRec.Code, subRec.Body.String())
	}
	if !strings.Contains(subRec.Body.String(), "32768") || !strings.Contains(subRec.Body.String(), "subagent") {
		t.Fatalf("expected 32K subagent config created, got: %s", subRec.Body.String())
	}

	// Verify creating Slot 5 (Concurrent 2 / shared_pair) on RTX 5090 creates ONE direct max-running: 2 config (no pair_alias/subagent_profile).
	sharedRec := doJSONReq(t, srv.Handler(), http.MethodPost, "/api/recommendations/create-config", map[string]any{
		"model_id":            "basalt-muse-glimmer-1.5-30b",
		"quant_id":            "NVFP4",
		"engine":              "basalt",
		"variant":             "shared_pair",
		"preset":              "win-32gb-5090",
		"download_if_missing": false,
	})
	if sharedRec.Code != http.StatusCreated {
		t.Fatalf("POST /api/recommendations/create-config (shared_pair) status=%d body=%s", sharedRec.Code, sharedRec.Body.String())
	}
	sharedBody := sharedRec.Body.String()
	if !strings.Contains(sharedBody, `"max-running":2`) || strings.Contains(sharedBody, `"subagent_profile":`) || strings.Contains(sharedBody, `"pair_alias":`) {
		t.Fatalf("expected direct Concurrent 2 config with max-running=2 and no pair_alias/subagent_profile, got: %s", sharedBody)
	}
}

func TestMultiFolderModelLibraryAndStarterInLibraryAPIs(t *testing.T) {
	srv, base, _ := newTestServer(t)
	h := srv.Handler()

	primaryDir := filepath.Join(base, "weights-primary")
	extraDir := filepath.Join(base, "weights-extra")
	if err := os.MkdirAll(primaryDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(extraDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// Place Glimmer NVFP4 + Gemma 4 12B / E4B + both Quick Smoke-Test models across primary and extra folders.
	glimmerPath := filepath.Join(extraDir, "Muse-Glimmer-1.5-30B-NVFP4.basalt")
	gemma12bPath := filepath.Join(extraDir, "gemma-4-12b-it-UD-Q4_K_XL.gguf")
	gemma12bQ5Path := filepath.Join(extraDir, "gemma-4-12b-it-UD-Q5_K_XL.gguf")
	e4bPath := filepath.Join(extraDir, "gemma-4-E4B-it-UD-Q4_K_XL.gguf")
	smokeQwen := filepath.Join(extraDir, "qwen2.5-0.5b-instruct-q4_k_m.gguf")
	smokeGemma := filepath.Join(primaryDir, "Gemma-4-12B-it-F8.basalt")
	for _, p := range []string{glimmerPath, gemma12bPath, gemma12bQ5Path, e4bPath, smokeQwen, smokeGemma} {
		if err := os.WriteFile(p, []byte("weights"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	// 1. Configure primary + extra_models_dirs via PUT /api/settings.
	putSet := doJSONReq(t, h, http.MethodPut, "/api/settings", map[string]any{
		"models_dir":        primaryDir,
		"extra_models_dirs": []string{extraDir},
	})
	if putSet.Code != http.StatusOK {
		t.Fatalf("PUT /api/settings status=%d body=%s", putSet.Code, putSet.Body.String())
	}

	// 2. GET /api/models scans both folders and marks both Quick Smoke-Test models as in_library=true.
	mdlRec := doJSONReq(t, h, http.MethodGet, "/api/models", nil)
	if mdlRec.Code != http.StatusOK {
		t.Fatalf("GET /api/models status=%d body=%s", mdlRec.Code, mdlRec.Body.String())
	}
	var mdlPayload struct {
		ExtraModelsDirs []string `json:"extra_models_dirs"`
		Local           []struct {
			Name       string `json:"name"`
			Path       string `json:"path"`
			LibraryDir string `json:"library_dir"`
		} `json:"local"`
		StarterModels []struct {
			File      string `json:"file"`
			InLibrary bool   `json:"in_library"`
			LocalPath string `json:"local_path"`
		} `json:"starter_models"`
	}
	if err := json.Unmarshal(mdlRec.Body.Bytes(), &mdlPayload); err != nil {
		t.Fatalf("decode /api/models: %v", err)
	}
	if len(mdlPayload.ExtraModelsDirs) != 1 || len(mdlPayload.Local) != 6 {
		t.Fatalf("expected 1 extra dir and 6 local models across folders, got dirs=%v count=%d", mdlPayload.ExtraModelsDirs, len(mdlPayload.Local))
	}
	if len(mdlPayload.StarterModels) < 2 {
		t.Fatalf("expected >=2 starter_models entries, got %+v", mdlPayload.StarterModels)
	}
	for _, sm := range mdlPayload.StarterModels {
		if !sm.InLibrary || sm.LocalPath == "" {
			t.Fatalf("expected starter model %q in_library=true across multi-folder library, got %+v", sm.File, sm)
		}
	}

	// 3. POST /api/models/download with reject_if_in_library=true returns 409 Conflict for an existing model.
	dlRec := doJSONReq(t, h, http.MethodPost, "/api/models/download", map[string]any{
		"repo":                 "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
		"files":                []string{"qwen2.5-0.5b-instruct-q4_k_m.gguf"},
		"reject_if_in_library": true,
	})
	if dlRec.Code != http.StatusConflict {
		t.Fatalf("expected 409 Conflict for already-in-library starter download, got %d: %s", dlRec.Code, dlRec.Body.String())
	}

	// 4. GET /api/onboarding/status marks starter_model.in_library=true.
	obRec := doJSONReq(t, h, http.MethodGet, "/api/onboarding/status", nil)
	if obRec.Code != http.StatusOK {
		t.Fatalf("GET /api/onboarding/status status=%d", obRec.Code)
	}
	if !strings.Contains(obRec.Body.String(), `"in_library":true`) {
		t.Fatalf("expected starter_model.in_library=true in /api/onboarding/status, got: %s", obRec.Body.String())
	}

	// 5. GET /api/recommendations?preset=win-32gb-5090 detects weights from extraDir as already_downloaded=true.
	recRes := doJSONReq(t, h, http.MethodGet, "/api/recommendations?preset=win-32gb-5090", nil)
	if recRes.Code != http.StatusOK {
		t.Fatalf("GET /api/recommendations status=%d body=%s", recRes.Code, recRes.Body.String())
	}
	var recPayload struct {
		Result struct {
			Recommendations []struct {
				Slot              string `json:"slot"`
				AlreadyDownloaded bool   `json:"already_downloaded"`
				LocalModelPath    string `json:"local_model_path"`
			} `json:"recommendations"`
		} `json:"result"`
	}
	if err := json.Unmarshal(recRes.Body.Bytes(), &recPayload); err != nil {
		t.Fatalf("decode /api/recommendations: %v", err)
	}
	checkedShared := false
	for _, r := range recPayload.Result.Recommendations {
		if r.Slot == "pair" {
			t.Fatalf("unexpected removed pair slot in win-32gb-5090 recommendations: %+v", r)
		}
		if r.Slot == "intelligence" || r.Slot == "shared_pair" {
			if !r.AlreadyDownloaded || r.LocalModelPath != glimmerPath {
				t.Fatalf("expected slot %s already_downloaded=true with path %q, got %+v", r.Slot, glimmerPath, r)
			}
			if r.Slot == "shared_pair" {
				checkedShared = true
			}
		}
	}
	if !checkedShared {
		t.Fatal("expected shared_pair (Concurrent 2) slot in win-32gb-5090 recommendations")
	}

	// 6. UI contains unified editable directory lists (no per-row Save), ★ Default switcher, In Library indicator, and Concurrent 2 ready badge elements.
	idx := doJSONReq(t, h, http.MethodGet, "/", nil).Body.String()
	for _, needle := range []string{"configDirsList", "engineDirsList", "modelWeightDirsList", "customTestDirsList", "btnAddConfigDir", "btnAddEngineDir", "btnAddModelWeightDir", "btnAddCustomTestDir", "Custom Tests Directories", "dir-star-btn", "in-library-pill", "wizStarterInLibrary", "data-starter-slot", "Concurrent 2 ready", "Create Concurrent 2 Config", "wizStep1", "wizExtraRuntimesList", "wizEngineApiKey", "speed-xfast"} {
		if !strings.Contains(idx, needle) {
			t.Fatalf("expected %q in index.html", needle)
		}
	}
}

func TestExtraConfigsAndCustomTestsDirsEndToEnd(t *testing.T) {
	srv, base, _ := newTestServer(t)
	h := srv.Handler()

	extraConfigs := filepath.Join(base, "configs-extra")
	extraSuites := filepath.Join(base, "suites-extra")
	for _, d := range []string{extraConfigs, extraSuites} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := config.SaveRunConfigYAML(extraConfigs, "from-extra-dir", "name: From Extra Dir\nmodel: demo.gguf\n"); err != nil {
		t.Fatal(err)
	}
	suiteYAML := "id: extra-custom-test\nname: Extra Custom Test\ntasks:\n  - id: ping\n    prompt: Say OK\n    checks:\n      contains:\n        - OK\n"
	if err := os.WriteFile(filepath.Join(extraSuites, "extra-custom-test.yaml"), []byte(suiteYAML), 0o644); err != nil {
		t.Fatal(err)
	}

	putRec := doJSONReq(t, h, http.MethodPut, "/api/settings", map[string]any{
		"extra_configs_dirs": []string{extraConfigs},
		"extra_suites_dirs":  []string{extraSuites},
	})
	if putRec.Code != http.StatusOK {
		t.Fatalf("PUT /api/settings = %d %s", putRec.Code, putRec.Body.String())
	}

	// Config from extra_configs_dirs appears in GET /api/configs.
	cfgsRec := doJSONReq(t, h, http.MethodGet, "/api/configs", nil)
	if cfgsRec.Code != http.StatusOK || !strings.Contains(cfgsRec.Body.String(), "from-extra-dir") {
		t.Fatalf("expected from-extra-dir in GET /api/configs: %d %s", cfgsRec.Code, cfgsRec.Body.String())
	}

	// Custom test suite from extra_suites_dirs appears in GET /api/bench/suites.
	suitesRec := doJSONReq(t, h, http.MethodGet, "/api/bench/suites", nil)
	if suitesRec.Code != http.StatusOK || !strings.Contains(suitesRec.Body.String(), "extra-custom-test") {
		t.Fatalf("expected extra-custom-test in GET /api/bench/suites: %d %s", suitesRec.Code, suitesRec.Body.String())
	}
}

func TestModelWeightDirectoryWorkflowEndToEnd(t *testing.T) {
	srv, base, _ := newTestServer(t)
	h := srv.Handler()

	configsDir := filepath.Join(base, "configs")
	primaryDir := filepath.Join(base, "weights-primary")
	extraDir := filepath.Join(base, "weights-extra")
	for _, d := range []string{configsDir, primaryDir, extraDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	// Place weights ONLY inside extraDir (not primaryDir).
	addedModel := filepath.Join(extraDir, "added-dir-model.gguf")
	glimmerPath := filepath.Join(extraDir, "Muse-Glimmer-1.5-30B-NVFP4.basalt")
	smokeQwen := filepath.Join(extraDir, "qwen2.5-0.5b-instruct-q4_k_m.gguf")
	for _, p := range []string{addedModel, glimmerPath, smokeQwen} {
		if err := os.WriteFile(p, []byte("weights"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	// Create a RunConfig referencing added-dir-model.gguf by shorthand BEFORE adding extraDir.
	cfgYAML := "name: Shorthand Extra Test\nmodel: added-dir-model.gguf\nargs:\n  ctx-size: 8192\n"
	if _, err := config.SaveRunConfigYAML(configsDir, "shorthand-extra", cfgYAML); err != nil {
		t.Fatal(err)
	}

	// 1. Configure primaryDir only -> preview warns model is missing.
	if rec := doJSONReq(t, h, http.MethodPut, "/api/settings", map[string]any{
		"models_dir":        primaryDir,
		"extra_models_dirs": []string{},
	}); rec.Code != http.StatusOK {
		t.Fatalf("PUT initial settings = %d %s", rec.Code, rec.Body.String())
	}
	prevBefore := doJSONReq(t, h, http.MethodPost, "/api/configs/preview", map[string]string{"raw_yaml": cfgYAML})
	if prevBefore.Code != http.StatusOK || !strings.Contains(prevBefore.Body.String(), "model file not found") {
		t.Fatalf("expected missing model warning before adding extraDir, got %d %s", prevBefore.Code, prevBefore.Body.String())
	}

	// 2. Add extraDir -> RunConfig preview, GET /api/configs, GET /api/models, and GET /api/recommendations ALL find it!
	if rec := doJSONReq(t, h, http.MethodPut, "/api/settings", map[string]any{
		"models_dir":        primaryDir,
		"extra_models_dirs": []string{extraDir},
	}); rec.Code != http.StatusOK {
		t.Fatalf("PUT add extraDir = %d %s", rec.Code, rec.Body.String())
	}
	prevAfter := doJSONReq(t, h, http.MethodPost, "/api/configs/preview", map[string]string{"raw_yaml": cfgYAML})
	if prevAfter.Code != http.StatusOK || strings.Contains(prevAfter.Body.String(), "model file not found") {
		t.Fatalf("expected model resolved after adding extraDir, got %d %s", prevAfter.Code, prevAfter.Body.String())
	}
	if !strings.Contains(prevAfter.Body.String(), "added-dir-model.gguf") {
		t.Fatalf("expected resolved added-dir-model.gguf path in preview: %s", prevAfter.Body.String())
	}
	cfgsRec := doJSONReq(t, h, http.MethodGet, "/api/configs", nil)
	if cfgsRec.Code != http.StatusOK || strings.Contains(cfgsRec.Body.String(), "model file not found") {
		t.Fatalf("expected GET /api/configs to resolve shorthand model in extraDir, got %d %s", cfgsRec.Code, cfgsRec.Body.String())
	}
	mdlRec := doJSONReq(t, h, http.MethodGet, "/api/models", nil)
	if !strings.Contains(mdlRec.Body.String(), "added-dir-model.gguf") || !strings.Contains(mdlRec.Body.String(), `"in_library":true`) {
		t.Fatalf("expected GET /api/models to list added-dir-model.gguf and mark starter in_library=true: %s", mdlRec.Body.String())
	}
	recRes := doJSONReq(t, h, http.MethodGet, "/api/recommendations?preset=win-32gb-5090", nil)
	if !strings.Contains(recRes.Body.String(), `"already_downloaded":true`) {
		t.Fatalf("expected recommendations to detect Glimmer in extraDir: %s", recRes.Body.String())
	}

	// 3. Star/promote extraDir to default models_dir (old primaryDir moves to extra_models_dirs).
	starRec := doJSONReq(t, h, http.MethodPut, "/api/settings", map[string]any{
		"models_dir":        extraDir,
		"extra_models_dirs": []string{primaryDir},
	})
	if starRec.Code != http.StatusOK {
		t.Fatalf("PUT star extraDir = %d %s", starRec.Code, starRec.Body.String())
	}
	var stResp struct {
		Settings settings.Settings `json:"settings"`
	}
	if err := json.Unmarshal(starRec.Body.Bytes(), &stResp); err != nil {
		t.Fatal(err)
	}
	if stResp.Settings.ModelsDir != extraDir || len(stResp.Settings.ExtraModelsDirs) != 1 || stResp.Settings.ExtraModelsDirs[0] != primaryDir {
		t.Fatalf("expected starred default=%q extras=[%q], got default=%q extras=%v", extraDir, primaryDir, stResp.Settings.ModelsDir, stResp.Settings.ExtraModelsDirs)
	}
	// Still resolves cleanly across both folders after star swap!
	prevStar := doJSONReq(t, h, http.MethodPost, "/api/configs/preview", map[string]string{"raw_yaml": cfgYAML})
	if prevStar.Code != http.StatusOK || strings.Contains(prevStar.Body.String(), "model file not found") {
		t.Fatalf("expected model still resolved after starring extraDir, got %d %s", prevStar.Code, prevStar.Body.String())
	}
}

func TestExtraRuntimesDirsAndHelloWorldWizardEndpoint(t *testing.T) {
	base := t.TempDir()
	configsDir := filepath.Join(base, "configs")
	primaryRt := filepath.Join(base, "rt-primary")
	extraRt := filepath.Join(base, "rt-extra")
	extraLlama := filepath.Join(extraRt, "llama-b14000")
	extraModels := filepath.Join(base, "models-extra")
	for _, d := range []string{configsDir, primaryRt, extraLlama, extraModels} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(extraLlama, config.DefaultBinaryName()), []byte("stub-bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	helloPath := filepath.Join(extraModels, "qwen2.5-0.5b-instruct-q4_k_m.gguf")
	if err := os.WriteFile(helloPath, make([]byte, 4096), 0o644); err != nil {
		t.Fatal(err)
	}

	store := settings.NewStore(base)
	appCfg := config.DefaultAppConfig()
	mgr := runner.NewManager(appCfg, nil)
	srv := NewServer(configsDir, appCfg, mgr, nil, store)
	h := srv.Handler()

	// 1. Save extra_runtimes_dirs and extra_models_dirs via PUT /api/settings.
	putRec := doJSONReq(t, h, http.MethodPut, "/api/settings", map[string]any{
		"runtimes_dir":        primaryRt,
		"extra_runtimes_dirs": []string{extraRt, primaryRt, extraRt},
		"extra_models_dirs":   []string{extraModels},
	})
	if putRec.Code != http.StatusOK {
		t.Fatalf("PUT /api/settings = %d %s", putRec.Code, putRec.Body.String())
	}

	// 2. GET /api/runtimes discovers runtime inside extra_runtimes_dirs and exposes extra_runtimes_dirs.
	rtRec := doJSONReq(t, h, http.MethodGet, "/api/runtimes", nil)
	if rtRec.Code != http.StatusOK {
		t.Fatalf("GET /api/runtimes = %d %s", rtRec.Code, rtRec.Body.String())
	}
	if !strings.Contains(rtRec.Body.String(), "llama-b14000") || !strings.Contains(rtRec.Body.String(), "extra_runtimes_dirs") {
		t.Fatalf("expected extra runtime in /api/runtimes response: %s", rtRec.Body.String())
	}

	// 3. POST /api/onboarding/hello-world creates a valid runnable config referencing the extra runtime & extra model.
	hwRec := doJSONReq(t, h, http.MethodPost, "/api/onboarding/hello-world", nil)
	if hwRec.Code != http.StatusCreated {
		t.Fatalf("POST /api/onboarding/hello-world = %d %s", hwRec.Code, hwRec.Body.String())
	}
	var hwResp struct {
		Config  config.RunConfig      `json:"config"`
		Preview config.CommandPreview `json:"preview"`
	}
	if err := json.Unmarshal(hwRec.Body.Bytes(), &hwResp); err != nil {
		t.Fatalf("decode hello-world response: %v", err)
	}
	if hwResp.Config.ID != "hello-world" || hwResp.Preview.WorkingDir != extraLlama {
		t.Fatalf("unexpected hello-world config/preview: cfg=%+v prev=%+v", hwResp.Config, hwResp.Preview)
	}
	if len(hwResp.Preview.LaunchErrors) != 0 {
		t.Fatalf("expected zero launch errors for hello-world config, got %v", hwResp.Preview.LaunchErrors)
	}
	if !strings.Contains(hwResp.Config.RawYAML, "  # parallel: 2") || !strings.Contains(hwResp.Config.RawYAML, "  # api-key-file: ${secret_file:engine_api_key}") {
		t.Fatalf("expected commented parallel: 2 and api-key-file in hello-world.yaml:\n%s", hwResp.Config.RawYAML)
	}

	// 4. Loopback /api/auth/status exposes setup_defaults ONLY during setup_required on loopback.
	authMgr, err := auth.NewManager(filepath.Join(base, "data"))
	if err != nil {
		t.Fatal(err)
	}
	authMgr.SetSetupInfoFunc(func() map[string]any {
		return map[string]any{
			"configs_dir":        configsDir,
			"has_engine_api_key": false,
		}
	})
	authHandler := authMgr.Middleware(h)
	loopReq := httptest.NewRequest(http.MethodGet, "/api/auth/status", nil)
	loopReq.RemoteAddr = "127.0.0.1:54321"
	loopRec := httptest.NewRecorder()
	authHandler.ServeHTTP(loopRec, loopReq)
	if !strings.Contains(loopRec.Body.String(), `"setup_defaults"`) {
		t.Fatalf("expected setup_defaults on loopback during first-run setup, got: %s", loopRec.Body.String())
	}
	remReq := httptest.NewRequest(http.MethodGet, "/api/auth/status", nil)
	remReq.RemoteAddr = "192.168.1.99:54321"
	remRec := httptest.NewRecorder()
	authHandler.ServeHTTP(remRec, remReq)
	if strings.Contains(remRec.Body.String(), `"setup_defaults"`) {
		t.Fatalf("remote client must NOT receive setup_defaults, got: %s", remRec.Body.String())
	}
}

type fakeUpdater struct {
	st  updater.Status
	err error
}

func (f *fakeUpdater) Status() updater.Status                    { return f.st }
func (f *fakeUpdater) CheckNow(_ context.Context) updater.Status { return f.st }
func (f *fakeUpdater) StartApply() error                         { return f.err }

func TestUpdaterEndpointsAndUI(t *testing.T) {
	srv, _, _ := newTestServer(t)
	h := srv.Handler()

	// 1. Unstamped/dev build returns disabled status and rejects apply.
	stRec := doJSONReq(t, h, http.MethodGet, "/api/updater/status", nil)
	if stRec.Code != http.StatusOK || !strings.Contains(stRec.Body.String(), `"phase":"disabled"`) {
		t.Fatalf("GET /api/updater/status (dev) = %d %s", stRec.Code, stRec.Body.String())
	}
	devApply := doJSONReq(t, h, http.MethodPost, "/api/updater/apply", nil)
	if devApply.Code != http.StatusBadRequest {
		t.Fatalf("POST /api/updater/apply (dev) = %d, want 400", devApply.Code)
	}

	// 2. With updater attached, status/check/apply return expected codes.
	fu := &fakeUpdater{st: updater.Status{
		Enabled:          true,
		CurrentVersion:   "v0.2.0",
		CurrentHash:      "aaa1111",
		TargetExePath:    `C:\Users\Test\AppData\Local\Programs\LlamaWatcher\llamawatcher.exe`,
		WillRelocate:     true,
		RelocatedFrom:    `C:\Users\Test\Downloads\llamawatcher-windows-amd64.exe`,
		UpdateAvailable:  true,
		AvailableVersion: "v0.2.1",
		Phase:            "available",
	}}
	srv.SetUpdater(fu)

	relRec := doJSONReq(t, h, http.MethodGet, "/api/updater/status", nil)
	if relRec.Code != http.StatusOK ||
		!strings.Contains(relRec.Body.String(), `"will_relocate":true`) ||
		!strings.Contains(relRec.Body.String(), `"target_exe_path":`) ||
		!strings.Contains(relRec.Body.String(), `"relocated_from":`) {
		t.Fatalf("GET /api/updater/status missing relocation fields: %d %s", relRec.Code, relRec.Body.String())
	}

	ckRec := doJSONReq(t, h, http.MethodPost, "/api/updater/check", nil)
	if ckRec.Code != http.StatusOK || !strings.Contains(ckRec.Body.String(), `"available_version":"v0.2.1"`) {
		t.Fatalf("POST /api/updater/check = %d %s", ckRec.Code, ckRec.Body.String())
	}
	apRec := doJSONReq(t, h, http.MethodPost, "/api/updater/apply", nil)
	if apRec.Code != http.StatusAccepted {
		t.Fatalf("POST /api/updater/apply = %d, want 202 (%s)", apRec.Code, apRec.Body.String())
	}
	fu.err = fmt.Errorf("update already in progress")
	apConflict := doJSONReq(t, h, http.MethodPost, "/api/updater/apply", nil)
	if apConflict.Code != http.StatusConflict {
		t.Fatalf("POST /api/updater/apply (conflict) = %d, want 409", apConflict.Code)
	}

	// 3. UI contains update pill, header button, and Settings check/install controls.
	idx := doJSONReq(t, h, http.MethodGet, "/", nil).Body.String()
	for _, needle := range []string{"appVersionPill", "btnAppUpdate", "btnCheckUpdates", "btnSettingsAppUpdate", "/api/updater/status"} {
		if !strings.Contains(idx, needle) {
			t.Fatalf("expected %q in index.html", needle)
		}
	}
}

func TestDashboardNetworkAccessEndpointAndUI(t *testing.T) {
	srv, base, configsDir := newTestServer(t)
	h := srv.Handler()

	reboundCh := make(chan string, 2)
	srv.SetOnDashboardHostChanged(func(newHost string) error {
		reboundCh <- newHost
		return nil
	})

	// 1. Defaults to local-only 127.0.0.1.
	getRec := doJSONReq(t, h, http.MethodGet, "/api/settings/dashboard-network", nil)
	if getRec.Code != http.StatusOK || !strings.Contains(getRec.Body.String(), `"lan_access":false`) || !strings.Contains(getRec.Body.String(), `"host":"127.0.0.1"`) {
		t.Fatalf("GET /api/settings/dashboard-network = %d %s", getRec.Code, getRec.Body.String())
	}

	// 2. Enabling LAN access persists _app.yaml and triggers live rebind to 0.0.0.0.
	putOn := doJSONReq(t, h, http.MethodPut, "/api/settings/dashboard-network", map[string]any{"lan_access": true})
	if putOn.Code != http.StatusOK || !strings.Contains(putOn.Body.String(), `"lan_access":true`) || !strings.Contains(putOn.Body.String(), `"rebinding":true`) {
		t.Fatalf("PUT lan_access=true = %d %s", putOn.Code, putOn.Body.String())
	}
	select {
	case got := <-reboundCh:
		if got != "0.0.0.0" {
			t.Fatalf("rebind got %q, want 0.0.0.0", got)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for rebind to 0.0.0.0")
	}
	if appCfg, err := config.LoadAppConfig(configsDir); err != nil || appCfg.Server.Host != "0.0.0.0" {
		t.Fatalf("expected persisted server.host=0.0.0.0, got %+v err=%v", appCfg.Server, err)
	}

	// 3. Disabling LAN access returns to 127.0.0.1.
	putOff := doJSONReq(t, h, http.MethodPut, "/api/settings/dashboard-network", map[string]any{"lan_access": false})
	if putOff.Code != http.StatusOK || !strings.Contains(putOff.Body.String(), `"lan_access":false`) {
		t.Fatalf("PUT lan_access=false = %d %s", putOff.Code, putOff.Body.String())
	}
	select {
	case got := <-reboundCh:
		if got != "127.0.0.1" {
			t.Fatalf("rebind got %q, want 127.0.0.1", got)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for rebind to 127.0.0.1")
	}

	// 4. Observer and runner tokens are blocked (403) from dashboard network settings.
	authMgr, err := auth.NewManager(filepath.Join(base, "data"))
	if err != nil {
		t.Fatal(err)
	}
	ah := authMgr.Middleware(h)
	setupReq := httptest.NewRequest(http.MethodPost, "/api/auth/setup", strings.NewReader(`{"username":"admin","password":"StrongAdminPassword123"}`))
	setupReq.RemoteAddr = "127.0.0.1:4100"
	setupRec := httptest.NewRecorder()
	ah.ServeHTTP(setupRec, setupReq)
	if setupRec.Code != http.StatusOK {
		t.Fatalf("setup = %d %s", setupRec.Code, setupRec.Body.String())
	}
	for _, role := range []auth.Role{auth.RoleObserver, auth.RoleRunner} {
		tok, _, err := authMgr.CreateToken("tok-"+string(role), role, false, 0)
		if err != nil {
			t.Fatal(err)
		}
		req := httptest.NewRequest(http.MethodPut, "/api/settings/dashboard-network", strings.NewReader(`{"lan_access":true}`))
		req.Header.Set("Authorization", "Bearer "+tok)
		rec := httptest.NewRecorder()
		ah.ServeHTTP(rec, req)
		if rec.Code != http.StatusForbidden {
			t.Fatalf("role %s PUT /api/settings/dashboard-network = %d, want 403", role, rec.Code)
		}
	}

	// 5. UI contains Settings toggle, badge, and Setup Wizard Step 1 checkbox.
	idx := doJSONReq(t, h, http.MethodGet, "/", nil).Body.String()
	for _, needle := range []string{"setDashboardLanAccess", "dashboardNetBadge", "wizDashboardLanAccess", "/api/settings/dashboard-network"} {
		if !strings.Contains(idx, needle) {
			t.Fatalf("expected %q in index.html", needle)
		}
	}

	// 6. Crash Forensics records live in a sibling tab of Server Logs (not buried inside Settings).
	for _, needle := range []string{"tabLogsServer", "tabLogsCrashes", "crashesBody", "crashCountBadge", "btnClearCrashesPane", "btnViewCrashForensics"} {
		if !strings.Contains(idx, needle) {
			t.Fatalf("expected %q in index.html", needle)
		}
	}
	crashesBodyIdx := strings.Index(idx, `id="crashesBody"`)
	crashListIdx := strings.Index(idx, `id="crashHistoryList"`)
	settingsIdx := strings.Index(idx, `id="viewSettings"`)
	if crashesBodyIdx < 0 || crashListIdx < crashesBodyIdx || (settingsIdx > 0 && crashListIdx > settingsIdx) {
		t.Fatalf("expected crashHistoryList inside crashesBody sibling tab before viewSettings (crashesBody=%d crashList=%d viewSettings=%d)",
			crashesBodyIdx, crashListIdx, settingsIdx)
	}
}

func TestCreateAllRounderVisionConfigAndUI(t *testing.T) {
	srv, base, _ := newTestServer(t)
	h := srv.Handler()

	// Stage local Qwen4 GGUF + mmproj-BF16.gguf in a temp models dir.
	modelsDir := filepath.Join(base, "models")
	if err := os.MkdirAll(modelsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	ggufPath := filepath.Join(modelsDir, "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
	mmprojPath := filepath.Join(modelsDir, "mmproj-BF16.gguf")
	if err := os.WriteFile(ggufPath, []byte("gguf"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(mmprojPath, []byte("mmproj"), 0o644); err != nil {
		t.Fatal(err)
	}
	srv.settingsStore.Update(func(st *settings.Settings) {
		st.ModelsDir = modelsDir
	})

	// 1. Create llama.cpp All-Rounder (Vision + Concurrent 2 + 256K) with local mmproj detected.
	lcRec := doJSONReq(t, h, http.MethodPost, "/api/recommendations/create-config", map[string]any{
		"model_id":            "llamacpp-qwen4-35b-a3b",
		"quant_id":            "UD-Q4_K_XL",
		"engine":              "llama.cpp",
		"variant":             "all_rounder",
		"preset":              "win-32gb-5090",
		"download_if_missing": true,
	})
	if lcRec.Code != http.StatusCreated {
		t.Fatalf("create llama.cpp all_rounder = %d %s", lcRec.Code, lcRec.Body.String())
	}
	var lcOut struct {
		Config      config.RunConfig `json:"config"`
		DownloadJob any              `json:"download_job"`
	}
	if err := json.Unmarshal(lcRec.Body.Bytes(), &lcOut); err != nil {
		t.Fatalf("decode llama.cpp all_rounder: %v", err)
	}
	if lcOut.DownloadJob != nil {
		t.Fatalf("expected no download job when both GGUF and mmproj exist locally, got %+v", lcOut.DownloadJob)
	}
	if lcOut.Config.MMProj != mmprojPath || lcOut.Config.Args["parallel"] != float64(2) && lcOut.Config.Args["parallel"] != 2 {
		t.Fatalf("expected mmproj=%q and parallel=2, got mmproj=%q args=%+v", mmprojPath, lcOut.Config.MMProj, lcOut.Config.Args)
	}

	// 2. Create unified Basalt All-Rounder (Vision + Concurrent 2 + 256K).
	bsRec := doJSONReq(t, h, http.MethodPost, "/api/recommendations/create-config", map[string]any{
		"model_id":            "basalt-qwen4-35b-a3b",
		"quant_id":            "NVFP4",
		"engine":              "basalt",
		"variant":             "all_rounder",
		"preset":              "win-32gb-5090",
		"download_if_missing": false,
	})
	if bsRec.Code != http.StatusCreated {
		t.Fatalf("create basalt all_rounder = %d %s", bsRec.Code, bsRec.Body.String())
	}
	var bsOut struct {
		Config config.RunConfig `json:"config"`
	}
	if err := json.Unmarshal(bsRec.Body.Bytes(), &bsOut); err != nil {
		t.Fatalf("decode basalt all_rounder: %v", err)
	}
	if bsOut.Config.Args["vision"] != "dynamic" || bsOut.Config.Args["max-running"] != float64(2) && bsOut.Config.Args["max-running"] != 2 {
		t.Fatalf("expected basalt dynamic vision and max-running=2, got args=%+v", bsOut.Config.Args)
	}

	// 3. UI hides +Vision toggle, renders All-Rounder button, and always switches to Run Config tab after creating.
	idx := doJSONReq(t, h, http.MethodGet, "/", nil).Body.String()
	if !strings.Contains(idx, "Create All-Rounder Config") {
		t.Fatal("expected 'Create All-Rounder Config' in index.html")
	}
	visPos := strings.Index(idx, `id="recVisionToggle"`)
	if visPos < 0 || !strings.Contains(idx[max(0, visPos-200):visPos], "display:none;") {
		t.Fatal("expected recVisionToggle label hidden with display:none;")
	}
	wirePos := strings.Index(idx, "function wireRecCreateButtons")
	if wirePos < 0 || !strings.Contains(idx[wirePos:min(len(idx), wirePos+1100)], "switchTab('config');") {
		t.Fatal("expected wireRecCreateButtons to call switchTab('config') unconditionally")
	}
}
