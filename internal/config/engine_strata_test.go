package config

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestStrataEngineRegistrationAndNormalization(t *testing.T) {
	for _, alias := range []string{"strata", "Strata", "strata-server", "strata.cmd", "strata.py"} {
		if got := NormalizeEngine(alias); got != EngineStrata {
			t.Fatalf("NormalizeEngine(%q) = %q, want %q", alias, got, EngineStrata)
		}
	}
	adapter, err := ResolveEngine(EngineStrata)
	if err != nil {
		t.Fatalf("ResolveEngine(strata): %v", err)
	}
	info := adapter.Info()
	if info.ID != EngineStrata || info.ShortName != "Strata" || info.SupportsMMProj {
		t.Fatalf("unexpected Strata EngineInfo: %+v", info)
	}
}

func TestStrataBuildCommandBundledPythonForegroundBridge(t *testing.T) {
	tmp := t.TempDir()
	rtDir := filepath.Join(tmp, "runtimes", "strata", "strata-v0.2.45-windows-x86_64")
	pyDir := filepath.Join(rtDir, "python")
	if runtime.GOOS != "windows" {
		pyDir = filepath.Join(rtDir, "python", "bin")
	}
	if err := os.MkdirAll(pyDir, 0o755); err != nil {
		t.Fatal(err)
	}
	pyBin := filepath.Join(pyDir, "python.exe")
	if runtime.GOOS != "windows" {
		pyBin = filepath.Join(pyDir, "python3")
	}
	if err := os.WriteFile(pyBin, []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(rtDir, "strata.py"), []byte("# stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(rtDir, StrataForegroundBridgeFile), []byte(StrataForegroundBridgeScript), 0o644); err != nil {
		t.Fatal(err)
	}

	modelPath := filepath.Join(tmp, "Qwen4-35B-A3B-Compact.strata")
	if err := os.WriteFile(modelPath, []byte("pack"), 0o644); err != nil {
		t.Fatal(err)
	}

	adapter, _ := ResolveEngine(EngineStrata)
	app := DefaultAppConfig()
	rc := RunConfig{
		Engine:     EngineStrata,
		Name:       "Strata Qwen4 Compact",
		RuntimeDir: rtDir,
		Host:       "127.0.0.1",
		Port:       8085,
		Model:      modelPath,
		Args: map[string]any{
			"context":  "64k",
			"parallel": 1,
			"vision":   "off",
			"tune":     "skip",
			"gpu":      0,
		},
	}

	preview := adapter.BuildCommand(app, rc)
	if len(preview.LaunchErrors) != 0 {
		t.Fatalf("unexpected launch errors: %v", preview.LaunchErrors)
	}
	if preview.ExePath != pyBin {
		t.Fatalf("ExePath = %q, want %q", preview.ExePath, pyBin)
	}
	joined := strings.Join(preview.Args, " ")
	for _, want := range []string{
		StrataForegroundBridgeFile,
		"--model-path " + modelPath,
		"--lw-host 127.0.0.1",
		"--access local",
		"--port 8085",
		"--context 64k",
		"--parallel 1",
		"--vision off",
	} {
		if !strings.Contains(joined, want) {
			t.Fatalf("args %q missing %q", joined, want)
		}
	}
	if preview.Env["PYTHONNOUSERSITE"] != "1" || preview.Env["STRATA_DATA_DIR"] == "" {
		t.Fatalf("expected isolated Python env and STRATA_DATA_DIR, got %+v", preview.Env)
	}
}

func TestStrataBuildCommandDirectServeProfile(t *testing.T) {
	tmp := t.TempDir()
	rtDir := filepath.Join(tmp, "strata")
	pyDir := filepath.Join(rtDir, "python")
	if runtime.GOOS != "windows" {
		pyDir = filepath.Join(rtDir, "python", "bin")
	}
	_ = os.MkdirAll(pyDir, 0o755)
	pyBin := filepath.Join(pyDir, "python.exe")
	if runtime.GOOS != "windows" {
		pyBin = filepath.Join(pyDir, "python3")
	}
	_ = os.WriteFile(pyBin, []byte("stub"), 0o755)
	_ = os.WriteFile(filepath.Join(rtDir, "strata.py"), []byte("# stub"), 0o644)
	cfgJSON := filepath.Join(tmp, "strata-qwen4.json")
	_ = os.WriteFile(cfgJSON, []byte("{}"), 0o644)

	adapter, _ := ResolveEngine(EngineStrata)
	preview := adapter.BuildCommand(DefaultAppConfig(), RunConfig{
		Engine:     EngineStrata,
		RuntimeDir: rtDir,
		Host:       "127.0.0.1",
		Port:       8090,
		Args: map[string]any{
			"config":   cfgJSON,
			"parallel": 1,
		},
	})
	if len(preview.LaunchErrors) != 0 {
		t.Fatalf("unexpected launch errors: %v", preview.LaunchErrors)
	}
	joined := strings.Join(preview.Args, " ")
	if !strings.Contains(joined, "strata.py serve") || !strings.Contains(joined, "--config "+cfgJSON) {
		t.Fatalf("expected direct foreground serve args, got: %s", joined)
	}
}

func TestStrataExtractContextSizeAndPreflight(t *testing.T) {
	adapter, _ := ResolveEngine(EngineStrata)
	if got := adapter.ExtractContextSize(RunConfig{Args: map[string]any{"context": "64k"}}); got != 65536 {
		t.Fatalf("ExtractContextSize(64k) = %d, want 65536", got)
	}
	if got := adapter.ExtractContextSize(RunConfig{Args: map[string]any{"context": "128k", "parallel": 2}}); got != 65536 {
		t.Fatalf("ExtractContextSize(128k/2) = %d, want 65536", got)
	}
	if got := adapter.ExtractContextSize(RunConfig{Args: map[string]any{"context": 32768}}); got != 32768 {
		t.Fatalf("ExtractContextSize(32768) = %d, want 32768", got)
	}
	warns := adapter.PreflightWarnings(RunConfig{Host: "0.0.0.0"}, nil)
	if len(warns) == 0 {
		t.Fatalf("expected DNS-rebinding warning for 0.0.0.0 without api-key/STRATA_ALLOWED_HOSTS")
	}
	if w2 := adapter.PreflightWarnings(RunConfig{Host: "0.0.0.0", Args: map[string]any{"api-key": "${secret:engine_api_key}"}}, nil); len(w2) != 0 {
		t.Fatalf("expected no warning when api-key is set, got %v", w2)
	}
}

func TestStrataImportCommandAndTemplates(t *testing.T) {
	res, err := ImportCommand(`strata launch --model-path D:\models\Qwen4-Compact.strata --context 64k --parallel 1 --vision off --port 8086 --no-tui`, DefaultsConfig{})
	if err != nil {
		t.Fatalf("ImportCommand(strata): %v", err)
	}
	if res.Config.Engine != EngineStrata {
		t.Fatalf("imported engine = %q, want %q", res.Config.Engine, EngineStrata)
	}
	if res.Config.Port != 8086 || res.Config.Model != `D:\models\Qwen4-Compact.strata` {
		t.Fatalf("unexpected imported config: %+v", res.Config)
	}
	if _, hasNoTui := res.Config.Args["no-tui"]; hasNoTui {
		t.Fatalf("expected --no-tui to be stripped on import")
	}

	tpls := ListTemplatesForEngine(EngineStrata)
	if len(tpls) < 2 {
		t.Fatalf("expected >=2 strata templates, got %d", len(tpls))
	}
	for _, tpl := range tpls {
		raw, err := RenderTemplateYAMLForEngine(EngineStrata, tpl.ID, "", "/models")
		if err != nil {
			t.Fatalf("RenderTemplateYAMLForEngine(%s): %v", tpl.ID, err)
		}
		rc, err := ParseRunConfigYAML(raw, tpl.SuggestedID)
		if err != nil {
			t.Fatalf("ParseRunConfigYAML(%s): %v", tpl.ID, err)
		}
		if rc.Engine != EngineStrata {
			t.Fatalf("template %s engine = %q, want %q", tpl.ID, rc.Engine, EngineStrata)
		}
	}
}

func TestParseStrataSchema(t *testing.T) {
	serveHelp := `usage: strata serve [-h] --profile CONFIG.json
options:
  --profile CONFIG.json, --config CONFIG.json
  --parallel PARALLEL   requested concurrent engine slots
`
	launchHelp := `usage: strata launch [-h]
options:
  --context SIZE        Context window size
  --vram-reserve-mib N  Target MiB of VRAM to leave free
`
	schema := ParseStrataSchema(serveHelp, launchHelp, "strata 0.2.45 (build 0.1.97)")
	if schema.Version != "strata 0.2.45 (build 0.1.97)" {
		t.Fatalf("unexpected version: %q", schema.Version)
	}
	for _, flag := range []string{"config", "context", "parallel", "vram-reserve-mib", "vram-budget-gib"} {
		if _, ok := schema.Flags[flag]; !ok {
			t.Fatalf("expected flag %q in parsed Strata schema", flag)
		}
	}
}
