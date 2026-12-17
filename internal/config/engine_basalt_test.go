package config

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func createStubBasaltBinary(t *testing.T, dir string) string {
	t.Helper()
	binName := "basalt"
	if runtime.GOOS == "windows" {
		binName = "basalt.exe"
	}
	exe := filepath.Join(dir, binName)
	if err := os.WriteFile(exe, []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}
	return exe
}

func TestBasaltBuildCommandPackAndConfig(t *testing.T) {
	dir := t.TempDir()
	exe := createStubBasaltBinary(t, dir)
	packPath := filepath.Join(dir, "qwen3-30b.basalt")
	if err := os.WriteFile(packPath, []byte("pack"), 0o644); err != nil {
		t.Fatal(err)
	}

	app := DefaultAppConfig()
	app.Defaults.EngineRuntimeDirs = map[string]string{EngineBasalt: dir}

	rc := RunConfig{
		Engine: EngineBasalt,
		Name:   "Basalt Qwen",
		Host:   "0.0.0.0",
		Port:   8082,
		Model:  packPath,
		Args: map[string]any{
			"max-context":  65536,
			"kv":           "int8",
			"expert-cache": "auto",
			"gpu-mode":     "peer",
			"ple-io":       "direct",
		},
	}

	preview := BuildCommand(app, rc)
	if preview.Engine != EngineBasalt {
		t.Fatalf("expected Engine=%q, got %q", EngineBasalt, preview.Engine)
	}
	if preview.ExePath != exe {
		t.Fatalf("expected ExePath=%q, got %q", exe, preview.ExePath)
	}
	if len(preview.LaunchErrors) != 0 {
		t.Fatalf("expected 0 launch errors, got %v", preview.LaunchErrors)
	}
	if len(preview.Warnings) != 0 {
		t.Fatalf("expected 0 warnings for valid .basalt pack, got %v", preview.Warnings)
	}
	if len(preview.Args) == 0 || preview.Args[0] != "serve" {
		t.Fatalf("expected first arg 'serve', got %v", preview.Args)
	}

	joined := strings.Join(preview.Args, " ")
	for _, want := range []string{
		"serve --host 0.0.0.0 --port 8082 --model " + packPath,
		"--expert-cache auto",
		"--gpu-mode peer",
		"--kv int8",
		"--max-context 65536",
		"--ple-io direct",
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("expected %q in args %q", want, joined)
		}
	}

	// Using args.config (basalt_config.json) without Model should produce no missing-model launch error.
	cfgJSON := filepath.Join(dir, "basalt_config.json")
	if err := os.WriteFile(cfgJSON, []byte(`{}`), 0o644); err != nil {
		t.Fatal(err)
	}
	cfgRC := RunConfig{
		Engine: EngineBasalt,
		Host:   "127.0.0.1",
		Port:   8080,
		Args: map[string]any{
			"config": "basalt_config.json",
		},
	}
	cfgPreview := BuildCommand(app, cfgRC)
	if len(cfgPreview.LaunchErrors) != 0 || len(cfgPreview.Warnings) != 0 {
		t.Fatalf("expected clean basalt_config.json preview, errors=%v warnings=%v", cfgPreview.LaunchErrors, cfgPreview.Warnings)
	}
}

func TestBasaltMisuseWarningsAndRuntimeDirPrecedence(t *testing.T) {
	defaultDir := t.TempDir()
	overrideDir := t.TempDir()
	createStubBasaltBinary(t, defaultDir)
	createStubBasaltBinary(t, overrideDir)

	app := DefaultAppConfig()
	app.Defaults.EngineRuntimeDirs = map[string]string{EngineBasalt: defaultDir}

	adapter, err := ResolveEngine(EngineBasalt)
	if err != nil {
		t.Fatal(err)
	}
	if got := adapter.ResolveRuntimeDir(app, RunConfig{Engine: EngineBasalt}); got != defaultDir {
		t.Fatalf("ResolveRuntimeDir fallback = %q, want %q", got, defaultDir)
	}
	if got := adapter.ResolveRuntimeDir(app, RunConfig{Engine: EngineBasalt, RuntimeDir: overrideDir}); got != overrideDir {
		t.Fatalf("ResolveRuntimeDir override = %q, want %q", got, overrideDir)
	}

	// .gguf model + mmproj should trigger warnings and omit --mmproj from args.
	badRC := RunConfig{
		Engine: EngineBasalt,
		Host:   "127.0.0.1",
		Port:   8080,
		Model:  filepath.Join(defaultDir, "model.gguf"),
		MMProj: filepath.Join(defaultDir, "mmproj.gguf"),
	}
	preview := BuildCommand(app, badRC)
	joinedArgs := strings.Join(preview.Args, " ")
	if strings.Contains(joinedArgs, "--mmproj") {
		t.Fatalf("did not expect --mmproj passed to basalt CLI: %q", joinedArgs)
	}
	joinedWarn := strings.Join(preview.Warnings, "\n")
	for _, want := range []string{".gguf", "--mmproj"} {
		if !strings.Contains(joinedWarn, want) {
			t.Errorf("expected warning mentioning %q, got:\n%s", want, joinedWarn)
		}
	}

	// Missing both model and args.config must produce a launch error.
	emptyRC := RunConfig{Engine: EngineBasalt, Host: "127.0.0.1", Port: 8080}
	emptyPreview := BuildCommand(app, emptyRC)
	if len(emptyPreview.LaunchErrors) == 0 {
		t.Fatal("expected launch error when both model and args.config are missing")
	}
}

func TestParseBasaltSchemaAndValidation(t *testing.T) {
	listFlags := `[
  "--gpu-mode",
  "--kv",
  "--expert-cache",
  "--vision",
  "--ple-io",
  "--spec",
  "--max-context"
]`
	serveHelp := `Usage: basalt serve [OPTIONS]

Server Options:
  --host HOST             Bind address (default: 127.0.0.1)
  --port PORT             Bind port (default: 8080)
  -m, --model PATH        Path to .basalt model pack
  --config PATH           Path to basalt_config.json
  --gpu-mode MODE         Multi-GPU coordination mode
  --max-context TOKENS    Context window size
`
	schema := ParseBasaltSchema(listFlags, serveHelp, "basalt 0.9.0-blackwell")
	schema.Available = true

	if schema.Engine != EngineBasalt {
		t.Fatalf("expected Engine=%q, got %q", EngineBasalt, schema.Engine)
	}
	if schema.Flags["gpu-mode"] == nil || schema.Flags["gpu-mode"].EnumValues["peer"] == "" {
		t.Fatalf("expected curated gpu-mode enum docs, got %+v", schema.Flags["gpu-mode"])
	}
	if schema.Flags["ple-io"] == nil || schema.Flags["ple-io"].EnumValues["ram"] == "" {
		t.Fatalf("expected curated ple-io enum docs, got %+v", schema.Flags["ple-io"])
	}
	if schema.Flags["vision"] == nil || schema.Flags["vision"].EnumValues["dynamic"] == "" {
		t.Fatalf("expected curated vision enum docs, got %+v", schema.Flags["vision"])
	}
	if schema.Aliases["m"] != "model" {
		t.Fatalf("expected -m alias to map to model, got %+v", schema.Aliases)
	}

	adapter, _ := ResolveEngine(EngineBasalt)
	warnings := adapter.ValidateArgs(RunConfig{
		Engine: EngineBasalt,
		Args: map[string]any{
			"kv":          "int8",
			"gpu-mode":    "split",
			"max-contxt":  65536, // typo!
		},
	}, schema)
	if len(warnings) != 1 || !strings.Contains(warnings[0], `did you mean "max-context"`) {
		t.Fatalf("expected typo suggestion for max-context, got %v", warnings)
	}
}

func TestBlackwellGPUPreflight(t *testing.T) {
	adapter, err := ResolveEngine(EngineBasalt)
	if err != nil {
		t.Fatal(err)
	}

	for _, okName := range []string{"NVIDIA GeForce RTX 5090", "NVIDIA GeForce RTX 5070 Ti", "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "NVIDIA B200"} {
		if !IsBlackwellGPUName(okName) {
			t.Errorf("expected IsBlackwellGPUName(%q) == true", okName)
		}
		if w := adapter.PreflightWarnings(RunConfig{Engine: EngineBasalt}, []string{okName}); len(w) != 0 {
			t.Errorf("unexpected preflight warning for %q: %v", okName, w)
		}
	}

	for _, nonBlackwell := range []string{"NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 3090"} {
		if IsBlackwellGPUName(nonBlackwell) {
			t.Errorf("expected IsBlackwellGPUName(%q) == false", nonBlackwell)
		}
		w := adapter.PreflightWarnings(RunConfig{Engine: EngineBasalt}, []string{nonBlackwell})
		if len(w) != 1 || !strings.Contains(w[0], "Blackwell") {
			t.Errorf("expected Blackwell preflight warning for %q, got %v", nonBlackwell, w)
		}
	}

	// Empty/unavailable GPU telemetry stays silent.
	if w := adapter.PreflightWarnings(RunConfig{Engine: EngineBasalt}, nil); len(w) != 0 {
		t.Errorf("expected no warning when gpuNames is nil, got %v", w)
	}
}

func TestBasaltTemplatesAndCLIImporter(t *testing.T) {
	tpls := ListTemplatesForEngine(EngineBasalt)
	if len(tpls) != 3 {
		t.Fatalf("expected 3 basalt templates, got %d", len(tpls))
	}
	for _, tpl := range tpls {
		raw, err := RenderTemplateYAMLForEngine(EngineBasalt, tpl.ID, tpl.DefaultName, "/models")
		if err != nil {
			t.Fatalf("RenderTemplateYAMLForEngine(%s): %v", tpl.ID, err)
		}
		rc, err := ParseRunConfigYAML(raw, tpl.SuggestedID)
		if err != nil {
			t.Fatalf("ParseRunConfigYAML(%s): %v", tpl.ID, err)
		}
		if rc.Engine != EngineBasalt {
			t.Fatalf("template %s parsed engine=%q, want %q", tpl.ID, rc.Engine, EngineBasalt)
		}
		if !strings.HasSuffix(strings.ToLower(rc.Model), ".basalt") {
			t.Fatalf("template %s expected .basalt model placeholder, got %q", tpl.ID, rc.Model)
		}
	}

	// PowerShell basalt serve import (auto-detected without explicit engine hint).
	psCmd := `& "C:\basalt\basalt.exe" serve --host 0.0.0.0 --port 8088 --model "D:\Models\qwen-coder.basalt" --max-context 131072 --kv fp8 --expert-cache auto --gpu-mode peer --ple-io direct`
	psRes, err := ImportCommand(psCmd, DefaultsConfig{})
	if err != nil {
		t.Fatalf("ImportCommand(PowerShell basalt): %v", err)
	}
	if psRes.Config.Engine != EngineBasalt {
		t.Fatalf("expected auto-detected engine basalt, got %q", psRes.Config.Engine)
	}
	if psRes.Config.RuntimeDir != `C:\basalt` || psRes.Config.Binary != "basalt.exe" {
		t.Fatalf("unexpected runtime dir/bin: %q / %q", psRes.Config.RuntimeDir, psRes.Config.Binary)
	}
	if len(psRes.Config.ExtraArgs) != 0 {
		t.Fatalf("expected 'serve' consumed cleanly without landing in extra_args, got %v", psRes.Config.ExtraArgs)
	}
	if psRes.Config.Args["max-context"] != 131072 || psRes.Config.Args["kv"] != "fp8" {
		t.Fatalf("unexpected args: %+v", psRes.Config.Args)
	}
	if !strings.Contains(psRes.RawYAML, "engine: basalt") {
		t.Fatalf("expected engine: basalt in YAML:\n%s", psRes.RawYAML)
	}

	// Bash basalt serve --config basalt_config.json import.
	bashCmd := `CUDA_VISIBLE_DEVICES=0 /opt/basalt/basalt serve --config /srv/basalt_config.json --kv int8 --vision dynamic`
	bashRes, err := ImportCommand(bashCmd, DefaultsConfig{})
	if err != nil {
		t.Fatalf("ImportCommand(Bash basalt): %v", err)
	}
	if bashRes.Config.Engine != EngineBasalt || len(bashRes.Warnings) != 0 {
		t.Fatalf("expected clean basalt_config.json import, engine=%q warnings=%v", bashRes.Config.Engine, bashRes.Warnings)
	}
	if bashRes.Config.Args["config"] != "/srv/basalt_config.json" {
		t.Fatalf("expected config arg, got %+v", bashRes.Config.Args)
	}
}

func TestBasaltBuildCommandNestedBinSubdir(t *testing.T) {
	dir := t.TempDir()
	binDir := filepath.Join(dir, "bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	exe := createStubBasaltBinary(t, binDir)
	packPath := filepath.Join(dir, "gemma4.basalt")
	if err := os.WriteFile(packPath, []byte("pack"), 0o644); err != nil {
		t.Fatal(err)
	}

	app := DefaultAppConfig()
	rc := RunConfig{
		Engine:     EngineBasalt,
		RuntimeDir: dir,
		Host:       "127.0.0.1",
		Port:       8080,
		Model:      packPath,
	}
	preview := BuildCommand(app, rc)
	if len(preview.LaunchErrors) != 0 {
		t.Fatalf("expected 0 launch errors, got %v", preview.LaunchErrors)
	}
	if preview.ExePath != exe || preview.WorkingDir != dir {
		t.Fatalf("expected ExePath=%q WorkingDir=%q, got ExePath=%q WorkingDir=%q", exe, dir, preview.ExePath, preview.WorkingDir)
	}
}
