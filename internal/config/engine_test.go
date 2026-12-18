package config

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

type stubEngineAdapter struct {
	id string
}

func (s *stubEngineAdapter) Info() EngineInfo {
	return EngineInfo{
		ID:                s.id,
		Name:              "Stub Engine",
		ShortName:         "Stub",
		Description:       "Test stub adapter",
		ModelExtensions:   []string{".stub"},
		IsDefault:         false,
		SupportsMMProj:    false,
		DefaultTemplateID: "stub-default",
		Defaults: EngineDefaults{
			RuntimeDir: "/opt/stub",
			Binary:     "stub-srv",
			HealthPath: "/healthz",
			Host:       "127.0.0.1",
			Port:       9000,
		},
	}
}

func (s *stubEngineAdapter) DefaultBinary() string { return "stub-srv" }

func (s *stubEngineAdapter) ResolveRuntimeDir(_ AppConfig, rc RunConfig) string {
	if strings.TrimSpace(rc.RuntimeDir) != "" {
		return strings.TrimSpace(rc.RuntimeDir)
	}
	return "/opt/stub"
}

func (s *stubEngineAdapter) BuildCommand(app AppConfig, rc RunConfig) CommandPreview {
	endpoint, health := buildEndpointAndHealth(app, rc, "/healthz")
	return CommandPreview{
		Engine:      s.id,
		ExePath:     filepath.Join(s.ResolveRuntimeDir(app, rc), s.DefaultBinary()),
		WorkingDir:  s.ResolveRuntimeDir(app, rc),
		Args:        []string{"serve", "--model", rc.Model},
		CommandLine: "stub-srv serve --model " + rc.Model,
		Env:         copyEnvMap(rc.Env),
		EndpointURL: endpoint,
		HealthURL:   health,
	}
}

func (s *stubEngineAdapter) LoadSchema(exePath string) *RuntimeSchema {
	return &RuntimeSchema{
		Engine:     s.id,
		Executable: exePath,
		Version:    "stub 1.0",
		Available:  true,
		Flags: map[string]*FlagDoc{
			"stub-flag": {Flag: "stub-flag", Description: "stub flag"},
		},
		Aliases: map[string]string{"stub-flag": "stub-flag"},
	}
}

func (s *stubEngineAdapter) ValidateArgs(rc RunConfig, schema *RuntimeSchema) []string {
	return validateArgsAgainstSchemaWithMap(rc, schema, nil, "stub --help")
}

func (s *stubEngineAdapter) ListTemplates() []ConfigTemplate {
	return []ConfigTemplate{
		{
			ID:          "stub-default",
			Engine:      s.id,
			Name:        "Stub Starter",
			Family:      "Stub",
			Description: "Stub template",
			DefaultName: "Stub Model",
			SuggestedID: "stub-model",
		},
	}
}

func (s *stubEngineAdapter) RenderTemplateYAML(templateID, displayName, _ string) (string, error) {
	if templateID != "stub-default" {
		return "", os.ErrNotExist
	}
	return "engine: " + s.id + "\nname: " + displayName + "\nhost: 127.0.0.1\nport: 9000\nmodel: test.stub\n", nil
}

func (s *stubEngineAdapter) MatchesCommand(_ []string, exeTok string) bool {
	return strings.Contains(strings.ToLower(exeTok), s.id)
}

func (s *stubEngineAdapter) ImportCommand(_ []string, env map[string]string, _ DefaultsConfig, preWarnings []string) (ImportResult, error) {
	rc := RunConfig{
		Engine: s.id,
		Name:   "Imported Stub",
		Host:   "127.0.0.1",
		Port:   9000,
		Env:    env,
	}
	raw, err := marshalImportedYAML(rc, "# Imported stub")
	return ImportResult{Config: rc, RawYAML: raw, SuggestedID: "imported-stub", Warnings: preWarnings}, err
}

func (s *stubEngineAdapter) ExtractContextSize(_ RunConfig) int          { return 16384 }
func (s *stubEngineAdapter) PreflightWarnings(_ RunConfig, _ []string) []string { return nil }

func registerTempAdapterForTest(t *testing.T, adapter EngineAdapter) {
	t.Helper()
	engineRegistryMu.Lock()
	origRegistry := make(map[string]EngineAdapter, len(engineRegistry))
	for k, v := range engineRegistry {
		origRegistry[k] = v
	}
	origOrder := append([]string(nil), engineOrder...)
	engineRegistryMu.Unlock()

	t.Cleanup(func() {
		engineRegistryMu.Lock()
		engineRegistry = origRegistry
		engineOrder = origOrder
		engineRegistryMu.Unlock()
	})

	RegisterEngine(adapter)
}

func TestNormalizeEngine(t *testing.T) {
	cases := map[string]string{
		"":              EngineLlamaCpp,
		"  ":            EngineLlamaCpp,
		"llama.cpp":     EngineLlamaCpp,
		"LLAMA.CPP":     EngineLlamaCpp,
		"llamacpp":      EngineLlamaCpp,
		"llama-cpp":     EngineLlamaCpp,
		"llama_cpp":     EngineLlamaCpp,
		"llama-server":  EngineLlamaCpp,
		"Basalt":        "basalt",
		" custom-eng  ": "custom-eng",
	}
	for in, want := range cases {
		if got := NormalizeEngine(in); got != want {
			t.Errorf("NormalizeEngine(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestEngineRegistryOrderAndResolve(t *testing.T) {
	registerTempAdapterForTest(t, &stubEngineAdapter{id: "stub-engine"})

	engines := ListEngines()
	if len(engines) < 2 {
		t.Fatalf("expected at least 2 engines, got %d", len(engines))
	}
	if engines[0].ID != EngineLlamaCpp || !engines[0].IsDefault {
		t.Fatalf("expected llama.cpp first and default, got %+v", engines[0])
	}

	foundStub := false
	for _, info := range engines {
		if info.ID == "stub-engine" {
			foundStub = true
		}
	}
	if !foundStub {
		t.Fatalf("expected stub-engine in ListEngines, got %+v", engines)
	}

	if a, err := ResolveEngine(""); err != nil || a.Info().ID != EngineLlamaCpp {
		t.Fatalf("ResolveEngine(\"\") = (%v, %v), want llama.cpp", a, err)
	}
	if a, err := ResolveEngine("stub-engine"); err != nil || a.Info().ID != "stub-engine" {
		t.Fatalf("ResolveEngine(\"stub-engine\") = (%v, %v)", a, err)
	}
	if _, err := ResolveEngine("does-not-exist"); err == nil {
		t.Fatal("expected error for unknown engine")
	}
}

func TestBuildCommandLegacyAndUnknownEngine(t *testing.T) {
	tmpDir := t.TempDir()
	binName := "llama-server"
	if runtime.GOOS == "windows" {
		binName = "llama-server.exe"
	}
	if err := os.WriteFile(filepath.Join(tmpDir, binName), []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}

	// Legacy YAML without engine: field defaults to llama.cpp.
	rc, err := ParseRunConfigYAML("name: Legacy\nruntime_dir: "+tmpDir+"\nmodel: model.gguf\n", "legacy")
	if err != nil {
		t.Fatal(err)
	}
	if rc.Engine != EngineLlamaCpp {
		t.Fatalf("expected Engine=%q, got %q", EngineLlamaCpp, rc.Engine)
	}
	preview := BuildCommand(DefaultAppConfig(), rc)
	if preview.Engine != EngineLlamaCpp || len(preview.LaunchErrors) != 0 {
		t.Fatalf("unexpected legacy preview: %+v", preview)
	}

	// Unknown engine produces a clean launch error rather than panicking.
	badRC := RunConfig{Engine: "nonexistent-engine", Name: "Bad"}
	badPreview := BuildCommand(DefaultAppConfig(), badRC)
	if len(badPreview.LaunchErrors) == 0 || !strings.Contains(badPreview.LaunchErrors[0], "unknown engine") {
		t.Fatalf("expected unknown engine launch error, got %+v", badPreview.LaunchErrors)
	}
}

func TestTemplatesForEngineAndSchemaCacheKey(t *testing.T) {
	registerTempAdapterForTest(t, &stubEngineAdapter{id: "stub-engine"})

	llamaTpls := ListTemplatesForEngine(EngineLlamaCpp)
	if len(llamaTpls) < 6 {
		t.Fatalf("expected >= 6 llama.cpp templates, got %d", len(llamaTpls))
	}
	for _, tpl := range llamaTpls {
		if tpl.Engine != EngineLlamaCpp {
			t.Fatalf("expected template %s engine=%q, got %q", tpl.ID, EngineLlamaCpp, tpl.Engine)
		}
	}

	stubTpls := ListTemplatesForEngine("stub-engine")
	if len(stubTpls) != 1 || stubTpls[0].ID != "stub-default" {
		t.Fatalf("unexpected stub templates: %+v", stubTpls)
	}

	allTpls := ListTemplatesForEngine("all")
	expectedTotal := 0
	for _, a := range AllEngineAdapters() {
		expectedTotal += len(a.ListTemplates())
	}
	if len(allTpls) != expectedTotal {
		t.Fatalf("expected %d total templates, got %d", expectedTotal, len(allTpls))
	}

	raw, err := RenderTemplateYAMLForEngine("stub-engine", "stub-default", "My Stub", "")
	if err != nil {
		t.Fatalf("RenderTemplateYAMLForEngine: %v", err)
	}
	if !strings.Contains(raw, "engine: stub-engine") {
		t.Fatalf("expected engine: stub-engine in YAML:\n%s", raw)
	}

	k1 := schemaCacheKey(EngineLlamaCpp, `C:\bin\server.exe`)
	k2 := schemaCacheKey("stub-engine", `C:\bin\server.exe`)
	if k1 == k2 {
		t.Fatalf("expected distinct cache keys per engine, both were %q", k1)
	}
}

func TestLlamaCppExtractContextSizePerSlot(t *testing.T) {
	a, err := ResolveEngine(EngineLlamaCpp)
	if err != nil {
		t.Fatalf("ResolveEngine(EngineLlamaCpp): %v", err)
	}
	if got := a.ExtractContextSize(RunConfig{Args: map[string]any{"ctx-size": 262144, "parallel": 2}}); got != 131072 {
		t.Fatalf("ctx-size 262144 parallel 2 = %d, want 131072", got)
	}
	if got := a.ExtractContextSize(RunConfig{Args: map[string]any{"ctx-size": 262144, "parallel": 1}}); got != 262144 {
		t.Fatalf("ctx-size 262144 parallel 1 = %d, want 262144", got)
	}
	if got := a.ExtractContextSize(RunConfig{Args: map[string]any{"ctx-size": 65536}}); got != 65536 {
		t.Fatalf("ctx-size 65536 omitted parallel = %d, want 65536", got)
	}
}
