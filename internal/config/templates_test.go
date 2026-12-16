package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRenderTemplatesAndPrefill(t *testing.T) {
	tpls := ListTemplates()
	if len(tpls) < 6 {
		t.Fatalf("expected >= 6 templates, got %d", len(tpls))
	}

	requiredKeys := []string{"ctx-size", "n-gpu-layers", "flash-attn", "cache-type-k", "cache-type-v", "jinja", "threads"}
	for _, tpl := range tpls {
		raw, err := RenderTemplateYAML(tpl.ID, tpl.DefaultName, "/models")
		if err != nil {
			t.Fatalf("RenderTemplateYAML(%s): %v", tpl.ID, err)
		}
		rc, err := ParseRunConfigYAML(raw, tpl.SuggestedID)
		if err != nil {
			t.Fatalf("ParseRunConfigYAML(%s): %v", tpl.ID, err)
		}
		if rc.Host == "" || rc.Port <= 0 || rc.Model == "" {
			t.Fatalf("template %s missing essential connection/model fields: %+v", tpl.ID, rc)
		}
		for _, k := range requiredKeys {
			if _, ok := rc.Args[k]; !ok {
				t.Fatalf("template %s missing expected arg %q", tpl.ID, k)
			}
		}
	}
}

func TestNextAvailableIDAndRename(t *testing.T) {
	dir := t.TempDir()
	raw, err := RenderTemplateYAML("generic", "Initial Name", "")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := SaveRunConfigYAML(dir, "my-model", raw); err != nil {
		t.Fatal(err)
	}

	if got := NextAvailableID(dir, "My Model"); got != "my-model-2" {
		t.Fatalf("NextAvailableID = %q, want my-model-2", got)
	}

	renamed, err := RenameRunConfig(dir, "my-model", "gemma-custom", "Gemma Custom")
	if err != nil {
		t.Fatalf("RenameRunConfig: %v", err)
	}
	if renamed.ID != "gemma-custom" || renamed.Name != "Gemma Custom" {
		t.Fatalf("unexpected renamed config: %+v", renamed)
	}
	if _, err := os.Stat(filepath.Join(dir, "my-model.yaml")); !os.IsNotExist(err) {
		t.Fatalf("expected old file removed, stat err = %v", err)
	}
	if !strings.Contains(renamed.RawYAML, "name: Gemma Custom") {
		t.Fatalf("expected updated name line in YAML:\n%s", renamed.RawYAML)
	}
	if !strings.Contains(renamed.RawYAML, "# Starter template:") {
		t.Fatalf("expected YAML comments preserved:\n%s", renamed.RawYAML)
	}
}

func TestApplyTemplateDefaults(t *testing.T) {
	raw, err := RenderTemplateYAMLForEngine(EngineLlamaCpp, "gemma", "Gemma Local", "/models")
	if err != nil {
		t.Fatal(err)
	}

	// With GPU available and runtimeDir provided: injects runtime_dir while keeping GPU flags.
	withGPU := ApplyTemplateDefaults(raw, `C:\runtimes\llama-b13355`, true)
	rcGPU, err := ParseRunConfigYAML(withGPU, "gemma-gpu")
	if err != nil {
		t.Fatal(err)
	}
	if rcGPU.RuntimeDir != `C:\runtimes\llama-b13355` {
		t.Fatalf("expected RuntimeDir injected, got %q\n%s", rcGPU.RuntimeDir, withGPU)
	}
	if rcGPU.Args["n-gpu-layers"] != 999 || rcGPU.Args["flash-attn"] != "on" {
		t.Fatalf("expected GPU flags preserved, got %+v", rcGPU.Args)
	}

	// CPU-only host: sets n-gpu-layers: 0 and flash-attn: off.
	cpuOnly := ApplyTemplateDefaults(raw, "/opt/llama-cpu", false)
	rcCPU, err := ParseRunConfigYAML(cpuOnly, "gemma-cpu")
	if err != nil {
		t.Fatal(err)
	}
	if rcCPU.RuntimeDir != "/opt/llama-cpu" {
		t.Fatalf("expected RuntimeDir=/opt/llama-cpu, got %q", rcCPU.RuntimeDir)
	}
	if rcCPU.Args["n-gpu-layers"] != 0 || rcCPU.Args["flash-attn"] != "off" {
		t.Fatalf("expected CPU fallback flags, got %+v", rcCPU.Args)
	}
}

func TestExampleBasaltQwenConfigParsesAndBuilds(t *testing.T) {
	p := filepath.Join("..", "..", "configs", "examples", "qwen4-35b-a3b-basalt.yaml")
	rc, err := LoadRunConfigFile(p, "qwen4-35b-a3b-basalt")
	if err != nil {
		t.Fatalf("LoadRunConfigFile(%s): %v", p, err)
	}
	if rc.Engine != EngineBasalt {
		t.Fatalf("expected engine=%q, got %q", EngineBasalt, rc.Engine)
	}
	preview := BuildCommand(DefaultAppConfig(), rc)
	if preview.Engine != EngineBasalt || len(preview.Args) == 0 || preview.Args[0] != "serve" {
		t.Fatalf("unexpected Basalt command preview: %+v", preview)
	}
	if !strings.Contains(preview.CommandLine, "--max-context 131072") || !strings.Contains(preview.CommandLine, "--kv int8") {
		t.Fatalf("expected Basalt MoE flags in %q", preview.CommandLine)
	}
}
