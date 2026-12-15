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
