package config

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"gopkg.in/yaml.v3"
)

// ConfigTemplate describes a starter run-config blueprint for a model family.
type ConfigTemplate struct {
	ID          string `json:"id"`
	Engine      string `json:"engine"`
	Name        string `json:"name"`
	Family      string `json:"family"`
	Description string `json:"description"`
	DefaultName string `json:"default_name"`
	SuggestedID string `json:"suggested_id"`
}

// ListTemplates returns curated starter templates for the default engine (llama.cpp).
func ListTemplates() []ConfigTemplate {
	return ListTemplatesForEngine(EngineLlamaCpp)
}

// ListTemplatesForEngine returns curated starter templates for a specific engine, or all engines when engineID is "all" or "*".
func ListTemplatesForEngine(engineID string) []ConfigTemplate {
	trimmed := strings.ToLower(strings.TrimSpace(engineID))
	if trimmed == "all" || trimmed == "*" {
		var all []ConfigTemplate
		for _, adapter := range AllEngineAdapters() {
			all = append(all, adapter.ListTemplates()...)
		}
		return all
	}
	adapter, err := ResolveEngine(engineID)
	if err != nil {
		return nil
	}
	return adapter.ListTemplates()
}

// FindTemplate returns a template by ID across registered adapters.
func FindTemplate(id string) (ConfigTemplate, bool) {
	tpl, _, ok := FindTemplateForEngine("", id)
	return tpl, ok
}

// FindTemplateForEngine returns a template and its owning EngineAdapter.
// If engineID is empty, all registered adapters are searched (defaulting to llama.cpp's "generic" when id is empty).
func FindTemplateForEngine(engineID, id string) (ConfigTemplate, EngineAdapter, bool) {
	want := strings.ToLower(strings.TrimSpace(id))
	if strings.TrimSpace(engineID) != "" {
		adapter, err := ResolveEngine(engineID)
		if err != nil {
			return ConfigTemplate{}, nil, false
		}
		if want == "" {
			want = adapter.Info().DefaultTemplateID
			if want == "" {
				want = "generic"
			}
		}
		for _, tpl := range adapter.ListTemplates() {
			if tpl.ID == want {
				return tpl, adapter, true
			}
		}
		return ConfigTemplate{}, nil, false
	}

	if want == "" {
		want = "generic"
	}
	for _, adapter := range AllEngineAdapters() {
		for _, tpl := range adapter.ListTemplates() {
			if tpl.ID == want {
				return tpl, adapter, true
			}
		}
	}
	return ConfigTemplate{}, nil, false
}

// SlugifyID converts an arbitrary display name into a valid config filename ID.
func SlugifyID(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	var b strings.Builder
	prevDash := false
	for _, r := range s {
		isAlnum := (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9')
		if isAlnum {
			b.WriteRune(r)
			prevDash = false
		} else if r == '-' || r == '_' || r == ' ' || r == '.' || r == '/' || r == '\\' {
			if !prevDash && b.Len() > 0 {
				b.WriteRune('-')
				prevDash = true
			}
		}
	}
	out := strings.Trim(b.String(), "-_")
	for strings.HasPrefix(out, "_") {
		out = strings.TrimPrefix(out, "_")
	}
	if out == "" {
		return "new-model"
	}
	if len(out) > 64 {
		out = strings.TrimRight(out[:64], "-_")
	}
	if ValidateID(out) != nil {
		return "new-model"
	}
	return out
}

// NextAvailableID returns a non-colliding config ID in configsDir derived from base.
func NextAvailableID(configsDir, base string) string {
	slug := SlugifyID(base)
	exists := func(id string) bool {
		if _, err := os.Stat(filepath.Join(configsDir, id+".yaml")); err == nil {
			return true
		}
		if _, err := os.Stat(filepath.Join(configsDir, id+".yml")); err == nil {
			return true
		}
		return false
	}
	if !exists(slug) {
		return slug
	}
	for i := 2; i < 1000; i++ {
		candidate := fmt.Sprintf("%s-%d", slug, i)
		if !exists(candidate) {
			return candidate
		}
	}
	return slug + "-copy"
}

// ApplyTemplateDefaults injects a resolved runtime_dir into starter YAML and adapts GPU/CPU flags for CPU-only hosts.
func ApplyTemplateDefaults(rawYAML, runtimeDir string, gpuAvailable bool) string {
	lines := strings.Split(strings.ReplaceAll(rawYAML, "\r\n", "\n"), "\n")

	if trimmedDir := strings.TrimSpace(runtimeDir); trimmedDir != "" {
		hasRuntimeDir := false
		for _, line := range lines {
			if strings.HasPrefix(line, "runtime_dir:") || strings.HasPrefix(line, "runtime_dir :") {
				hasRuntimeDir = true
				break
			}
		}
		if !hasRuntimeDir {
			if scalar, err := formatYAMLScalar(trimmedDir); err == nil {
				insertLine := "runtime_dir: " + scalar
				inserted := false
				out := make([]string, 0, len(lines)+1)
				for _, line := range lines {
					out = append(out, line)
					if !inserted && (strings.HasPrefix(line, "name:") || strings.HasPrefix(line, "name :")) {
						out = append(out, insertLine)
						inserted = true
					}
				}
				if !inserted {
					out = append([]string{insertLine}, out...)
				}
				lines = out
			}
		}
	}

	if !gpuAvailable {
		for i, line := range lines {
			switch {
			case strings.HasPrefix(strings.TrimSpace(line), "n-gpu-layers:"):
				indent := line[:len(line)-len(strings.TrimLeft(line, " \t"))]
				lines[i] = indent + "n-gpu-layers: 0"
			case strings.HasPrefix(strings.TrimSpace(line), "flash-attn:"):
				indent := line[:len(line)-len(strings.TrimLeft(line, " \t"))]
				lines[i] = indent + "flash-attn: off"
			}
		}
	}

	return strings.Join(lines, "\n")
}

// ApplyModelPaths updates or inserts top-level model and optional mmproj fields in starter YAML.
func ApplyModelPaths(rawYAML, modelPath, mmprojPath string) string {
	lines := strings.Split(strings.ReplaceAll(rawYAML, "\r\n", "\n"), "\n")
	setTopLevel := func(key, val string) {
		scalar, err := formatYAMLScalar(val)
		if err != nil {
			return
		}
		targetLine := key + ": " + scalar
		for i, line := range lines {
			trimmed := strings.TrimSpace(line)
			if strings.HasPrefix(line, key+":") || strings.HasPrefix(line, key+" :") ||
				strings.HasPrefix(trimmed, "# "+key+":") {
				lines[i] = targetLine
				return
			}
		}
		lines = append(lines, targetLine)
	}
	if strings.TrimSpace(modelPath) != "" {
		setTopLevel("model", strings.TrimSpace(modelPath))
	}
	if strings.TrimSpace(mmprojPath) != "" {
		setTopLevel("mmproj", strings.TrimSpace(mmprojPath))
	}
	return strings.Join(lines, "\n")
}

// ApplyNetworkAndAuthDefaults updates top-level host/port and optionally wires the engine-appropriate
// managed engine_api_key placeholder (`api-key: ${secret:engine_api_key}` for Strata,
// `api-key-file: ${secret_file:engine_api_key}` for llama.cpp and Basalt) into args:.
func ApplyNetworkAndAuthDefaults(rawYAML, engine, defaultHost string, defaultPort int, attachAPIKey bool) string {
	lines := strings.Split(strings.ReplaceAll(rawYAML, "\r\n", "\n"), "\n")
	eng := NormalizeEngine(engine)

	setTopLevel := func(key, valueLine string) {
		for i, line := range lines {
			if strings.HasPrefix(line, key+":") || strings.HasPrefix(line, key+" :") {
				lines[i] = valueLine
				return
			}
		}
		// Insert before args: if present, otherwise append.
		for i, line := range lines {
			if strings.TrimSpace(line) == "args:" {
				out := make([]string, 0, len(lines)+1)
				out = append(out, lines[:i]...)
				out = append(out, valueLine)
				out = append(out, lines[i:]...)
				lines = out
				return
			}
		}
		lines = append(lines, valueLine)
	}

	if host := strings.TrimSpace(defaultHost); host != "" {
		if scalar, err := formatYAMLScalar(host); err == nil {
			setTopLevel("host", "host: "+scalar)
		}
	}
	if defaultPort > 0 && defaultPort <= 65535 {
		setTopLevel("port", fmt.Sprintf("port: %d", defaultPort))
	}

	if attachAPIKey {
		wantKey := "api-key-file"
		wantLine := "  api-key-file: ${secret_file:engine_api_key}"
		if eng == EngineStrata {
			wantKey = "api-key"
			wantLine = "  api-key: ${secret:engine_api_key}"
		}

		// Find args: block and check whether an api-key / api-key-file is already active or commented.
		argsIdx := -1
		argsEnd := len(lines)
		alreadyActive := false
		commentedIdx := -1
		for i, line := range lines {
			if argsIdx < 0 {
				if strings.TrimSpace(line) == "args:" {
					argsIdx = i
				}
				continue
			}
			trimmed := strings.TrimSpace(line)
			if trimmed != "" && !strings.HasPrefix(trimmed, "#") && !strings.HasPrefix(line, " ") && !strings.HasPrefix(line, "\t") {
				argsEnd = i
				break
			}
			if strings.HasPrefix(trimmed, "api-key:") || strings.HasPrefix(trimmed, "api-key-file:") || strings.HasPrefix(trimmed, "api-key-env:") {
				alreadyActive = true
				break
			}
			if commentedIdx < 0 && (strings.HasPrefix(trimmed, "# "+wantKey+":") || strings.HasPrefix(trimmed, "#"+wantKey+":")) {
				commentedIdx = i
			}
		}

		if !alreadyActive {
			if commentedIdx >= 0 {
				lines[commentedIdx] = wantLine
			} else if argsIdx >= 0 {
				out := make([]string, 0, len(lines)+1)
				out = append(out, lines[:argsEnd]...)
				out = append(out, wantLine)
				out = append(out, lines[argsEnd:]...)
				lines = out
			} else {
				lines = append(lines, "", "args:", wantLine)
			}
		}
	}

	return strings.Join(lines, "\n")
}

// RenderTemplateYAML produces commented starter YAML prefilled with common engine flags.
func RenderTemplateYAML(templateID, displayName, modelsDir string) (string, error) {
	return RenderTemplateYAMLForEngine("", templateID, displayName, modelsDir)
}

// RenderTemplateYAMLForEngine produces starter YAML for a specific engine and template ID.
func RenderTemplateYAMLForEngine(engineID, templateID, displayName, modelsDir string) (string, error) {
	tpl, adapter, ok := FindTemplateForEngine(engineID, templateID)
	if !ok {
		return "", fmt.Errorf("unknown template %q", templateID)
	}
	return adapter.RenderTemplateYAML(tpl.ID, displayName, modelsDir)
}

// RenameRunConfig renames a config's display name and/or its YAML file ID on disk.
func RenameRunConfig(configsDir, oldID, newID, newName string) (RunConfig, error) {
	oldID = strings.TrimSpace(oldID)
	newID = strings.TrimSpace(newID)
	if err := ValidateID(oldID); err != nil {
		return RunConfig{}, err
	}
	if newID == "" {
		newID = oldID
	}
	if err := ValidateID(newID); err != nil {
		return RunConfig{}, err
	}

	oldPath, ext, err := findConfigFile(configsDir, oldID)
	if err != nil {
		return RunConfig{}, err
	}

	if newID != oldID {
		if _, _, existErr := findConfigFile(configsDir, newID); existErr == nil {
			return RunConfig{}, fmt.Errorf("config %q already exists: %w", newID, os.ErrExist)
		}
	}

	rc, err := LoadRunConfigFile(oldPath, oldID)
	if err != nil {
		return RunConfig{}, err
	}

	updatedRaw := rc.RawYAML
	if trimmedName := strings.TrimSpace(newName); trimmedName != "" {
		updatedRaw, err = updateTopLevelYAMLName(updatedRaw, trimmedName)
		if err != nil {
			return RunConfig{}, err
		}
	}

	if _, err := ParseRunConfigYAML(updatedRaw, newID); err != nil {
		return RunConfig{}, fmt.Errorf("invalid updated YAML: %w", err)
	}

	newPath := filepath.Join(configsDir, newID+ext)
	if err := os.WriteFile(newPath, []byte(updatedRaw), 0o644); err != nil {
		return RunConfig{}, fmt.Errorf("write %s: %w", newPath, err)
	}
	if newID != oldID && newPath != oldPath {
		if err := os.Remove(oldPath); err != nil {
			_ = os.Remove(newPath)
			return RunConfig{}, fmt.Errorf("remove old config %s: %w", oldPath, err)
		}
	}
	return LoadRunConfigFile(newPath, newID)
}

func findConfigFile(configsDir, id string) (string, string, error) {
	for _, ext := range []string{".yaml", ".yml"} {
		p := filepath.Join(configsDir, id+ext)
		if _, err := os.Stat(p); err == nil {
			return p, ext, nil
		}
	}
	return "", "", fmt.Errorf("config %q not found: %w", id, os.ErrNotExist)
}

func formatYAMLScalar(v string) (string, error) {
	b, err := yaml.Marshal(v)
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(b)), nil
}

func updateTopLevelYAMLName(rawYAML, newName string) (string, error) {
	scalar, err := formatYAMLScalar(newName)
	if err != nil {
		return "", err
	}
	lines := strings.Split(strings.ReplaceAll(rawYAML, "\r\n", "\n"), "\n")
	replaced := false
	for i, line := range lines {
		if strings.HasPrefix(line, "name:") || strings.HasPrefix(line, "name :") {
			lines[i] = "name: " + scalar
			replaced = true
			break
		}
	}
	if !replaced {
		lines = append([]string{"name: " + scalar}, lines...)
	}
	return strings.Join(lines, "\n"), nil
}

// ErrConfigAlreadyExists reports ID collisions during rename/create operations.
func IsExistsErr(err error) bool {
	return errors.Is(err, os.ErrExist)
}
