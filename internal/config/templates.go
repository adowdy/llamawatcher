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
	Name        string `json:"name"`
	Family      string `json:"family"`
	Description string `json:"description"`
	DefaultName string `json:"default_name"`
	SuggestedID string `json:"suggested_id"`
}

// ListTemplates returns curated starter templates covering major llama.cpp model families.
func ListTemplates() []ConfigTemplate {
	return []ConfigTemplate{
		{
			ID:          "gemma",
			Name:        "Gemma (3 / 4)",
			Family:      "Gemma",
			Description: "Prefilled with CUDA/GPU offload, flash-attn, quantized KV cache, and recommended Gemma sampling defaults.",
			DefaultName: "Gemma Starter",
			SuggestedID: "gemma-starter",
		},
		{
			ID:          "qwen-moe",
			Name:        "Qwen / Qwen MoE",
			Family:      "Qwen",
			Description: "Large context starter for Qwen dense or MoE GGUFs with Jinja chat templates and MoE offload hints.",
			DefaultName: "Qwen MoE Starter",
			SuggestedID: "qwen-moe-starter",
		},
		{
			ID:          "llama",
			Name:        "Llama 3.x / 4",
			Family:      "Llama",
			Description: "Balanced Llama starter with Jinja tool templates, flash-attn, and standard GPU layer offload.",
			DefaultName: "Llama Starter",
			SuggestedID: "llama-starter",
		},
		{
			ID:          "mistral",
			Name:        "Mistral / Devstral",
			Family:      "Mistral",
			Description: "Coding and instruction starter for Mistral/Devstral models with low-temp deterministic defaults.",
			DefaultName: "Mistral Starter",
			SuggestedID: "mistral-starter",
		},
		{
			ID:          "reasoning",
			Name:        "Reasoning / Thinking",
			Family:      "Reasoning",
			Description: "High-context template with explicit reasoning budget flags for DeepSeek-R1, QwQ, and Qwen3 thinking.",
			DefaultName: "Reasoning Starter",
			SuggestedID: "reasoning-starter",
		},
		{
			ID:          "generic",
			Name:        "Generic CPU / GPU",
			Family:      "General",
			Description: "Minimal cross-platform starter with essential host, port, model, context, GPU, cache, and thread flags.",
			DefaultName: "New Model Config",
			SuggestedID: "new-model",
		},
	}
}

// FindTemplate returns a template by ID, falling back cleanly or returning an error.
func FindTemplate(id string) (ConfigTemplate, bool) {
	want := strings.ToLower(strings.TrimSpace(id))
	if want == "" {
		want = "generic"
	}
	for _, tpl := range ListTemplates() {
		if tpl.ID == want {
			return tpl, true
		}
	}
	return ConfigTemplate{}, false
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

// RenderTemplateYAML produces commented starter YAML prefilled with common llama-server flags.
func RenderTemplateYAML(templateID, displayName, modelsDir string) (string, error) {
	tpl, ok := FindTemplate(templateID)
	if !ok {
		return "", fmt.Errorf("unknown template %q", templateID)
	}
	name := strings.TrimSpace(displayName)
	if name == "" {
		name = tpl.DefaultName
	}

	modelPlaceholder := "models/your-model.gguf"
	if strings.TrimSpace(modelsDir) != "" {
		modelPlaceholder = filepath.Join(strings.TrimSpace(modelsDir), "your-model.gguf")
	}

	var extraComment string
	var extraArgs strings.Builder
	ctxSize := 32768
	ngl := 999
	flashAttn := "on"
	cacheK := "q8_0"
	cacheV := "q8_0"

	switch tpl.ID {
	case "gemma":
		if strings.TrimSpace(modelsDir) != "" {
			modelPlaceholder = filepath.Join(strings.TrimSpace(modelsDir), "gemma-model.gguf")
		} else {
			modelPlaceholder = "models/gemma-model.gguf"
		}
		extraArgs.WriteString("  temp: 1.0\n  top-k: 64\n  top-p: 0.95\n")
	case "qwen-moe":
		ctxSize = 65536
		if strings.TrimSpace(modelsDir) != "" {
			modelPlaceholder = filepath.Join(strings.TrimSpace(modelsDir), "qwen-moe.gguf")
		} else {
			modelPlaceholder = "models/qwen-moe.gguf"
		}
		extraArgs.WriteString("  temp: 0.6\n  top-p: 0.95\n  top-k: 20\n  min-p: 0.0\n")
		extraComment = "  # Uncomment if MoE experts need CPU fallback:\n  # cpu-moe: true\n  # n-cpu-moe: 12\n"
	case "llama":
		if strings.TrimSpace(modelsDir) != "" {
			modelPlaceholder = filepath.Join(strings.TrimSpace(modelsDir), "llama-model.gguf")
		} else {
			modelPlaceholder = "models/llama-model.gguf"
		}
		extraArgs.WriteString("  temp: 0.6\n  top-p: 0.9\n")
	case "mistral":
		if strings.TrimSpace(modelsDir) != "" {
			modelPlaceholder = filepath.Join(strings.TrimSpace(modelsDir), "mistral-model.gguf")
		} else {
			modelPlaceholder = "models/mistral-model.gguf"
		}
		extraArgs.WriteString("  temp: 0.2\n  top-p: 0.95\n")
	case "reasoning":
		ctxSize = 65536
		extraArgs.WriteString("  temp: 0.6\n  top-p: 0.95\n  reasoning-budget: -1\n")
		extraComment = "  # Adjust reasoning-format if needed (e.g. deepseek, none):\n  # reasoning-format: deepseek\n"
	default:
		// generic keeps purely essential hardware & connection flags.
	}

	nameScalar, err := formatYAMLScalar(name)
	if err != nil {
		return "", err
	}
	modelScalar, err := formatYAMLScalar(modelPlaceholder)
	if err != nil {
		return "", err
	}

	var b strings.Builder
	fmt.Fprintf(&b, "# Starter template: %s (%s)\n", tpl.Name, tpl.Family)
	fmt.Fprintf(&b, "name: %s\n", nameScalar)
	b.WriteString("description: \"\"\n")
	b.WriteString("host: 127.0.0.1\n")
	b.WriteString("port: 8080\n")
	fmt.Fprintf(&b, "model: %s\n", modelScalar)
	b.WriteString("# mmproj: \"\" # Optional multimodal projector .gguf\n")
	b.WriteString("priority: normal\n")
	b.WriteString("\nargs:\n")
	fmt.Fprintf(&b, "  ctx-size: %d\n", ctxSize)
	fmt.Fprintf(&b, "  n-gpu-layers: %d\n", ngl)
	fmt.Fprintf(&b, "  flash-attn: %s\n", flashAttn)
	fmt.Fprintf(&b, "  cache-type-k: %s\n", cacheK)
	fmt.Fprintf(&b, "  cache-type-v: %s\n", cacheV)
	b.WriteString("  jinja: true\n")
	b.WriteString("  threads: 8\n")
	if extraArgs.Len() > 0 {
		b.WriteString(extraArgs.String())
	}
	if extraComment != "" {
		b.WriteString(extraComment)
	}
	return b.String(), nil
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
