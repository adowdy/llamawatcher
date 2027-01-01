package config

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

type llamaCppAdapter struct{}

func init() {
	RegisterEngine(&llamaCppAdapter{})
}

func (a *llamaCppAdapter) Info() EngineInfo {
	def := DefaultAppConfig().Defaults
	return EngineInfo{
		ID:                EngineLlamaCpp,
		Name:              "llama.cpp",
		ShortName:         "llama.cpp",
		Description:       "Universal GGUF inference server (CPU, CUDA, Vulkan, Metal, ROCm)",
		ModelExtensions:   []string{".gguf"},
		IsDefault:         true,
		SupportsMMProj:    true,
		DefaultTemplateID: "gemma",
		Defaults: EngineDefaults{
			RuntimeDir: def.RuntimeDir,
			Binary:     def.Binary,
			HealthPath: def.HealthPath,
			Host:       "127.0.0.1",
			Port:       8080,
		},
	}
}

func (a *llamaCppAdapter) DefaultBinary() string {
	return DefaultBinaryName()
}

func (a *llamaCppAdapter) ResolveRuntimeDir(app AppConfig, rc RunConfig) string {
	if dir := strings.TrimSpace(rc.RuntimeDir); dir != "" {
		return ResolveRuntimeDirShorthand(app, EngineLlamaCpp, dir)
	}
	bin := strings.TrimSpace(rc.Binary)
	if bin == "" {
		bin = strings.TrimSpace(app.Defaults.Binary)
	}
	if bin == "" {
		bin = a.DefaultBinary()
	}
	return ResolveDefaultRuntimeDir(app, EngineLlamaCpp, bin, strings.TrimSpace(app.Defaults.RuntimeDir))
}

func (a *llamaCppAdapter) BuildCommand(app AppConfig, rc RunConfig) CommandPreview {
	runtimeDir := a.ResolveRuntimeDir(app, rc)
	binary := strings.TrimSpace(rc.Binary)
	if binary == "" {
		binary = strings.TrimSpace(app.Defaults.Binary)
	}
	if binary == "" {
		binary = a.DefaultBinary()
	}

	exePath := binary
	if runtimeDir != "" && !filepath.IsAbs(binary) {
		exePath = filepath.Join(runtimeDir, binary)
	}

	resolvedModel := ResolveModelPath(app, rc.Model)
	resolvedMMProj := ResolveModelPath(app, rc.MMProj)

	var args []string
	if rc.Host != "" {
		args = append(args, "--host", rc.Host)
	}
	if rc.Port > 0 {
		args = append(args, "--port", fmt.Sprintf("%d", rc.Port))
	}
	if resolvedModel != "" {
		args = append(args, "--model", resolvedModel)
	}
	if resolvedMMProj != "" {
		args = append(args, "--mmproj", resolvedMMProj)
	}
	args = appendMapArgs(args, rc.Args, rc.ExtraArgs)

	var warnings []string
	launchErrors := validateRuntimeAndBinary(runtimeDir, exePath)

	if resolvedModel == "" {
		launchErrors = append(launchErrors, "model path is empty")
	} else if _, err := os.Stat(resolvedModel); err != nil {
		warnings = append(warnings, fmt.Sprintf("model file not found on disk: %s", resolvedModel))
	}

	if resolvedMMProj != "" {
		if _, err := os.Stat(resolvedMMProj); err != nil {
			warnings = append(warnings, fmt.Sprintf("mmproj file not found on disk: %s", resolvedMMProj))
		}
	}

	endpointURL, healthURL := buildEndpointAndHealth(app, rc, "/health")

	return CommandPreview{
		Engine:       EngineLlamaCpp,
		ExePath:      exePath,
		WorkingDir:   runtimeDir,
		Args:         args,
		CommandLine:  formatCommandLine(exePath, args),
		Env:          copyEnvMap(rc.Env),
		HealthURL:    healthURL,
		EndpointURL:  endpointURL,
		Warnings:     warnings,
		LaunchErrors: launchErrors,
	}
}

func (a *llamaCppAdapter) LoadSchema(exePath string) *RuntimeSchema {
	return loadLlamaCppSchema(exePath)
}

func (a *llamaCppAdapter) ValidateArgs(rc RunConfig, schema *RuntimeSchema) []string {
	return validateArgsAgainstSchemaWithMap(rc, schema, shortFlagAliases, "llama-server --help")
}

func (a *llamaCppAdapter) ListTemplates() []ConfigTemplate {
	return []ConfigTemplate{
		{
			ID:          "gemma",
			Engine:      EngineLlamaCpp,
			Name:        "Gemma (3 / 4)",
			Family:      "Gemma",
			Description: "Prefilled with CUDA/GPU offload, flash-attn, quantized KV cache, and recommended Gemma sampling defaults.",
			DefaultName: "Gemma Starter",
			SuggestedID: "gemma-starter",
		},
		{
			ID:          "qwen-moe",
			Engine:      EngineLlamaCpp,
			Name:        "Qwen / Qwen MoE",
			Family:      "Qwen",
			Description: "Large context starter for Qwen dense or MoE GGUFs with Jinja chat templates and MoE offload hints.",
			DefaultName: "Qwen MoE Starter",
			SuggestedID: "qwen-moe-starter",
		},
		{
			ID:          "llama",
			Engine:      EngineLlamaCpp,
			Name:        "Llama 3.x / 4",
			Family:      "Llama",
			Description: "Balanced Llama starter with Jinja tool templates, flash-attn, and standard GPU layer offload.",
			DefaultName: "Llama Starter",
			SuggestedID: "llama-starter",
		},
		{
			ID:          "mistral",
			Engine:      EngineLlamaCpp,
			Name:        "Mistral / Devstral",
			Family:      "Mistral",
			Description: "Coding and instruction starter for Mistral/Devstral models with low-temp deterministic defaults.",
			DefaultName: "Mistral Starter",
			SuggestedID: "mistral-starter",
		},
		{
			ID:          "reasoning",
			Engine:      EngineLlamaCpp,
			Name:        "Reasoning / Thinking",
			Family:      "Reasoning",
			Description: "High-context template with explicit reasoning budget flags for DeepSeek-R1, QwQ, and Qwen3 thinking.",
			DefaultName: "Reasoning Starter",
			SuggestedID: "reasoning-starter",
		},
		{
			ID:          "generic",
			Engine:      EngineLlamaCpp,
			Name:        "Generic CPU / GPU",
			Family:      "General",
			Description: "Minimal cross-platform starter with essential host, port, model, context, GPU, cache, and thread flags.",
			DefaultName: "New Model Config",
			SuggestedID: "new-model",
		},
	}
}

func (a *llamaCppAdapter) RenderTemplateYAML(templateID, displayName, modelsDir string) (string, error) {
	want := strings.ToLower(strings.TrimSpace(templateID))
	if want == "" {
		want = "generic"
	}
	var tpl ConfigTemplate
	found := false
	for _, candidate := range a.ListTemplates() {
		if candidate.ID == want {
			tpl = candidate
			found = true
			break
		}
	}
	if !found {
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
	b.WriteString("  # parallel: 2\n")
	b.WriteString("  # api-key-file: ${secret_file:engine_api_key}\n")
	return b.String(), nil
}

func (a *llamaCppAdapter) MatchesCommand(tokens []string, exeTok string) bool {
	if exeTok != "" {
		base := strings.ToLower(filepath.Base(strings.ReplaceAll(exeTok, `\`, string(filepath.Separator))))
		if strings.Contains(base, "llama") {
			return true
		}
	}
	for _, tok := range tokens {
		low := strings.ToLower(tok)
		if strings.Contains(low, ".gguf") || low == "-ngl" || low == "--n-gpu-layers" || low == "--mmproj" {
			return true
		}
	}
	return false
}

func (a *llamaCppAdapter) ImportCommand(tokens []string, env map[string]string, _ DefaultsConfig, preWarnings []string) (ImportResult, error) {
	if len(tokens) == 0 {
		return ImportResult{}, fmt.Errorf("no llama-server executable or flags found after environment assignments")
	}

	rc := RunConfig{
		Engine:   EngineLlamaCpp,
		Host:     "127.0.0.1",
		Port:     8080,
		Priority: "normal",
		Env:      copyEnvMap(env),
		Args:     map[string]any{},
	}
	warnings := append([]string{}, preWarnings...)

	idx := 0
	if !strings.HasPrefix(tokens[idx], "-") {
		exeTok := tokens[idx]
		idx++
		base := filepath.Base(strings.ReplaceAll(exeTok, `\`, string(filepath.Separator)))
		dir := extractDirPreservingStyle(exeTok)
		lowerBase := strings.ToLower(base)
		if !strings.Contains(lowerBase, "llama") {
			warnings = append(warnings, fmt.Sprintf("executable %q does not look like llama-server; verify binary and runtime_dir", exeTok))
		}
		if dir != "" && dir != "." {
			rc.RuntimeDir = dir
		}
		if base != "" && base != "." {
			rc.Binary = base
		}
	}

	for idx < len(tokens) {
		tok := tokens[idx]
		if tok == ";" {
			idx++
			continue
		}
		if !strings.HasPrefix(tok, "-") || tok == "-" {
			rc.ExtraArgs = append(rc.ExtraArgs, tok)
			warnings = append(warnings, fmt.Sprintf("unexpected positional token %q placed in extra_args", tok))
			idx++
			continue
		}

		key, inlineVal, hasEq := splitFlagToken(tok)
		canonical := normalizeFlagName(key)
		var val string
		hasVal := false
		if hasEq {
			val = inlineVal
			hasVal = true
		} else if idx+1 < len(tokens) && !looksLikeFlag(tokens[idx+1]) && tokens[idx+1] != ";" {
			val = tokens[idx+1]
			hasVal = true
			idx++
		}
		idx++

		switch canonical {
		case "host":
			if !hasVal || strings.TrimSpace(val) == "" {
				warnings = append(warnings, "--host was passed without a value; keeping "+rc.Host)
				continue
			}
			rc.Host = val
		case "port":
			if !hasVal {
				warnings = append(warnings, "--port was passed without a value; keeping 8080")
				continue
			}
			p, perr := strconv.Atoi(val)
			if perr != nil || p < 1 || p > 65535 {
				warnings = append(warnings, fmt.Sprintf("invalid --port %q; keeping default %d", val, rc.Port))
				continue
			}
			rc.Port = p
		case "model":
			if !hasVal || strings.TrimSpace(val) == "" {
				warnings = append(warnings, "--model was passed without a file path")
				continue
			}
			if rc.Model != "" {
				warnings = append(warnings, fmt.Sprintf("--model specified multiple times; using %q", val))
			}
			rc.Model = val
		case "mmproj":
			if !hasVal || strings.TrimSpace(val) == "" {
				warnings = append(warnings, "--mmproj was passed without a file path")
				continue
			}
			rc.MMProj = val
		default:
			if canonical == "" {
				warnings = append(warnings, fmt.Sprintf("ignored malformed flag %q", tok))
				continue
			}
			var typed any = true
			if hasVal {
				typed = parseFlagScalar(canonical, val)
			}
			appendRunConfigArg(rc.Args, canonical, typed)
		}
	}

	if rc.Model == "" {
		if _, hasHF := rc.Args["hf-repo"]; !hasHF {
			warnings = append(warnings, "no --model (-m) path found in command; set model before starting")
		}
	}

	rc.Name = deriveImportedName(rc)
	suggestedID := SlugifyID(rc.Name)

	rawYAML, err := marshalImportedYAML(rc, "# Imported from llama-server CLI command")
	if err != nil {
		return ImportResult{}, err
	}
	rc.RawYAML = rawYAML
	if len(rc.Env) == 0 {
		rc.Env = nil
	}
	if len(rc.Args) == 0 {
		rc.Args = nil
	}
	return ImportResult{
		Config:      rc,
		RawYAML:     rawYAML,
		SuggestedID: suggestedID,
		Warnings:    warnings,
	}, nil
}

func (a *llamaCppAdapter) ExtractContextSize(rc RunConfig) int {
	ctxSize := 32768
	for _, key := range []string{"ctx-size", "--ctx-size", "c", "-c"} {
		if v, ok := rc.Args[key]; ok {
			if n, err := strconv.Atoi(fmt.Sprint(v)); err == nil && n > 0 {
				ctxSize = n
				break
			}
		}
	}
	for _, key := range []string{"parallel", "--parallel", "np", "-np"} {
		if v, ok := rc.Args[key]; ok {
			if p, err := strconv.Atoi(fmt.Sprint(v)); err == nil && p > 1 {
				return ctxSize / p
			}
		}
	}
	return ctxSize
}

func (a *llamaCppAdapter) PreflightWarnings(_ RunConfig, _ []string) []string {
	return nil
}
