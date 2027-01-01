package config

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"
)

const EngineBasalt = "basalt"

type basaltAdapter struct{}

func init() {
	RegisterEngine(&basaltAdapter{})
}

func defaultBasaltBinary() string {
	if runtime.GOOS == "windows" {
		return "basalt.exe"
	}
	return "basalt"
}

func defaultBasaltRuntimeDir() string {
	if runtime.GOOS == "windows" {
		if local := strings.TrimSpace(os.Getenv("LOCALAPPDATA")); local != "" {
			return filepath.Join(local, "LlamaWatcher", "runtimes", "basalt")
		}
		return `C:\basalt`
	}
	return "/usr/local/bin"
}

func (a *basaltAdapter) Info() EngineInfo {
	return EngineInfo{
		ID:                EngineBasalt,
		Name:              "Basalt (RTX 50-series)",
		ShortName:         "Basalt",
		Description:       "NVIDIA Blackwell (RTX 50-series / SM 120) inference engine for .basalt model packs.",
		ModelExtensions:   []string{".basalt"},
		HardwareNote:      "Requires an NVIDIA Blackwell GPU (RTX 50-series / RTX PRO Blackwell / SM 120+). Uses .basalt model packs rather than .gguf files.",
		IsDefault:         false,
		SupportsMMProj:    false,
		DefaultTemplateID: "basalt-moe",
		Defaults: EngineDefaults{
			RuntimeDir: defaultBasaltRuntimeDir(),
			Binary:     defaultBasaltBinary(),
			HealthPath: "/health",
			Host:       "127.0.0.1",
			Port:       8080,
		},
	}
}

func (a *basaltAdapter) DefaultBinary() string {
	return defaultBasaltBinary()
}

func (a *basaltAdapter) ResolveRuntimeDir(app AppConfig, rc RunConfig) string {
	if dir := strings.TrimSpace(rc.RuntimeDir); dir != "" {
		return ResolveRuntimeDirShorthand(app, EngineBasalt, dir)
	}
	fallback := defaultBasaltRuntimeDir()
	if app.Defaults.EngineRuntimeDirs != nil {
		if dir := strings.TrimSpace(app.Defaults.EngineRuntimeDirs[EngineBasalt]); dir != "" {
			fallback = dir
		}
	}
	bin := strings.TrimSpace(rc.Binary)
	if bin == "" {
		bin = a.DefaultBinary()
	}
	return ResolveDefaultRuntimeDir(app, EngineBasalt, bin, fallback)
}

func (a *basaltAdapter) BuildCommand(app AppConfig, rc RunConfig) CommandPreview {
	runtimeDir := a.ResolveRuntimeDir(app, rc)
	binary := strings.TrimSpace(rc.Binary)
	if binary == "" {
		binary = a.DefaultBinary()
	}

	exePath := binary
	if runtimeDir != "" && !filepath.IsAbs(binary) {
		direct := filepath.Join(runtimeDir, binary)
		nested := filepath.Join(runtimeDir, "bin", binary)
		if info, statErr := os.Stat(direct); statErr == nil && !info.IsDir() {
			exePath = direct
		} else if info, statErr := os.Stat(nested); statErr == nil && !info.IsDir() {
			exePath = nested
		} else {
			exePath = direct
		}
	}

	args := []string{"serve"}
	if rc.Host != "" {
		args = append(args, "--host", rc.Host)
	}
	if rc.Port > 0 {
		args = append(args, "--port", fmt.Sprintf("%d", rc.Port))
	}

	configPath := extractArgString(rc.Args, "config", "--config")
	hasConfigFile := configPath != ""

	var warnings []string
	launchErrors := validateRuntimeAndBinary(runtimeDir, exePath)

	resolvedModel := ResolveModelPath(app, rc.Model)
	if resolvedModel != "" {
		args = append(args, "--model", resolvedModel)
		lowModel := strings.ToLower(resolvedModel)
		switch {
		case strings.HasSuffix(lowModel, ".gguf"):
			warnings = append(warnings, "Basalt does not run .gguf files directly; convert to a .basalt pack first or switch engine to llama.cpp")
		case !strings.HasSuffix(lowModel, ".basalt"):
			warnings = append(warnings, fmt.Sprintf("Basalt expects a .basalt model pack path (got %q)", filepath.Base(resolvedModel)))
		}
		if _, err := os.Stat(resolvedModel); err != nil {
			warnings = append(warnings, fmt.Sprintf("model pack not found on disk: %s", resolvedModel))
		}
	} else if !hasConfigFile {
		launchErrors = append(launchErrors, "model path (.basalt) or args.config (basalt_config.json) is required")
	}

	if hasConfigFile {
		if !statMaybeRelative(configPath, runtimeDir) {
			warnings = append(warnings, fmt.Sprintf("basalt config file not found on disk: %s", configPath))
		}
	}

	if strings.TrimSpace(rc.MMProj) != "" {
		warnings = append(warnings, "Basalt does not use --mmproj (vision encoders are embedded in .basalt packs; configure args.vision instead)")
	}

	args = appendMapArgs(args, rc.Args, rc.ExtraArgs)
	endpointURL, healthURL := buildEndpointAndHealth(app, rc, "/health")

	return CommandPreview{
		Engine:       EngineBasalt,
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

func extractArgString(argMap map[string]any, keys ...string) string {
	for _, k := range keys {
		if v, ok := argMap[k]; ok && v != nil {
			if s := strings.TrimSpace(fmt.Sprint(v)); s != "" {
				return s
			}
		}
	}
	return ""
}

func statMaybeRelative(p, runtimeDir string) bool {
	if _, err := os.Stat(p); err == nil {
		return true
	}
	if !filepath.IsAbs(p) && runtimeDir != "" {
		if _, err := os.Stat(filepath.Join(runtimeDir, p)); err == nil {
			return true
		}
	}
	return false
}

func (a *basaltAdapter) LoadSchema(exePath string) *RuntimeSchema {
	resolved, info, err := resolveExecutableStat(exePath)
	if err != nil {
		return &RuntimeSchema{
			Engine:     EngineBasalt,
			Executable: resolved,
			Available:  false,
			Error:      err.Error(),
			EnumDocs:   basaltEnumDocs(),
		}
	}

	mtime := info.ModTime().UnixNano()
	size := info.Size()
	if cached, ok := getCachedSchema(EngineBasalt, resolved, size, mtime); ok {
		return cached
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	verOut := runHiddenOutput(ctx, resolved, "--version")
	listFlagsOut := runHiddenOutput(ctx, resolved, "--list-flags")
	serveHelpOut := runHiddenOutput(ctx, resolved, "serve", "--help")
	if strings.TrimSpace(listFlagsOut) == "" && strings.TrimSpace(serveHelpOut) == "" {
		return &RuntimeSchema{
			Engine:     EngineBasalt,
			Executable: resolved,
			Version:    firstNonEmptyLine(verOut),
			Available:  false,
			Error:      "basalt --list-flags and serve --help produced empty output",
			EnumDocs:   basaltEnumDocs(),
		}
	}

	schema := ParseBasaltSchema(listFlagsOut, serveHelpOut, verOut)
	schema.Engine = EngineBasalt
	schema.Executable = resolved
	schema.Available = true

	putCachedSchema(EngineBasalt, resolved, size, mtime, schema)
	return schema
}

// ParseBasaltSchema merges `basalt --list-flags`, `basalt serve --help`, and `--version` with curated Basalt enum docs.
func ParseBasaltSchema(listFlagsText, serveHelpText, versionText string) *RuntimeSchema {
	enumDocs := basaltEnumDocs()
	schema := &RuntimeSchema{
		Engine:   EngineBasalt,
		Version:  firstNonEmptyLine(versionText),
		Flags:    map[string]*FlagDoc{},
		Aliases:  map[string]string{},
		EnumDocs: enumDocs,
	}

	addOrMergeFlag := func(doc FlagDoc) {
		if doc.Flag == "" {
			return
		}
		if enums, ok := enumDocs[doc.Flag]; ok {
			doc.EnumValues = enums
		}
		if curated, ok := basaltCuratedFlagDocs()[doc.Flag]; ok {
			if strings.TrimSpace(doc.Description) == "" {
				doc.Description = curated.Description
			}
			if strings.TrimSpace(doc.ValueHint) == "" {
				doc.ValueHint = curated.ValueHint
			}
			if strings.TrimSpace(doc.Section) == "" {
				doc.Section = curated.Section
			}
		}

		existing, exists := schema.Flags[doc.Flag]
		if !exists {
			cp := doc
			schema.Flags[doc.Flag] = &cp
		} else {
			if strings.TrimSpace(existing.Description) == "" && strings.TrimSpace(doc.Description) != "" {
				existing.Description = doc.Description
			}
			if strings.TrimSpace(existing.ValueHint) == "" && strings.TrimSpace(doc.ValueHint) != "" {
				existing.ValueHint = doc.ValueHint
			}
			if strings.TrimSpace(existing.Section) == "" && strings.TrimSpace(doc.Section) != "" {
				existing.Section = doc.Section
			}
			if len(existing.EnumValues) == 0 && len(doc.EnumValues) > 0 {
				existing.EnumValues = doc.EnumValues
			}
			seen := make(map[string]bool, len(existing.Aliases))
			for _, a := range existing.Aliases {
				seen[a] = true
			}
			for _, a := range doc.Aliases {
				if a != "" && a != existing.Flag && !seen[a] {
					existing.Aliases = append(existing.Aliases, a)
					seen[a] = true
				}
			}
		}

		schema.Aliases[doc.Flag] = doc.Flag
		for _, a := range schema.Flags[doc.Flag].Aliases {
			schema.Aliases[a] = doc.Flag
		}
	}

	// 1. Parse `basalt serve --help` (supports both column-0 and indented flag lines).
	for _, doc := range parseBasaltServeHelp(serveHelpText) {
		addOrMergeFlag(doc)
	}

	// 2. Parse `basalt --list-flags` (JSON or plain lines).
	for _, doc := range parseBasaltListFlags(listFlagsText) {
		addOrMergeFlag(doc)
	}

	keys := make([]string, 0, len(schema.Flags))
	for k := range schema.Flags {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	schema.FlagList = make([]FlagDoc, 0, len(keys))
	for _, k := range keys {
		schema.FlagList = append(schema.FlagList, *schema.Flags[k])
	}
	return schema
}

func parseBasaltServeHelp(helpText string) []FlagDoc {
	var docs []FlagDoc
	lines := strings.Split(strings.ReplaceAll(helpText, "\r\n", "\n"), "\n")
	section := ""
	var current *FlagDoc

	flush := func() {
		if current != nil && current.Flag != "" {
			current.Description = strings.TrimSpace(current.Description)
			docs = append(docs, *current)
		}
		current = nil
	}

	for _, rawLine := range lines {
		trimmed := strings.TrimSpace(rawLine)
		if trimmed == "" {
			continue
		}
		if strings.HasPrefix(trimmed, "-----") || (strings.HasSuffix(trimmed, ":") && !strings.HasPrefix(trimmed, "-")) {
			flush()
			section = strings.TrimSpace(strings.TrimSuffix(strings.Trim(trimmed, "-"), ":"))
			continue
		}
		if strings.HasPrefix(trimmed, "-") {
			flush()
			spec, desc := splitHelpSpecAndDesc(trimmed)
			doc := parseFlagSpec(spec, section)
			if doc.Flag == "" {
				continue
			}
			doc.Description = desc
			current = &doc
			continue
		}
		if current != nil && (strings.HasPrefix(rawLine, " ") || strings.HasPrefix(rawLine, "\t")) {
			if current.Description == "" {
				current.Description = trimmed
			} else {
				current.Description += " " + trimmed
			}
		}
	}
	flush()
	return docs
}

func parseBasaltListFlags(listFlagsText string) []FlagDoc {
	trimmed := strings.TrimSpace(listFlagsText)
	if trimmed == "" {
		return nil
	}

	var docs []FlagDoc
	// Support JSON array of strings/objects or JSON map.
	if strings.HasPrefix(trimmed, "[") {
		var strList []string
		if json.Unmarshal([]byte(trimmed), &strList) == nil && len(strList) > 0 {
			for _, item := range strList {
				if doc := parseFlagSpec(item, ""); doc.Flag != "" {
					docs = append(docs, doc)
				}
			}
			return docs
		}
		var objList []struct {
			Flag        string   `json:"flag"`
			Name        string   `json:"name"`
			Aliases     []string `json:"aliases"`
			ValueHint   string   `json:"value_hint"`
			Description string   `json:"description"`
			Section     string   `json:"section"`
		}
		if json.Unmarshal([]byte(trimmed), &objList) == nil && len(objList) > 0 {
			for _, item := range objList {
				name := strings.TrimLeft(strings.TrimSpace(item.Flag), "-")
				if name == "" {
					name = strings.TrimLeft(strings.TrimSpace(item.Name), "-")
				}
				if name == "" {
					continue
				}
				var aliases []string
				for _, a := range item.Aliases {
					if ca := strings.TrimLeft(strings.TrimSpace(a), "-"); ca != "" && ca != name {
						aliases = append(aliases, ca)
					}
				}
				docs = append(docs, FlagDoc{
					Flag:        name,
					Aliases:     aliases,
					ValueHint:   item.ValueHint,
					Description: item.Description,
					Section:     item.Section,
				})
			}
			return docs
		}
	}

	if strings.HasPrefix(trimmed, "{") {
		var objMap map[string]any
		if json.Unmarshal([]byte(trimmed), &objMap) == nil && len(objMap) > 0 {
			for k, v := range objMap {
				name := strings.TrimLeft(strings.TrimSpace(k), "-")
				if name == "" {
					continue
				}
				desc := ""
				if s, ok := v.(string); ok {
					desc = s
				}
				docs = append(docs, FlagDoc{Flag: name, Description: desc})
			}
			return docs
		}
	}

	// Plain text lines (e.g. "--max-context <N>   Max context window" or whitespace-separated "--flag").
	for _, rawLine := range strings.Split(strings.ReplaceAll(trimmed, "\r\n", "\n"), "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" || !strings.Contains(line, "-") {
			continue
		}
		if strings.HasPrefix(line, "-") {
			spec, desc := splitHelpSpecAndDesc(line)
			// Handle space-separated list of flags on a single line ("--kv --vision --spec").
			if desc == "" && strings.Count(spec, "--") > 1 && !strings.Contains(spec, ",") {
				for _, tok := range strings.Fields(spec) {
					if strings.HasPrefix(tok, "-") {
						if doc := parseFlagSpec(tok, ""); doc.Flag != "" {
							docs = append(docs, doc)
						}
					}
				}
				continue
			}
			if doc := parseFlagSpec(spec, ""); doc.Flag != "" {
				doc.Description = desc
				docs = append(docs, doc)
			}
		}
	}
	return docs
}

var basaltShortAliases = map[string]string{
	"m": "model",
}

func (a *basaltAdapter) ValidateArgs(rc RunConfig, schema *RuntimeSchema) []string {
	return validateArgsAgainstSchemaWithMap(rc, schema, basaltShortAliases, "Basalt --list-flags / serve --help")
}

func basaltCuratedFlagDocs() map[string]FlagDoc {
	return map[string]FlagDoc{
		"gpu-mode": {
			Flag:        "gpu-mode",
			ValueHint:   "MODE",
			Section:     "Multi-GPU",
			Description: "Controls how multiple Blackwell GPUs collaborate (peer, split, pool, or none).",
		},
		"kv": {
			Flag:        "kv",
			ValueHint:   "DTYPE",
			Section:     "Memory & Cache",
			Description: "Sets KV cache precision/quantization format (bf16, fp16, int8, fp8) to trade VRAM for longer contexts.",
		},
		"expert-cache": {
			Flag:        "expert-cache",
			ValueHint:   "SLOTS|auto|off",
			Section:     "MoE",
			Description: "Sets per-layer MoE expert VRAM cache slot budget or auto-sizes from available VRAM.",
		},
		"vision": {
			Flag:        "vision",
			ValueHint:   "MODE",
			Section:     "Multimodal",
			Description: "Controls how embedded vision encoders in .basalt packs are loaded into VRAM (dynamic, on, off, resident).",
		},
		"ple-io": {
			Flag:        "ple-io",
			ValueHint:   "MODE",
			Section:     "I/O & Look-Ahead",
			Description: "Configures Predictive Look-Ahead (PLE / Engram) table I/O (direct disk streaming vs. locked system RAM).",
		},
		"spec": {
			Flag:        "spec",
			ValueHint:   "MODE|N",
			Section:     "Speculative Decoding",
			Description: "Configures speculative decoding / multi-token prediction strategy or draft token budget.",
		},
		"max-context": {
			Flag:        "max-context",
			ValueHint:   "TOKENS",
			Section:     "Context",
			Description: "Sets the maximum context window (in tokens) reserved in Basalt's KV pool (e.g. 32768, 65536, 131072, 262144).",
		},
	}
}

func basaltEnumDocs() map[string]map[string]string {
	return map[string]map[string]string{
		"gpu-mode": {
			"peer":  "Primary GPU executes every layer while peer GPUs assist with experts and prompt stages.",
			"split": "Divides sequential transformer layers across selected GPUs.",
			"pool":  "Manages independent worker GPU pools for concurrent server throughput.",
			"none":  "Run on a single GPU without multi-GPU coordination.",
		},
		"kv": {
			"bf16": "Full 16-bit brain float KV cache (baseline Blackwell precision).",
			"fp16": "Standard 16-bit IEEE float KV cache.",
			"int8": "8-bit quantized KV cache (~50% VRAM savings for long contexts and higher concurrency).",
			"fp8":  "FP8 quantized KV cache leveraging Blackwell Tensor Core precision (~50% VRAM reduction).",
		},
		"expert-cache": {
			"auto": "Automatically size per-layer MoE expert cache slots based on free VRAM after weight/KV allocation.",
			"off":  "Disable VRAM expert caching (stream non-resident experts as needed).",
			"0":    "Zero cached expert slots in VRAM.",
		},
		"vision": {
			"dynamic":  "Consume zero VRAM while idle; temporarily borrow expert cache slots when an image arrives.",
			"on":       "Keep the embedded vision encoder enabled in VRAM.",
			"off":      "Disable multimodal vision processing to reserve maximum VRAM for text context.",
			"resident": "Pin the vision encoder permanently in VRAM for lowest first-image latency.",
		},
		"ple-io": {
			"direct": "Stream PLE / Engram rows on demand from disk/file cache, minimizing host RAM footprint.",
			"ram":    "Pre-stage and lock the PLE table in host RAM (with large pages where available) for faster prefill.",
		},
		"spec": {
			"auto": "Automatically select speculative decoding / MTP strategy supported by the loaded .basalt pack.",
			"off":  "Disable speculative decoding.",
			"none": "Disable speculative decoding.",
		},
		"max-context": {
			"32768":  "32K token context window (balanced memory footprint).",
			"65536":  "64K token context window (recommended for coding/agent sessions).",
			"131072": "128K token context window (long documents / multi-file repos).",
			"262144": "256K token context window (pair with --kv int8 or fp8 to conserve VRAM).",
		},
	}
}

// IsBlackwellGPUName reports whether a GPU name matches NVIDIA Blackwell (RTX 50-series / RTX PRO Blackwell / SM 120+).
func IsBlackwellGPUName(name string) bool {
	low := strings.ToLower(strings.TrimSpace(name))
	if low == "" {
		return false
	}
	blackwellMarkers := []string{
		"rtx 50",
		"blackwell",
		"rtx pro 6000",
		"rtx pro 5000",
		"rtx pro 4500",
		"rtx pro 4000",
		"b100",
		"b200",
		"gb200",
		"gb300",
		"gb10",
	}
	for _, marker := range blackwellMarkers {
		if strings.Contains(low, marker) {
			return true
		}
	}
	return false
}

func (a *basaltAdapter) PreflightWarnings(_ RunConfig, gpuNames []string) []string {
	if len(gpuNames) == 0 {
		return nil
	}
	for _, name := range gpuNames {
		if IsBlackwellGPUName(name) {
			return nil
		}
	}
	return []string{
		fmt.Sprintf("Basalt requires an NVIDIA Blackwell (RTX 50-series / SM 120) GPU; detected GPU(s): %s", strings.Join(gpuNames, ", ")),
	}
}

func (a *basaltAdapter) ListTemplates() []ConfigTemplate {
	return []ConfigTemplate{
		{
			ID:          "basalt-moe",
			Engine:      EngineBasalt,
			Name:        "Basalt MoE (Blackwell)",
			Family:      "Basalt MoE",
			Description: "RTX 50-series MoE starter with auto expert-cache, int8 KV cache, and PLE streaming.",
			DefaultName: "Basalt MoE Starter",
			SuggestedID: "basalt-moe-starter",
		},
		{
			ID:          "basalt-dense",
			Engine:      EngineBasalt,
			Name:        "Basalt Dense (Blackwell)",
			Family:      "Basalt Dense",
			Description: "High-speed Blackwell starter for dense .basalt packs with bf16/int8 KV and speculative decoding hints.",
			DefaultName: "Basalt Dense Starter",
			SuggestedID: "basalt-dense-starter",
		},
		{
			ID:          "basalt-vision",
			Engine:      EngineBasalt,
			Name:        "Basalt Vision (Dynamic)",
			Family:      "Basalt Vision",
			Description: "Multimodal .basalt starter with zero-idle-VRAM dynamic vision encoder loading.",
			DefaultName: "Basalt Vision Starter",
			SuggestedID: "basalt-vision-starter",
		},
	}
}

func (a *basaltAdapter) RenderTemplateYAML(templateID, displayName, modelsDir string) (string, error) {
	want := strings.ToLower(strings.TrimSpace(templateID))
	if want == "" {
		want = "basalt-moe"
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
		return "", fmt.Errorf("unknown basalt template %q", templateID)
	}
	name := strings.TrimSpace(displayName)
	if name == "" {
		name = tpl.DefaultName
	}

	modelFile := "model.basalt"
	var argsBlock strings.Builder
	switch tpl.ID {
	case "basalt-dense":
		modelFile = "dense-model.basalt"
		argsBlock.WriteString("  # gpu: 0\n")
		argsBlock.WriteString("  max-context: 65536\n")
		argsBlock.WriteString("  kv: int8\n")
		argsBlock.WriteString("  checkpoint-pool-mib: 512\n")
		argsBlock.WriteString("  prompt-cache: 2\n")
		argsBlock.WriteString("  ram-reserve-mib: 1024\n")
		argsBlock.WriteString("  fit-max-tokens: true\n")
		argsBlock.WriteString("  # spec: 3\n")
		argsBlock.WriteString("  # config: basalt_config.json\n")
	case "basalt-vision":
		modelFile = "vision-model.basalt"
		argsBlock.WriteString("  # gpu: 0\n")
		argsBlock.WriteString("  max-context: 65536\n")
		argsBlock.WriteString("  kv: int8\n")
		argsBlock.WriteString("  vision: dynamic\n")
		argsBlock.WriteString("  expert-cache: auto\n")
		argsBlock.WriteString("  checkpoint-pool-mib: 512\n")
		argsBlock.WriteString("  prompt-cache: 2\n")
		argsBlock.WriteString("  ram-reserve-mib: 1024\n")
		argsBlock.WriteString("  fit-max-tokens: true\n")
	default: // basalt-moe
		modelFile = "moe-model.basalt"
		argsBlock.WriteString("  # gpu: 0\n")
		argsBlock.WriteString("  max-context: 65536\n")
		argsBlock.WriteString("  kv: int8\n")
		argsBlock.WriteString("  expert-cache: auto\n")
		argsBlock.WriteString("  # mmap-experts: true  # Flash-Next/Qwen4 only: avoids locking ~9-11 GiB host RAM when all experts fit in VRAM\n")
		argsBlock.WriteString("  ple-io: direct\n")
		argsBlock.WriteString("  checkpoint-pool-mib: 512\n")
		argsBlock.WriteString("  prompt-cache: 2\n")
		argsBlock.WriteString("  ram-reserve-mib: 1024\n")
		argsBlock.WriteString("  fit-max-tokens: true\n")
		argsBlock.WriteString("  # spec: 3\n")
		argsBlock.WriteString("  # config: basalt_config.json\n")
	}

	modelPlaceholder := filepath.Join("models", modelFile)
	if strings.TrimSpace(modelsDir) != "" {
		modelPlaceholder = filepath.Join(strings.TrimSpace(modelsDir), modelFile)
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
	fmt.Fprintf(&b, "engine: %s\n", EngineBasalt)
	fmt.Fprintf(&b, "name: %s\n", nameScalar)
	b.WriteString("description: \"\"\n")
	b.WriteString("host: 127.0.0.1\n")
	b.WriteString("port: 8080\n")
	fmt.Fprintf(&b, "model: %s\n", modelScalar)
	b.WriteString("priority: normal\n")
	b.WriteString("\nargs:\n")
	b.WriteString(argsBlock.String())
	b.WriteString("  # max-running: 2\n")
	b.WriteString("  # api-key-file: ${secret_file:engine_api_key}\n")
	return b.String(), nil
}

func (a *basaltAdapter) MatchesCommand(tokens []string, exeTok string) bool {
	if exeTok != "" {
		base := strings.ToLower(filepath.Base(strings.ReplaceAll(exeTok, `\`, string(filepath.Separator))))
		if strings.Contains(base, "basalt") {
			return true
		}
	}
	hasServe := false
	hasBasaltFlag := false
	for i, tok := range tokens {
		low := strings.ToLower(tok)
		if strings.HasSuffix(low, ".basalt") || strings.HasSuffix(low, "basalt_config.json") {
			return true
		}
		if i <= 1 && low == "serve" {
			hasServe = true
		}
		switch {
		case strings.HasPrefix(low, "--gpu-mode"),
			strings.HasPrefix(low, "--expert-cache"),
			strings.HasPrefix(low, "--ple-io"),
			strings.HasPrefix(low, "--max-context"),
			strings.HasPrefix(low, "--vision"),
			strings.HasPrefix(low, "--kv"):
			hasBasaltFlag = true
		}
	}
	return hasServe && hasBasaltFlag
}

func (a *basaltAdapter) ImportCommand(tokens []string, env map[string]string, _ DefaultsConfig, preWarnings []string) (ImportResult, error) {
	if len(tokens) == 0 {
		return ImportResult{}, fmt.Errorf("no basalt executable or flags found after environment assignments")
	}

	rc := RunConfig{
		Engine:   EngineBasalt,
		Host:     "127.0.0.1",
		Port:     8080,
		Priority: "normal",
		Env:      copyEnvMap(env),
		Args:     map[string]any{},
	}
	warnings := append([]string{}, preWarnings...)

	idx := 0
	if !strings.HasPrefix(tokens[idx], "-") {
		if strings.EqualFold(tokens[idx], "serve") {
			idx++
		} else {
			exeTok := tokens[idx]
			idx++
			base := filepath.Base(strings.ReplaceAll(exeTok, `\`, string(filepath.Separator)))
			dir := extractDirPreservingStyle(exeTok)
			if !strings.Contains(strings.ToLower(base), "basalt") {
				warnings = append(warnings, fmt.Sprintf("executable %q does not look like basalt; verify binary and runtime_dir", exeTok))
			}
			if dir != "" && dir != "." {
				rc.RuntimeDir = dir
			}
			if base != "" && base != "." {
				rc.Binary = base
			}
		}
	}

	if idx < len(tokens) && strings.EqualFold(tokens[idx], "serve") {
		idx++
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
		canonical := strings.TrimSpace(key)
		if canonical == "m" {
			canonical = "model"
		}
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
			if strings.HasSuffix(strings.ToLower(val), ".gguf") {
				warnings = append(warnings, "Basalt does not run .gguf files directly; convert to a .basalt pack first or switch engine to llama.cpp")
			}
			rc.Model = val
		case "mmproj":
			warnings = append(warnings, "Basalt does not use --mmproj; vision encoders are embedded in .basalt packs (ignored --mmproj)")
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

	hasConfigArg := extractArgString(rc.Args, "config") != ""
	if rc.Model == "" && !hasConfigArg {
		warnings = append(warnings, "no --model (.basalt) or --config path found in command; set model or args.config before starting")
	}

	rc.Name = deriveBasaltImportedName(rc)
	suggestedID := SlugifyID(rc.Name)

	rawYAML, err := marshalImportedYAML(rc, "# Imported from basalt serve CLI command")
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

func deriveBasaltImportedName(rc RunConfig) string {
	if strings.TrimSpace(rc.Model) != "" {
		base := rc.Model
		if idx := strings.LastIndexAny(base, `/\`); idx >= 0 {
			base = base[idx+1:]
		}
		base = strings.TrimSuffix(base, ".basalt")
		base = strings.TrimSuffix(base, ".BASALT")
		if base != "" {
			return base
		}
	}
	if cfg := extractArgString(rc.Args, "config"); cfg != "" {
		base := filepath.Base(strings.ReplaceAll(cfg, `\`, string(filepath.Separator)))
		base = strings.TrimSuffix(base, filepath.Ext(base))
		if base != "" {
			return base
		}
	}
	return "Basalt Model"
}

func (a *basaltAdapter) ExtractContextSize(rc RunConfig) int {
	for _, key := range []string{"max-context", "--max-context"} {
		if v, ok := rc.Args[key]; ok {
			if n, err := strconv.Atoi(fmt.Sprint(v)); err == nil && n > 0 {
				return n
			}
		}
	}
	return 32768
}
