package config

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// FlagDoc describes one CLI flag parsed from `llama-server --help`.
type FlagDoc struct {
	Flag        string            `json:"flag"`
	Aliases     []string          `json:"aliases,omitempty"`
	ValueHint   string            `json:"value_hint,omitempty"`
	Description string            `json:"description"`
	EnvVar      string            `json:"env_var,omitempty"`
	Section     string            `json:"section,omitempty"`
	EnumValues  map[string]string `json:"enum_values,omitempty"`
}

// RuntimeSchema contains parsed flags and enum glossary entries for an engine runtime binary.
type RuntimeSchema struct {
	Engine     string                       `json:"engine"`
	Executable string                       `json:"executable"`
	Version    string                       `json:"version"`
	Available  bool                         `json:"available"`
	Error      string                       `json:"error,omitempty"`
	Flags      map[string]*FlagDoc          `json:"flags"`
	Aliases    map[string]string            `json:"aliases"`
	EnumDocs   map[string]map[string]string `json:"enum_docs"`
	FlagList   []FlagDoc                   `json:"flag_list"`
}

type cachedSchemaEntry struct {
	size   int64
	mtime  int64
	schema *RuntimeSchema
}

var (
	schemaCacheMu sync.RWMutex
	schemaCache   = map[string]cachedSchemaEntry{}
)

func schemaCacheKey(engineID, absPath string) string {
	return NormalizeEngine(engineID) + "|" + absPath
}

func getCachedSchema(engineID, absPath string, size, mtime int64) (*RuntimeSchema, bool) {
	key := schemaCacheKey(engineID, absPath)
	schemaCacheMu.RLock()
	cached, ok := schemaCache[key]
	schemaCacheMu.RUnlock()
	if ok && cached.size == size && cached.mtime == mtime && cached.schema != nil {
		return cached.schema, true
	}
	return nil, false
}

func putCachedSchema(engineID, absPath string, size, mtime int64, schema *RuntimeSchema) {
	key := schemaCacheKey(engineID, absPath)
	schemaCacheMu.Lock()
	schemaCache[key] = cachedSchemaEntry{
		size:   size,
		mtime:  mtime,
		schema: schema,
	}
	schemaCacheMu.Unlock()
}

// ResolveExecutable resolves runtimeDir + binary into an executable path on disk when possible.
func ResolveExecutable(runtimeDir, binary string) string {
	return ResolveExecutableForEngine(EngineLlamaCpp, runtimeDir, binary)
}

// ResolveExecutableForEngine resolves runtimeDir + binary for a specific engine's default binary name.
func ResolveExecutableForEngine(engineID, runtimeDir, binary string) string {
	dir := strings.TrimSpace(runtimeDir)
	bin := strings.TrimSpace(binary)
	if bin == "" {
		if adapter, err := ResolveEngine(engineID); err == nil {
			bin = adapter.DefaultBinary()
		} else {
			bin = DefaultBinaryName()
		}
	}
	exePath := bin
	if dir != "" && !filepath.IsAbs(bin) {
		exePath = filepath.Join(dir, bin)
	}
	if _, err := os.Stat(exePath); err == nil {
		return exePath
	}
	if !filepath.IsAbs(exePath) && dir == "" {
		if lookedUp, err := exec.LookPath(bin); err == nil {
			return lookedUp
		}
	}
	return exePath
}

// LoadRuntimeSchema introspects <runtimeDir>/<binary> --version and --help with per-binary caching.
func LoadRuntimeSchema(runtimeDir, binary string) *RuntimeSchema {
	return LoadRuntimeSchemaForEngine(EngineLlamaCpp, runtimeDir, binary)
}

// LoadRuntimeSchemaForEngine introspects the executable for engineID under runtimeDir/binary.
func LoadRuntimeSchemaForEngine(engineID, runtimeDir, binary string) *RuntimeSchema {
	exePath := ResolveExecutableForEngine(engineID, runtimeDir, binary)
	return LoadRuntimeSchemaForExecutableWithEngine(engineID, exePath)
}

// LoadRuntimeSchemaForExecutable runs and caches `--version` + `--help` for a resolved executable path.
func LoadRuntimeSchemaForExecutable(exePath string) *RuntimeSchema {
	return LoadRuntimeSchemaForExecutableWithEngine(EngineLlamaCpp, exePath)
}

// LoadRuntimeSchemaForExecutableWithEngine delegates schema loading to the registered adapter for engineID.
func LoadRuntimeSchemaForExecutableWithEngine(engineID, exePath string) *RuntimeSchema {
	adapter, err := ResolveEngine(engineID)
	if err != nil {
		return &RuntimeSchema{
			Engine:     NormalizeEngine(engineID),
			Executable: exePath,
			Available:  false,
			Error:      err.Error(),
		}
	}
	return adapter.LoadSchema(exePath)
}

func resolveExecutableStat(exePath string) (string, os.FileInfo, error) {
	resolved := strings.TrimSpace(exePath)
	if resolved == "" {
		return "", nil, fmt.Errorf("no runtime executable configured")
	}
	if !filepath.IsAbs(resolved) && !strings.ContainsAny(resolved, `/\`) {
		if lookedUp, err := exec.LookPath(resolved); err == nil {
			resolved = lookedUp
		}
	}
	info, err := os.Stat(resolved)
	if err != nil {
		return resolved, nil, err
	}
	if absPath, absErr := filepath.Abs(resolved); absErr == nil {
		resolved = absPath
	}
	return resolved, info, nil
}

func loadLlamaCppSchema(exePath string) *RuntimeSchema {
	resolved, info, err := resolveExecutableStat(exePath)
	if err != nil {
		return &RuntimeSchema{
			Engine:     EngineLlamaCpp,
			Executable: resolved,
			Available:  false,
			Error:      err.Error(),
			EnumDocs:   defaultEnumDocs(),
		}
	}

	mtime := info.ModTime().UnixNano()
	size := info.Size()
	if cached, ok := getCachedSchema(EngineLlamaCpp, resolved, size, mtime); ok {
		return cached
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	verOut := runHiddenOutput(ctx, resolved, "--version")
	helpOut := runHiddenOutput(ctx, resolved, "--help")
	if strings.TrimSpace(helpOut) == "" {
		return &RuntimeSchema{
			Engine:     EngineLlamaCpp,
			Executable: resolved,
			Version:    firstNonEmptyLine(verOut),
			Available:  false,
			Error:      "llama-server --help produced empty output",
			EnumDocs:   defaultEnumDocs(),
		}
	}

	schema := ParseHelpOutput(helpOut, verOut)
	schema.Engine = EngineLlamaCpp
	schema.Executable = resolved
	schema.Available = true

	putCachedSchema(EngineLlamaCpp, resolved, size, mtime, schema)
	return schema
}

func runHiddenOutput(ctx context.Context, exePath string, args ...string) string {
	cmd := exec.CommandContext(ctx, exePath, args...)
	hideWindow(cmd)
	out, _ := cmd.CombinedOutput()
	return string(out)
}

// ParseHelpOutput parses `llama-server --help` and `--version` text into a structured RuntimeSchema.
func ParseHelpOutput(helpText, versionText string) *RuntimeSchema {
	enumDocs := defaultEnumDocs()
	schema := &RuntimeSchema{
		Engine:   EngineLlamaCpp,
		Version:  firstNonEmptyLine(versionText),
		Flags:    map[string]*FlagDoc{},
		Aliases:  map[string]string{},
		EnumDocs: enumDocs,
	}

	lines := strings.Split(strings.ReplaceAll(helpText, "\r\n", "\n"), "\n")
	section := ""
	var current *FlagDoc

	flushCurrent := func() {
		if current == nil || current.Flag == "" {
			current = nil
			return
		}
		current.Description = strings.TrimSpace(current.Description)
		if enums, ok := enumDocs[current.Flag]; ok {
			current.EnumValues = enums
		}
		docCopy := *current
		schema.Flags[current.Flag] = &docCopy
		schema.Aliases[current.Flag] = current.Flag
		for _, a := range current.Aliases {
			schema.Aliases[a] = current.Flag
		}
		current = nil
	}

	for _, rawLine := range lines {
		trimmed := strings.TrimSpace(rawLine)
		if trimmed == "" {
			continue
		}
		if strings.HasPrefix(trimmed, "-----") {
			flushCurrent()
			section = strings.TrimSpace(strings.Trim(trimmed, "-"))
			continue
		}
		if strings.HasPrefix(rawLine, "-") {
			flushCurrent()
			spec, desc := splitHelpSpecAndDesc(rawLine)
			doc := parseFlagSpec(spec, section)
			if doc.Flag == "" {
				continue
			}
			doc.Description = desc
			current = &doc
			continue
		}
		if current != nil && (strings.HasPrefix(rawLine, " ") || strings.HasPrefix(rawLine, "\t")) {
			if strings.HasPrefix(trimmed, "(env:") && strings.HasSuffix(trimmed, ")") {
				envName := strings.TrimSpace(strings.TrimSuffix(strings.TrimPrefix(trimmed, "(env:"), ")"))
				if envName != "" {
					current.EnvVar = envName
				}
			}
			if current.Description == "" {
				current.Description = trimmed
			} else {
				current.Description += " " + trimmed
			}
		}
	}
	flushCurrent()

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

// ValidateArgsForEngine validates rc.Args using the engine adapter matching rc.Engine.
func ValidateArgsForEngine(rc RunConfig, schema *RuntimeSchema) []string {
	adapter, err := ResolveEngine(rc.Engine)
	if err != nil {
		return nil
	}
	return adapter.ValidateArgs(rc, schema)
}

// ValidateArgsAgainstSchema checks RunConfig.Args against parsed runtime flags and returns warnings.
func ValidateArgsAgainstSchema(rc RunConfig, schema *RuntimeSchema) []string {
	return validateArgsAgainstSchemaWithMap(rc, schema, shortFlagAliases, "llama-server --help")
}

func validateArgsAgainstSchemaWithMap(rc RunConfig, schema *RuntimeSchema, aliasFallback map[string]string, helpLabel string) []string {
	if schema == nil || !schema.Available || len(schema.Flags) == 0 || len(rc.Args) == 0 {
		return nil
	}
	keys := make([]string, 0, len(rc.Args))
	for k := range rc.Args {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	var warnings []string
	for _, rawKey := range keys {
		norm := strings.TrimLeft(strings.TrimSpace(rawKey), "-")
		if norm == "" {
			continue
		}
		if _, ok := schema.Flags[norm]; ok {
			continue
		}
		if _, ok := schema.Aliases[norm]; ok {
			continue
		}
		// Allow short alias fallback (e.g., ngl -> n-gpu-layers) if canonical target is in schema.
		if target, ok := aliasFallback[norm]; ok {
			if _, okTarget := schema.Flags[target]; okTarget {
				continue
			}
		}
		suggestion := closestFlagMatch(norm, schema)
		verLabel := schema.Version
		if verLabel == "" {
			verLabel = filepath.Base(schema.Executable)
		}
		if verLabel == "" {
			verLabel = helpLabel
		} else if helpLabel != "" {
			verLabel = verLabel + " " + helpLabel
		}
		if suggestion != "" {
			warnings = append(warnings, fmt.Sprintf("Flag %q not found in %s (did you mean %q?)", rawKey, verLabel, suggestion))
		} else {
			warnings = append(warnings, fmt.Sprintf("Flag %q not found in %s", rawKey, verLabel))
		}
	}
	return warnings
}

func splitHelpSpecAndDesc(line string) (string, string) {
	// llama.cpp --help puts two or more spaces after the non-comma end of the flag spec
	// (e.g. "-t,    --threads N     number of CPU threads"), or wraps description onto next lines.
	inBrackets := 0
	for i := 0; i < len(line); i++ {
		ch := line[i]
		if ch == '[' || ch == '{' || ch == '<' {
			inBrackets++
		} else if (ch == ']' || ch == '}' || ch == '>') && inBrackets > 0 {
			inBrackets--
		}
		if inBrackets == 0 && ch == ' ' && i+1 < len(line) && line[i+1] == ' ' {
			// Check whether the previous non-space char was ',' (space padding between aliases).
			prev := i - 1
			for prev >= 0 && line[prev] == ' ' {
				prev--
			}
			if prev >= 0 && line[prev] == ',' {
				continue
			}
			j := i
			for j < len(line) && line[j] == ' ' {
				j++
			}
			return strings.TrimSpace(line[:i]), strings.TrimSpace(line[j:])
		}
	}
	return strings.TrimSpace(line), ""
}

func parseFlagSpec(spec, section string) FlagDoc {
	parts := strings.Split(spec, ",")
	var flagNames []string
	var valueHint string

	for i, part := range parts {
		p := strings.TrimSpace(part)
		if p == "" {
			continue
		}
		fields := strings.Fields(p)
		if len(fields) == 0 {
			continue
		}
		name := strings.TrimLeft(fields[0], "-")
		if name != "" {
			flagNames = append(flagNames, name)
		}
		if i == len(parts)-1 && len(fields) > 1 {
			valueHint = strings.Join(fields[1:], " ")
		}
	}

	if len(flagNames) == 0 {
		return FlagDoc{}
	}

	// Prefer the primary long flag (excluding negative '--no-*' or 1-char short flags where possible).
	primary := flagNames[0]
	for _, fn := range flagNames {
		if len(fn) > 2 && !strings.HasPrefix(fn, "no-") {
			primary = fn
			break
		}
	}
	if len(primary) <= 2 && len(flagNames) > 1 {
		for _, fn := range flagNames {
			if len(fn) > 2 {
				primary = fn
				break
			}
		}
	}

	var aliases []string
	for _, fn := range flagNames {
		if fn != primary {
			aliases = append(aliases, fn)
		}
	}
	return FlagDoc{
		Flag:      primary,
		Aliases:   aliases,
		ValueHint: valueHint,
		Section:   section,
	}
}

func closestFlagMatch(target string, schema *RuntimeSchema) string {
	best := ""
	bestDist := 4 // Require close similarity before suggesting.
	for name := range schema.Flags {
		d := levenshtein(target, name)
		if d < bestDist {
			bestDist = d
			best = name
		}
	}
	return best
}

func levenshtein(a, b string) int {
	if a == b {
		return 0
	}
	ra, rb := []rune(a), []rune(b)
	if len(ra) == 0 {
		return len(rb)
	}
	if len(rb) == 0 {
		return len(ra)
	}
	prev := make([]int, len(rb)+1)
	cur := make([]int, len(rb)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(ra); i++ {
		cur[0] = i
		for j := 1; j <= len(rb); j++ {
			cost := 1
			if ra[i-1] == rb[j-1] {
				cost = 0
			}
			del := prev[j] + 1
			ins := cur[j-1] + 1
			sub := prev[j-1] + cost
			m := del
			if ins < m {
				m = ins
			}
			if sub < m {
				m = sub
			}
			cur[j] = m
		}
		prev, cur = cur, prev
	}
	return prev[len(rb)]
}

func firstNonEmptyLine(s string) string {
	for _, line := range strings.Split(strings.ReplaceAll(s, "\r\n", "\n"), "\n") {
		if t := strings.TrimSpace(line); t != "" {
			return t
		}
	}
	return ""
}

func defaultEnumDocs() map[string]map[string]string {
	cacheTypes := map[string]string{
		"f32":    "Full 32-bit float KV cache (highest VRAM, no quantization loss).",
		"f16":    "16-bit float KV cache (standard baseline quality and speed).",
		"bf16":   "Brain float16 KV cache (wide dynamic range, 16-bit precision).",
		"q8_0":   "8-bit quantized KV cache (~50% VRAM savings vs f16 with near-lossless perplexity).",
		"q5_1":   "5-bit quantized KV cache with scale+min (compact mid-precision).",
		"q5_0":   "5-bit quantized KV cache (~65% VRAM reduction vs f16).",
		"q4_1":   "4-bit quantized KV cache with min term (aggressive VRAM savings).",
		"q4_0":   "4-bit quantized KV cache (~75% VRAM reduction for very long contexts).",
		"iq4_nl": "4-bit non-linear IQ quantized KV cache.",
	}
	return map[string]map[string]string{
		"spec-type": {
			"draft-mtp":    "Enable the model's built-in MTP heads (multi-token prediction).",
			"draft":        "Use a separate smaller draft GGUF model to speculate upcoming tokens.",
			"ngram-simple": "Prompt n-gram lookup speculative decoding without an extra draft model.",
			"ngram-map-k":  "Keyed n-gram lookup cache for repetitive code or structured edits.",
			"ngram-mod":    "Self-speculative modular n-gram pattern matching.",
			"none":         "Disable speculative decoding.",
		},
		"flash-attn": {
			"on":   "Always enable Flash Attention (lower VRAM and faster long-context prefill).",
			"off":  "Disable Flash Attention (fallback standard attention kernels).",
			"auto": "Enable Flash Attention automatically when supported by the loaded model and GPU.",
		},
		"cache-type-k": cacheTypes,
		"cache-type-v": cacheTypes,
		"split-mode": {
			"none":  "Load the entire model onto a single GPU (--main-gpu).",
			"layer": "Split transformer layers evenly across available GPUs (default multi-GPU mode).",
			"row":   "Split matrices row-wise with tensor parallelism across GPUs.",
		},
		"reasoning": {
			"on":   "Enable thinking/reasoning extraction for compatible chat templates.",
			"off":  "Disable reasoning block generation (direct answers).",
			"auto": "Enable reasoning based on the model's chat template defaults.",
		},
		"reasoning-format": {
			"deepseek":        "Extract <think>...</think> blocks into OpenAI reasoning_content.",
			"deepseek-legacy": "Legacy DeepSeek <think> extraction mode.",
			"none":            "Leave thinking tags inline inside the assistant content field.",
			"auto":            "Auto-detect reasoning block format from the loaded model template.",
		},
	}
}
