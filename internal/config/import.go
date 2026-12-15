package config

import (
	"fmt"
	"strconv"
	"strings"

	"gopkg.in/yaml.v3"
)

// ImportResult holds the parsed RunConfig, formatted YAML, suggested filename ID, and any warnings.
type ImportResult struct {
	Config      RunConfig `json:"config"`
	RawYAML     string    `json:"raw_yaml"`
	SuggestedID string    `json:"suggested_id"`
	Warnings    []string  `json:"warnings"`
}

var shortFlagAliases = map[string]string{
	"m":   "model",
	"c":   "ctx-size",
	"ngl": "n-gpu-layers",
	"fa":  "flash-attn",
	"ctk": "cache-type-k",
	"ctv": "cache-type-v",
	"t":   "threads",
	"tb":  "threads-batch",
	"b":   "batch-size",
	"ub":  "ubatch-size",
	"np":  "parallel",
	"ot":  "override-tensor",
	"a":   "alias",
	"hf":  "hf-repo",
}

// ImportCommand converts a pasted Bash or PowerShell CLI command into a RunConfig and YAML.
func ImportCommand(raw string, defaults DefaultsConfig) (ImportResult, error) {
	return ImportCommandWithEngine(raw, "", defaults)
}

// ImportCommandWithEngine converts a pasted CLI command using an optional engine hint, or auto-detects the engine.
func ImportCommandWithEngine(raw, engineHint string, defaults DefaultsConfig) (ImportResult, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return ImportResult{}, fmt.Errorf("paste an inference server shell or PowerShell command first")
	}

	tokens, tokWarnings, err := tokenizeCommand(trimmed)
	if err != nil {
		return ImportResult{}, err
	}
	if len(tokens) == 0 {
		return ImportResult{}, fmt.Errorf("no command tokens found")
	}

	env := map[string]string{}

	// Consume leading PowerShell ($env:KEY=VAL), POSIX (KEY=VAL), semicolon separators, and '&' call operator.
	idx := 0
	for idx < len(tokens) {
		tok := tokens[idx]
		if tok == "&" || tok == ";" {
			idx++
			continue
		}
		if k, v, ok := parseEnvAssignment(tok); ok {
			env[k] = v
			idx++
			continue
		}
		break
	}

	remaining := tokens[idx:]
	if len(remaining) == 0 {
		return ImportResult{}, fmt.Errorf("no server executable or flags found after environment assignments")
	}

	exeTok := ""
	if !strings.HasPrefix(remaining[0], "-") {
		exeTok = remaining[0]
	}

	var adapter EngineAdapter
	if strings.TrimSpace(engineHint) != "" {
		adapter, err = ResolveEngine(engineHint)
		if err != nil {
			return ImportResult{}, err
		}
	} else {
		// Check non-default adapters first so specialized commands (e.g. basalt serve) win before llama.cpp fallback.
		for _, candidate := range AllEngineAdapters() {
			if candidate.Info().IsDefault {
				continue
			}
			if candidate.MatchesCommand(remaining, exeTok) {
				adapter = candidate
				break
			}
		}
		if adapter == nil {
			adapter, err = ResolveEngine(EngineDefault)
			if err != nil {
				return ImportResult{}, err
			}
		}
	}

	return adapter.ImportCommand(remaining, env, defaults, tokWarnings)
}

func tokenizeCommand(raw string) ([]string, []string, error) {
	// Join Bash (\ newline) and PowerShell (` newline) line continuations.
	normalized := strings.ReplaceAll(raw, "\r\n", "\n")
	lines := strings.Split(normalized, "\n")
	var cleanedLines []string
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		if strings.HasSuffix(trimmed, "\\") {
			trimmed = strings.TrimSpace(strings.TrimSuffix(trimmed, "\\"))
		} else if strings.HasSuffix(trimmed, "`") {
			trimmed = strings.TrimSpace(strings.TrimSuffix(trimmed, "`"))
		}
		if trimmed != "" {
			cleanedLines = append(cleanedLines, trimmed)
		}
	}
	joined := strings.Join(cleanedLines, " ")

	var tokens []string
	var warnings []string
	var cur strings.Builder
	hasToken := false
	inSingle := false
	inDouble := false

	flush := func() {
		if hasToken {
			tokens = append(tokens, cur.String())
			cur.Reset()
			hasToken = false
		}
	}

	runes := []rune(joined)
	for i := 0; i < len(runes); i++ {
		ch := runes[i]
		if inSingle {
			if ch == '\'' {
				inSingle = false
				continue
			}
			cur.WriteRune(ch)
			hasToken = true
			continue
		}
		if inDouble {
			if ch == '\\' && i+1 < len(runes) && (runes[i+1] == '"' || runes[i+1] == '\\') {
				// Only unescape \" or \\ inside double quotes so Windows paths stay intact.
				if runes[i+1] == '"' {
					cur.WriteRune('"')
					i++
					hasToken = true
					continue
				}
			}
			if ch == '`' && i+1 < len(runes) && (runes[i+1] == '"' || runes[i+1] == '`') {
				cur.WriteRune(runes[i+1])
				i++
				hasToken = true
				continue
			}
			if ch == '"' {
				inDouble = false
				continue
			}
			cur.WriteRune(ch)
			hasToken = true
			continue
		}

		switch ch {
		case ' ', '\t':
			flush()
		case '\'':
			inSingle = true
			hasToken = true
		case '"':
			inDouble = true
			hasToken = true
		case ';':
			flush()
			tokens = append(tokens, ";")
		case '|', '>', '<':
			flush()
			op := string(ch)
			if i+1 < len(runes) && runes[i+1] == ch {
				op += string(ch)
				i++
			}
			warnings = append(warnings, fmt.Sprintf("shell redirection/pipe operator %q is not executed; remaining tokens after it were skipped", op))
			return tokens, warnings, nil
		case '&':
			if i+1 < len(runes) && runes[i+1] == '&' {
				flush()
				warnings = append(warnings, `shell operator "&&" is not executed; remaining commands were skipped`)
				return tokens, warnings, nil
			}
			if !hasToken {
				tokens = append(tokens, "&")
			} else {
				cur.WriteRune(ch)
			}
		default:
			cur.WriteRune(ch)
			hasToken = true
		}
	}
	if inSingle || inDouble {
		return nil, nil, fmt.Errorf("unclosed quote in command")
	}
	flush()
	return tokens, warnings, nil
}

func parseEnvAssignment(tok string) (string, string, bool) {
	eq := strings.IndexByte(tok, '=')
	if eq <= 0 {
		return "", "", false
	}
	key := strings.TrimSpace(tok[:eq])
	val := tok[eq+1:]
	if strings.HasPrefix(strings.ToLower(key), "$env:") {
		key = key[5:]
	}
	if key == "" || strings.HasPrefix(key, "-") {
		return "", "", false
	}
	for _, r := range key {
		isIdent := (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_'
		if !isIdent {
			return "", "", false
		}
	}
	return key, val, true
}

func extractDirPreservingStyle(p string) string {
	idx := strings.LastIndexAny(p, `/\`)
	if idx < 0 {
		return ""
	}
	dir := p[:idx]
	if dir == "" {
		return "/"
	}
	return dir
}

func splitFlagToken(tok string) (string, string, bool) {
	stripped := strings.TrimLeft(tok, "-")
	if eq := strings.IndexByte(stripped, '='); eq >= 0 {
		return stripped[:eq], stripped[eq+1:], true
	}
	return stripped, "", false
}

func normalizeFlagName(key string) string {
	key = strings.TrimSpace(key)
	if alias, ok := shortFlagAliases[key]; ok {
		return alias
	}
	return key
}

func looksLikeFlag(tok string) bool {
	if !strings.HasPrefix(tok, "-") || tok == "-" {
		return false
	}
	// Negative numbers like -1 or -0.5 are flag values, not flags.
	if _, err := strconv.ParseFloat(tok, 64); err == nil {
		return false
	}
	return true
}

func parseFlagScalar(flagName, val string) any {
	// Keep explicit string keywords/tags as strings cleanly.
	if val == "true" {
		return true
	}
	if val == "false" {
		return false
	}
	if i, err := strconv.Atoi(val); err == nil {
		return i
	}
	if f, err := strconv.ParseFloat(val, 64); err == nil && !strings.EqualFold(flagName, "alias") {
		return f
	}
	return val
}

func appendRunConfigArg(args map[string]any, key string, val any) {
	existing, exists := args[key]
	if !exists {
		args[key] = val
		return
	}
	if slice, ok := existing.([]any); ok {
		args[key] = append(slice, val)
		return
	}
	args[key] = []any{existing, val}
}

func deriveImportedName(rc RunConfig) string {
	if alias, ok := rc.Args["alias"].(string); ok && strings.TrimSpace(alias) != "" {
		return strings.TrimSpace(alias)
	}
	if strings.TrimSpace(rc.Model) != "" {
		base := rc.Model
		if idx := strings.LastIndexAny(base, `/\`); idx >= 0 {
			base = base[idx+1:]
		}
		base = strings.TrimSuffix(base, ".gguf")
		base = strings.TrimSuffix(base, ".GGUF")
		if base != "" {
			return base
		}
	}
	if hf, ok := rc.Args["hf-repo"].(string); ok && strings.TrimSpace(hf) != "" {
		return strings.TrimSpace(hf)
	}
	return "Imported Model"
}

func marshalImportedYAML(rc RunConfig, commentHeader string) (string, error) {
	type yamlDoc struct {
		Engine     string            `yaml:"engine,omitempty"`
		Name       string            `yaml:"name"`
		Host       string            `yaml:"host"`
		Port       int               `yaml:"port"`
		RuntimeDir string            `yaml:"runtime_dir,omitempty"`
		Binary     string            `yaml:"binary,omitempty"`
		Model      string            `yaml:"model,omitempty"`
		MMProj     string            `yaml:"mmproj,omitempty"`
		Priority   string            `yaml:"priority,omitempty"`
		Env        map[string]string `yaml:"env,omitempty"`
		Args       map[string]any    `yaml:"args,omitempty"`
		ExtraArgs  []string          `yaml:"extra_args,omitempty"`
	}
	engineField := ""
	if norm := NormalizeEngine(rc.Engine); norm != "" && norm != EngineDefault {
		engineField = norm
	}
	doc := yamlDoc{
		Engine:     engineField,
		Name:       rc.Name,
		Host:       rc.Host,
		Port:       rc.Port,
		RuntimeDir: rc.RuntimeDir,
		Binary:     rc.Binary,
		Model:      rc.Model,
		MMProj:     rc.MMProj,
		Priority:   rc.Priority,
		Env:        rc.Env,
		Args:       rc.Args,
		ExtraArgs:  rc.ExtraArgs,
	}
	b, err := yaml.Marshal(&doc)
	if err != nil {
		return "", fmt.Errorf("marshal imported YAML: %w", err)
	}
	if strings.TrimSpace(commentHeader) == "" {
		commentHeader = "# Imported from CLI command"
	}
	return commentHeader + "\n" + string(b), nil
}
