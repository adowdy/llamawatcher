package secrets

import (
	"fmt"
	"regexp"
	"sort"
	"strings"

	"github.com/adowdy/llamawatcher/internal/config"
)

var (
	inlineAPIKeySpaceRe = regexp.MustCompile(`(--?api-key)\s+([^\s]+)`)
	inlineAPIKeyEqRe    = regexp.MustCompile(`(--?api-key)=([^\s]+)`)
)

// IsSensitiveEnvKey reports whether an environment variable name or YAML key likely holds a credential.
func IsSensitiveEnvKey(key string) bool {
	upper := strings.ToUpper(strings.TrimSpace(key))
	if upper == "" {
		return false
	}
	norm := strings.ReplaceAll(upper, "-", "_")
	if strings.Contains(norm, "TOKENIZER") || strings.Contains(norm, "MAX_TOKEN") || strings.Contains(norm, "KEY_CACHE") {
		return false
	}
	for _, marker := range []string{"SECRET", "PASSWORD", "PASSWD", "TOKEN", "API_KEY", "_KEY", "AUTH"} {
		if strings.Contains(norm, marker) {
			return true
		}
	}
	return false
}

// DetectInlineCredentialWarnings returns soft preflight warnings when credentials or raw key-files
// are hardcoded directly in RunConfig YAML instead of using ${secret:...} placeholders.
func DetectInlineCredentialWarnings(rc config.RunConfig) []string {
	var warnings []string
	for k, v := range rc.Args {
		norm := strings.TrimLeft(strings.ToLower(strings.TrimSpace(k)), "-")
		val := strings.TrimSpace(fmt.Sprint(v))
		if val == "" || val == "<nil>" || ContainsPlaceholder(val) {
			continue
		}
		if norm == "api-key" {
			warnings = append(warnings, "Inline credential detected in args.api-key — store it in Settings -> Engine API Key & Secrets and reference ${secret:engine_api_key} or ${secret_file:engine_api_key} so this YAML stays safe to share.")
		} else if norm == "api-key-file" {
			warnings = append(warnings, "Hardcoded path in args.api-key-file — consider using Settings -> Engine API Key & Secrets with ${secret_file:engine_api_key} to avoid maintaining plaintext key files on disk.")
		}
	}

	for i := 0; i < len(rc.ExtraArgs); i++ {
		tok := strings.TrimSpace(rc.ExtraArgs[i])
		lower := strings.ToLower(tok)
		if lower == "--api-key" || lower == "-api-key" {
			if i+1 < len(rc.ExtraArgs) && !ContainsPlaceholder(rc.ExtraArgs[i+1]) {
				warnings = append(warnings, "Inline --api-key detected in extra_args — prefer ${secret:engine_api_key} in env or ${secret_file:engine_api_key}.")
			}
			i++
			continue
		}
		if strings.HasPrefix(lower, "--api-key=") || strings.HasPrefix(lower, "-api-key=") {
			parts := strings.SplitN(tok, "=", 2)
			if len(parts) == 2 && strings.TrimSpace(parts[1]) != "" && !ContainsPlaceholder(parts[1]) {
				warnings = append(warnings, "Inline --api-key detected in extra_args — prefer ${secret:engine_api_key} in env or ${secret_file:engine_api_key}.")
			}
		} else if lower == "--api-key-file" && i+1 < len(rc.ExtraArgs) && !ContainsPlaceholder(rc.ExtraArgs[i+1]) {
			warnings = append(warnings, "Hardcoded --api-key-file in extra_args — consider using ${secret_file:engine_api_key}.")
			i++
		}
	}

	envKeys := make([]string, 0, len(rc.Env))
	for k := range rc.Env {
		envKeys = append(envKeys, k)
	}
	sort.Strings(envKeys)
	for _, k := range envKeys {
		v := strings.TrimSpace(rc.Env[k])
		if v == "" || ContainsPlaceholder(v) {
			continue
		}
		if IsSensitiveEnvKey(k) {
			warnings = append(warnings, fmt.Sprintf("Inline credential detected in env.%s — move it to Settings -> Secrets and reference ${secret:...}.", k))
		}
	}
	return warnings
}

// RedactEnv returns a shallow copy of env with literal sensitive values masked while keeping ${secret:...} placeholders intact.
func RedactEnv(env map[string]string) map[string]string {
	if len(env) == 0 {
		return nil
	}
	out := make(map[string]string, len(env))
	for k, v := range env {
		if IsSensitiveEnvKey(k) && strings.TrimSpace(v) != "" && !ContainsPlaceholder(v) {
			out[k] = "[REDACTED]"
		} else {
			out[k] = v
		}
	}
	return out
}

// RedactCommandLine masks inline --api-key values in command previews while preserving ${secret:...} placeholders.
func RedactCommandLine(cmdLine string) string {
	out := inlineAPIKeyEqRe.ReplaceAllStringFunc(cmdLine, func(m string) string {
		parts := strings.SplitN(m, "=", 2)
		if len(parts) == 2 && !ContainsPlaceholder(parts[1]) {
			return parts[0] + "=[REDACTED]"
		}
		return m
	})
	out = inlineAPIKeySpaceRe.ReplaceAllStringFunc(out, func(m string) string {
		sub := inlineAPIKeySpaceRe.FindStringSubmatch(m)
		if len(sub) == 3 && !ContainsPlaceholder(sub[2]) {
			return sub[1] + " [REDACTED]"
		}
		return m
	})
	return out
}

// RedactYAML masks literal inline credentials in YAML text while leaving ${secret:...} placeholders intact.
func RedactYAML(rawYAML string) string {
	lines := strings.Split(strings.ReplaceAll(rawYAML, "\r\n", "\n"), "\n")
	for i, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		colonIdx := strings.Index(line, ":")
		if colonIdx <= 0 {
			continue
		}
		keyPart := strings.TrimSpace(line[:colonIdx])
		keyUnquoted := strings.Trim(keyPart, `"'`)
		valPart := strings.TrimSpace(line[colonIdx+1:])
		if valPart == "" || ContainsPlaceholder(valPart) {
			continue
		}
		normKey := strings.TrimLeft(strings.ToLower(keyUnquoted), "-")
		if normKey == "api-key" || IsSensitiveEnvKey(keyUnquoted) {
			lines[i] = line[:colonIdx+1] + ` "[REDACTED]"`
		}
	}
	return strings.Join(lines, "\n")
}
