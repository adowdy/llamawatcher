package secrets

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/adowdy/llamawatcher/internal/config"
)

var secretExprPattern = regexp.MustCompile(`\$\{(secret|secret_file):([a-zA-Z][a-zA-Z0-9_-]{0,63})\}`)

// ContainsPlaceholder reports whether input contains any ${secret:...} or ${secret_file:...} placeholder.
func ContainsPlaceholder(input string) bool {
	return secretExprPattern.MatchString(input)
}

// ResolveString substitutes ${secret:name} and ${secret_file:name} placeholders.
// Any ephemeral files created for ${secret_file:name} are returned in tempFiles so the caller can remove them on exit.
func ResolveString(input string, store *Store, runDir string) (string, []string, error) {
	if !strings.Contains(input, "${secret") {
		return input, nil, nil
	}
	matches := secretExprPattern.FindAllStringSubmatchIndex(input, -1)
	if len(matches) == 0 {
		return input, nil, nil
	}

	var (
		b         strings.Builder
		tempFiles []string
		lastIdx   int
	)
	for _, m := range matches {
		b.WriteString(input[lastIdx:m[0]])
		kind := input[m[2]:m[3]]
		name := input[m[4]:m[5]]

		val, ok := store.Get(name)
		if !ok {
			CleanupFiles(tempFiles)
			return "", nil, fmt.Errorf("secret %q is not configured (set it in Settings -> Engine API Key & Secrets)", name)
		}

		switch kind {
		case "secret":
			b.WriteString(val)
		case "secret_file":
			if strings.TrimSpace(runDir) == "" {
				CleanupFiles(tempFiles)
				return "", nil, errors.New("secret runtime directory is not configured")
			}
			if err := os.MkdirAll(runDir, 0o700); err != nil {
				CleanupFiles(tempFiles)
				return "", nil, fmt.Errorf("create secret runtime dir: %w", err)
			}
			f, err := os.CreateTemp(runDir, "sec-*.key")
			if err != nil {
				CleanupFiles(tempFiles)
				return "", nil, fmt.Errorf("create temp secret file: %w", err)
			}
			path := f.Name()
			if err := f.Chmod(0o600); err != nil {
				_ = f.Close()
				_ = os.Remove(path)
				CleanupFiles(tempFiles)
				return "", nil, err
			}
			if _, err := f.WriteString(val + "\n"); err != nil {
				_ = f.Close()
				_ = os.Remove(path)
				CleanupFiles(tempFiles)
				return "", nil, err
			}
			if err := f.Close(); err != nil {
				_ = os.Remove(path)
				CleanupFiles(tempFiles)
				return "", nil, err
			}
			tempFiles = append(tempFiles, path)
			b.WriteString(path)
		}
		lastIdx = m[1]
	}
	b.WriteString(input[lastIdx:])
	return b.String(), tempFiles, nil
}

// CleanupFiles removes ephemeral secret files, ignoring missing files.
func CleanupFiles(files []string) {
	for _, f := range files {
		if f != "" {
			_ = os.Remove(f)
		}
	}
}

// SweepRuntimeDir removes leftover sec-*.key files from previous runs.
func SweepRuntimeDir(runDir string) {
	if strings.TrimSpace(runDir) == "" {
		return
	}
	entries, err := os.ReadDir(runDir)
	if err != nil {
		return
	}
	for _, ent := range entries {
		if ent.IsDir() {
			continue
		}
		name := ent.Name()
		if strings.HasPrefix(name, "sec-") && strings.HasSuffix(name, ".key") {
			_ = os.Remove(filepath.Join(runDir, name))
		}
	}
}

// UsesSecret reports whether rc references ${secret:<name>} or ${secret_file:<name>} in args, extra_args, or env.
func UsesSecret(rc config.RunConfig, name string) bool {
	if name == "" {
		return false
	}
	matchesTarget := func(s string) bool {
		for _, m := range secretExprPattern.FindAllStringSubmatch(s, -1) {
			if len(m) >= 3 && m[2] == name {
				return true
			}
		}
		return false
	}
	for _, v := range rc.Env {
		if matchesTarget(v) {
			return true
		}
	}
	for _, a := range rc.ExtraArgs {
		if matchesTarget(a) {
			return true
		}
	}
	for _, v := range rc.Args {
		switch typed := v.(type) {
		case string:
			if matchesTarget(typed) {
				return true
			}
		case []any:
			for _, item := range typed {
				if matchesTarget(fmt.Sprint(item)) {
					return true
				}
			}
		case []string:
			for _, item := range typed {
				if matchesTarget(item) {
					return true
				}
			}
		}
	}
	return false
}
