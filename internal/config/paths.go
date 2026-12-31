package config

import (
	"os"
	"path/filepath"
	"strings"
)

// ResolveModelPath resolves a run config model or mmproj path.
// Absolute paths and already-valid relative paths are returned unchanged.
// Shorthand filenames or relative paths (e.g. "Qwen4-35B-A3B-NVFP4.basalt") are searched inside
// app.Defaults.ModelsDir and all app.Defaults.ExtraModelsDirs (directly and up to 3 subdirectories
// deep for repo folders like org__model/).
func ResolveModelPath(app AppConfig, raw string) string {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return ""
	}
	if filepath.IsAbs(trimmed) {
		return trimmed
	}
	if info, err := os.Stat(trimmed); err == nil && !info.IsDir() {
		return trimmed
	}

	roots := modelSearchRoots(app)
	if len(roots) == 0 {
		return trimmed
	}

	wantNative := filepath.FromSlash(trimmed)
	for _, root := range roots {
		direct := filepath.Join(root, wantNative)
		if info, err := os.Stat(direct); err == nil && !info.IsDir() {
			return direct
		}
	}

	wantSlash := filepath.ToSlash(trimmed)
	wantLower := strings.ToLower(wantSlash)
	hasSep := strings.Contains(wantSlash, "/")

	var exactMatch string
	var foldMatch string

	var walk func(dir, relPrefix string, depth int)
	walk = func(dir, relPrefix string, depth int) {
		if exactMatch != "" || depth > 3 {
			return
		}
		entries, err := os.ReadDir(dir)
		if err != nil {
			return
		}
		for _, entry := range entries {
			name := entry.Name()
			if strings.HasPrefix(name, ".") {
				continue
			}
			full := filepath.Join(dir, name)
			rel := name
			if relPrefix != "" {
				rel = relPrefix + "/" + name
			}
			if entry.IsDir() {
				continue
			}
			if hasSep {
				if rel == wantSlash || strings.HasSuffix(rel, "/"+wantSlash) {
					exactMatch = full
					return
				}
				relLow := strings.ToLower(rel)
				if foldMatch == "" && (relLow == wantLower || strings.HasSuffix(relLow, "/"+wantLower)) {
					foldMatch = full
				}
			} else {
				if name == trimmed {
					exactMatch = full
					return
				}
				if foldMatch == "" && strings.EqualFold(name, trimmed) {
					foldMatch = full
				}
			}
		}
		if depth == 3 {
			return
		}
		for _, entry := range entries {
			if !entry.IsDir() {
				continue
			}
			name := entry.Name()
			if strings.HasPrefix(name, ".") {
				continue
			}
			rel := name
			if relPrefix != "" {
				rel = relPrefix + "/" + name
			}
			walk(filepath.Join(dir, name), rel, depth+1)
			if exactMatch != "" {
				return
			}
		}
	}

	for _, root := range roots {
		walk(root, "", 0)
		if exactMatch != "" {
			return exactMatch
		}
	}
	if foldMatch != "" {
		return foldMatch
	}
	return filepath.Join(roots[0], wantNative)
}

func modelSearchRoots(app AppConfig) []string {
	var roots []string
	seen := make(map[string]struct{})
	add := func(dir string) {
		dir = strings.TrimSpace(dir)
		if dir == "" {
			return
		}
		clean := filepath.Clean(dir)
		key := strings.ToLower(clean)
		if _, ok := seen[key]; ok {
			return
		}
		seen[key] = struct{}{}
		roots = append(roots, clean)
	}
	add(app.Defaults.ModelsDir)
	for _, extra := range app.Defaults.ExtraModelsDirs {
		add(extra)
	}
	return roots
}

// ResolveRuntimeDirShorthand resolves a run config runtime_dir value.
// Absolute paths and existing directories are returned unchanged.
// Shorthand folder names (e.g. "basalt-v0.8.0-windows-x64" or "llama-b13355") are searched across
// the configured per-engine runtime directory, runtimes_dir, <runtimes_dir>/<engine>, and default runtime_dir.
func ResolveRuntimeDirShorthand(app AppConfig, engineID, raw string) string {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return ""
	}
	if filepath.IsAbs(trimmed) {
		return trimmed
	}
	if info, err := os.Stat(trimmed); err == nil && info.IsDir() {
		return trimmed
	}

	eng := NormalizeEngine(engineID)
	roots := runtimeSearchRoots(app, eng)
	if len(roots) == 0 {
		return trimmed
	}

	wantNative := filepath.FromSlash(trimmed)
	hasSep := strings.Contains(filepath.ToSlash(trimmed), "/")

	for _, root := range roots {
		candidate := filepath.Join(root, wantNative)
		if info, err := os.Stat(candidate); err == nil && info.IsDir() {
			return candidate
		}
		if !hasSep && strings.EqualFold(filepath.Base(root), trimmed) {
			if info, err := os.Stat(root); err == nil && info.IsDir() {
				return root
			}
		}
	}

	if !hasSep {
		// Case-insensitive immediate child directory scan across roots.
		for _, root := range roots {
			if match := findImmediateSubdirFold(root, trimmed); match != "" {
				return match
			}
		}
		// One subfolder deeper inside RuntimesDir and any ExtraRuntimesDirs (e.g. runtimes/<engine>/<name>).
		containerRoots := make([]string, 0, 1+len(app.Defaults.ExtraRuntimesDirs))
		if rDir := strings.TrimSpace(app.Defaults.RuntimesDir); rDir != "" {
			containerRoots = append(containerRoots, rDir)
		}
		containerRoots = append(containerRoots, app.Defaults.ExtraRuntimesDirs...)
		for _, cRoot := range containerRoots {
			cRoot = strings.TrimSpace(cRoot)
			if cRoot == "" {
				continue
			}
			if entries, err := os.ReadDir(cRoot); err == nil {
				for _, entry := range entries {
					if !entry.IsDir() || strings.HasPrefix(entry.Name(), ".") {
						continue
					}
					sub := filepath.Join(cRoot, entry.Name())
					if candidate := filepath.Join(sub, wantNative); isExistingDir(candidate) {
						return candidate
					}
					if match := findImmediateSubdirFold(sub, trimmed); match != "" {
						return match
					}
				}
			}
		}
	}

	return filepath.Join(roots[0], wantNative)
}

// ResolveDefaultRuntimeDir searches configured primary and extra runtime folders for an installed
// runtime containing binaryName (or bin/<binaryName> / strata.py for Strata) when a RunConfig
// omits runtime_dir. If none is found, it returns fallback unchanged.
func ResolveDefaultRuntimeDir(app AppConfig, engineID, binaryName, fallback string) string {
	eng := NormalizeEngine(engineID)
	hasBinary := func(dir string) bool {
		if strings.TrimSpace(dir) == "" {
			return false
		}
		cands := []string{
			filepath.Join(dir, binaryName),
			filepath.Join(dir, "bin", binaryName),
		}
		if eng == EngineStrata {
			cands = append(cands, filepath.Join(dir, "strata.py"))
		}
		for _, p := range cands {
			if info, err := os.Stat(p); err == nil && !info.IsDir() {
				return true
			}
		}
		return false
	}

	if fb := strings.TrimSpace(fallback); fb != "" && hasBinary(fb) {
		return fb
	}

	roots := runtimeSearchRoots(app, eng)
	for _, root := range roots {
		if hasBinary(root) {
			return root
		}
		entries, err := os.ReadDir(root)
		if err != nil {
			continue
		}
		for _, entry := range entries {
			if !entry.IsDir() || strings.HasPrefix(entry.Name(), ".") {
				continue
			}
			sub := filepath.Join(root, entry.Name())
			if hasBinary(sub) {
				return sub
			}
		}
	}
	return fallback
}

func runtimeSearchRoots(app AppConfig, eng string) []string {
	var roots []string
	seen := make(map[string]struct{})
	add := func(dir string) {
		dir = strings.TrimSpace(dir)
		if dir == "" {
			return
		}
		clean := filepath.Clean(dir)
		key := strings.ToLower(clean)
		if _, ok := seen[key]; ok {
			return
		}
		seen[key] = struct{}{}
		roots = append(roots, clean)
	}

	if eng != "" && app.Defaults.EngineRuntimeDirs != nil {
		add(app.Defaults.EngineRuntimeDirs[eng])
	}
	if rDir := strings.TrimSpace(app.Defaults.RuntimesDir); rDir != "" {
		if eng != "" {
			add(filepath.Join(rDir, eng))
		}
		add(rDir)
	}
	for _, extra := range app.Defaults.ExtraRuntimesDirs {
		extra = strings.TrimSpace(extra)
		if extra == "" {
			continue
		}
		if eng != "" {
			add(filepath.Join(extra, eng))
		}
		add(extra)
	}
	if eng == EngineLlamaCpp || eng == "" {
		add(app.Defaults.RuntimeDir)
	}
	return roots
}

func findImmediateSubdirFold(root, name string) string {
	entries, err := os.ReadDir(root)
	if err != nil {
		return ""
	}
	for _, entry := range entries {
		if entry.IsDir() && strings.EqualFold(entry.Name(), name) {
			return filepath.Join(root, entry.Name())
		}
	}
	return ""
}

func isExistingDir(p string) bool {
	info, err := os.Stat(p)
	return err == nil && info.IsDir()
}
