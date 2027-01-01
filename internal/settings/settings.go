package settings

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
)

// Settings persists user-level workspace paths and startup preferences in AppBaseDir/settings.json.
type Settings struct {
	ConfigsDir             string            `json:"configs_dir"`
	ExtraConfigsDirs       []string          `json:"extra_configs_dirs,omitempty"`
	RuntimesDir            string            `json:"runtimes_dir"`
	ExtraRuntimesDirs      []string          `json:"extra_runtimes_dirs,omitempty"`
	EngineRuntimeDirs      map[string]string `json:"engine_runtime_dirs,omitempty"`
	ModelsDir              string            `json:"models_dir"`
	ExtraModelsDirs        []string          `json:"extra_models_dirs,omitempty"`
	SuitesDir              string            `json:"suites_dir"`
	ExtraSuitesDirs        []string          `json:"extra_suites_dirs,omitempty"`
	DefaultConfigID        string            `json:"default_config_id"`
	AutoStartDefault       bool              `json:"auto_start_default"`
	DefaultEngineHost      string            `json:"default_engine_host,omitempty"`
	DefaultEnginePort      int               `json:"default_engine_port,omitempty"`
	AutoAttachEngineAPIKey *bool             `json:"auto_attach_engine_api_key,omitempty"`
	OnboardingCompleted    bool              `json:"onboarding_completed"`
	WebhookURL          string            `json:"webhook_url,omitempty"`
	CrashToastEnabled   *bool             `json:"crash_toast_enabled,omitempty"`
	Router              RouterSettings    `json:"router,omitempty"`
	// AutoUpdate controls the self-update channel (release builds only). Nil means enabled.
	AutoUpdate *bool `json:"auto_update,omitempty"`
}

// AutoUpdateEnabled reports whether the self-updater may apply updates (defaults to true).
func (s Settings) AutoUpdateEnabled() bool {
	if s.AutoUpdate == nil {
		return true
	}
	return *s.AutoUpdate
}

// NormalizeExtraDirs cleans and deduplicates additional workspace folders,
// excluding empty paths and duplicates of primaryDir.
func NormalizeExtraDirs(primaryDir string, extras []string) []string {
	if len(extras) == 0 {
		return nil
	}
	seen := make(map[string]struct{}, len(extras)+1)
	normKey := func(p string) string {
		clean := filepath.Clean(p)
		if runtime.GOOS == "windows" {
			return strings.ToLower(clean)
		}
		return clean
	}
	if p := strings.TrimSpace(primaryDir); p != "" {
		seen[normKey(p)] = struct{}{}
	}
	out := make([]string, 0, len(extras))
	for _, raw := range extras {
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" {
			continue
		}
		clean := filepath.Clean(trimmed)
		key := normKey(clean)
		if _, dup := seen[key]; dup {
			continue
		}
		seen[key] = struct{}{}
		out = append(out, clean)
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// NormalizeExtraModelsDirs cleans and deduplicates additional model library folders,
// excluding empty paths and duplicates of primaryModelsDir.
func NormalizeExtraModelsDirs(primaryModelsDir string, extras []string) []string {
	return NormalizeExtraDirs(primaryModelsDir, extras)
}

// NormalizeExtraRuntimesDirs cleans and deduplicates additional runtime library folders,
// excluding empty paths and duplicates of primaryRuntimesDir.
func NormalizeExtraRuntimesDirs(primaryRuntimesDir string, extras []string) []string {
	return NormalizeExtraDirs(primaryRuntimesDir, extras)
}

// NormalizeExtraConfigsDirs cleans and deduplicates additional run-config folders,
// excluding empty paths and duplicates of primaryConfigsDir.
func NormalizeExtraConfigsDirs(primaryConfigsDir string, extras []string) []string {
	return NormalizeExtraDirs(primaryConfigsDir, extras)
}

// NormalizeExtraSuitesDirs cleans and deduplicates additional custom test suite folders,
// excluding empty paths and duplicates of primarySuitesDir.
func NormalizeExtraSuitesDirs(primarySuitesDir string, extras []string) []string {
	return NormalizeExtraDirs(primarySuitesDir, extras)
}

// AllConfigsDirs returns the primary ConfigsDir followed by any deduplicated ExtraConfigsDirs.
func (s Settings) AllConfigsDirs() []string {
	var dirs []string
	if p := strings.TrimSpace(s.ConfigsDir); p != "" {
		dirs = append(dirs, filepath.Clean(p))
	}
	dirs = append(dirs, NormalizeExtraConfigsDirs(s.ConfigsDir, s.ExtraConfigsDirs)...)
	return dirs
}

// AllSuitesDirs returns the primary SuitesDir followed by any deduplicated ExtraSuitesDirs.
func (s Settings) AllSuitesDirs() []string {
	var dirs []string
	if p := strings.TrimSpace(s.SuitesDir); p != "" {
		dirs = append(dirs, filepath.Clean(p))
	}
	dirs = append(dirs, NormalizeExtraSuitesDirs(s.SuitesDir, s.ExtraSuitesDirs)...)
	return dirs
}

// AllModelsDirs returns the primary ModelsDir followed by any deduplicated ExtraModelsDirs.
func (s Settings) AllModelsDirs() []string {
	var dirs []string
	if p := strings.TrimSpace(s.ModelsDir); p != "" {
		dirs = append(dirs, filepath.Clean(p))
	}
	dirs = append(dirs, NormalizeExtraModelsDirs(s.ModelsDir, s.ExtraModelsDirs)...)
	return dirs
}

// AllRuntimesDirs returns the primary RuntimesDir followed by any deduplicated ExtraRuntimesDirs.
func (s Settings) AllRuntimesDirs() []string {
	var dirs []string
	if p := strings.TrimSpace(s.RuntimesDir); p != "" {
		dirs = append(dirs, filepath.Clean(p))
	}
	dirs = append(dirs, NormalizeExtraRuntimesDirs(s.RuntimesDir, s.ExtraRuntimesDirs)...)
	return dirs
}

// RouterSettings configures the built-in OpenAI-compatible /v1 model router proxy.
type RouterSettings struct {
	Enabled       bool              `json:"enabled"`
	Routes        map[string]string `json:"routes,omitempty"` // model alias -> config ID
	IdleUnloadSec int               `json:"idle_unload_sec"`
	APIKey        string            `json:"api_key,omitempty"`
	ModelsINIPath string            `json:"models_ini_path,omitempty"`
}

// ToastEnabled reports whether desktop crash/recovery toast notifications are enabled (defaults to true).
func (s Settings) ToastEnabled() bool {
	if s.CrashToastEnabled == nil {
		return true
	}
	return *s.CrashToastEnabled
}

// EnvHomeDir overrides the per-user LlamaWatcher home directory when set.
const EnvHomeDir = "LLAMAWATCHER_HOME"

func defaultOSBaseDir() string {
	dirName := "LlamaWatcher"
	if runtime.GOOS == "linux" {
		dirName = "llamawatcher"
	}
	if cfgRoot, err := os.UserConfigDir(); err == nil && cfgRoot != "" {
		return filepath.Join(cfgRoot, dirName)
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		return filepath.Join(home, ".config", "llamawatcher")
	}
	if exe, err := os.Executable(); err == nil {
		return filepath.Dir(exe)
	}
	return "."
}

func cleanAbsPath(raw string) string {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return ""
	}
	if abs, err := filepath.Abs(trimmed); err == nil {
		return abs
	}
	return filepath.Clean(trimmed)
}

// ResolveBaseDir returns the active LlamaWatcher home directory:
// --home flag -> LLAMAWATCHER_HOME env var -> OS-standard per-user config root.
func ResolveBaseDir(flagHome string) string {
	if custom := cleanAbsPath(flagHome); custom != "" {
		return custom
	}
	if envHome := cleanAbsPath(os.Getenv(EnvHomeDir)); envHome != "" {
		return envHome
	}
	return defaultOSBaseDir()
}

// IsCustomHome reports whether a home directory override is active via flag or env.
func IsCustomHome(flagHome string) bool {
	return strings.TrimSpace(flagHome) != "" || strings.TrimSpace(os.Getenv(EnvHomeDir)) != ""
}

// AppBaseDir returns the OS-standard per-user config/data root for LlamaWatcher,
// or LLAMAWATCHER_HOME when set.
func AppBaseDir() string {
	return ResolveBaseDir("")
}

// LocalDataDir returns the OS-standard location for large binaries/weights (avoiding Windows Roaming profiles),
// or baseDir directly when a custom home override is in use so custom homes stay self-contained.
func LocalDataDir(baseDir string) string {
	cleanedBase := filepath.Clean(strings.TrimSpace(baseDir))
	if cleanedBase == "" || cleanedBase == "." {
		cleanedBase = filepath.Clean(AppBaseDir())
	}
	if IsCustomHome("") || cleanedBase != filepath.Clean(defaultOSBaseDir()) {
		return cleanedBase
	}
	switch runtime.GOOS {
	case "windows":
		if local := strings.TrimSpace(os.Getenv("LOCALAPPDATA")); local != "" {
			return filepath.Join(local, "LlamaWatcher")
		}
	case "linux":
		if xdgData := strings.TrimSpace(os.Getenv("XDG_DATA_HOME")); xdgData != "" {
			return filepath.Join(xdgData, "llamawatcher")
		}
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			return filepath.Join(home, ".local", "share", "llamawatcher")
		}
	}
	return cleanedBase
}

// DefaultSettings builds OS-friendly default directory paths under baseDir and LocalDataDir.
func DefaultSettings(baseDir string) Settings {
	localDir := LocalDataDir(baseDir)
	return Settings{
		ConfigsDir:        filepath.Join(baseDir, "configs"),
		SuitesDir:         filepath.Join(baseDir, "suites"),
		RuntimesDir:       filepath.Join(localDir, "engines"),
		ModelsDir:         filepath.Join(localDir, "models"),
		CrashToastEnabled: boolPtr(true),
	}
}

func boolPtr(b bool) *bool { return &b }

// Store manages persistent Settings on disk.
type Store struct {
	mu      sync.Mutex
	baseDir string
	path    string
}

func NewStore(baseDir string) *Store {
	return &Store{
		baseDir: baseDir,
		path:    filepath.Join(baseDir, "settings.json"),
	}
}

func (s *Store) BaseDir() string { return s.baseDir }
func (s *Store) Path() string    { return s.path }

// Load returns persisted settings merged with OS defaults for any empty fields.
func (s *Store) Load() Settings {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.loadLocked()
}

func (s *Store) loadLocked() Settings {
	def := DefaultSettings(s.baseDir)
	data, err := os.ReadFile(s.path)
	if err != nil {
		return def
	}
	var loaded Settings
	if err := json.Unmarshal(data, &loaded); err != nil {
		return def
	}
	if strings.TrimSpace(loaded.ConfigsDir) == "" {
		loaded.ConfigsDir = def.ConfigsDir
	}
	loaded.ExtraConfigsDirs = NormalizeExtraConfigsDirs(loaded.ConfigsDir, loaded.ExtraConfigsDirs)
	if strings.TrimSpace(loaded.SuitesDir) == "" {
		loaded.SuitesDir = def.SuitesDir
	}
	loaded.ExtraSuitesDirs = NormalizeExtraSuitesDirs(loaded.SuitesDir, loaded.ExtraSuitesDirs)
	if strings.TrimSpace(loaded.RuntimesDir) == "" {
		loaded.RuntimesDir = def.RuntimesDir
	}
	loaded.ExtraRuntimesDirs = NormalizeExtraRuntimesDirs(loaded.RuntimesDir, loaded.ExtraRuntimesDirs)
	if strings.TrimSpace(loaded.ModelsDir) == "" {
		loaded.ModelsDir = def.ModelsDir
	}
	loaded.ExtraModelsDirs = NormalizeExtraModelsDirs(loaded.ModelsDir, loaded.ExtraModelsDirs)
	if loaded.CrashToastEnabled == nil {
		loaded.CrashToastEnabled = boolPtr(true)
	}
	loaded.EngineRuntimeDirs = mergeEngineDirDefaults(loaded.EngineRuntimeDirs, def.EngineRuntimeDirs)
	return loaded
}

func mergeEngineDirDefaults(current, defaults map[string]string) map[string]string {
	if len(current) == 0 && len(defaults) == 0 {
		return nil
	}
	merged := make(map[string]string, len(defaults)+len(current))
	for k, v := range defaults {
		merged[k] = v
	}
	for k, v := range current {
		key := strings.ToLower(strings.TrimSpace(k))
		if key == "" {
			continue
		}
		if trimmed := strings.TrimSpace(v); trimmed != "" {
			merged[key] = trimmed
		}
	}
	if len(merged) == 0 {
		return nil
	}
	return merged
}

// Save validates and writes Settings to settings.json (0600).
func (s *Store) Save(st Settings) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.saveLocked(&st)
}

func (s *Store) saveLocked(st *Settings) error {
	def := DefaultSettings(s.baseDir)
	if strings.TrimSpace(st.ConfigsDir) == "" {
		st.ConfigsDir = def.ConfigsDir
	}
	st.ExtraConfigsDirs = NormalizeExtraConfigsDirs(st.ConfigsDir, st.ExtraConfigsDirs)
	if strings.TrimSpace(st.SuitesDir) == "" {
		st.SuitesDir = def.SuitesDir
	}
	st.ExtraSuitesDirs = NormalizeExtraSuitesDirs(st.SuitesDir, st.ExtraSuitesDirs)
	if strings.TrimSpace(st.RuntimesDir) == "" {
		st.RuntimesDir = def.RuntimesDir
	}
	st.ExtraRuntimesDirs = NormalizeExtraRuntimesDirs(st.RuntimesDir, st.ExtraRuntimesDirs)
	if strings.TrimSpace(st.ModelsDir) == "" {
		st.ModelsDir = def.ModelsDir
	}
	st.ExtraModelsDirs = NormalizeExtraModelsDirs(st.ModelsDir, st.ExtraModelsDirs)
	st.EngineRuntimeDirs = mergeEngineDirDefaults(st.EngineRuntimeDirs, def.EngineRuntimeDirs)
	if err := os.MkdirAll(s.baseDir, 0o700); err != nil {
		return fmt.Errorf("create settings dir %s: %w", s.baseDir, err)
	}
	b, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(s.path, b, 0o600)
}

// Update atomically reads, mutates, and persists Settings.
func (s *Store) Update(fn func(*Settings)) (Settings, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	st := s.loadLocked()
	fn(&st)
	if err := s.saveLocked(&st); err != nil {
		return Settings{}, err
	}
	return st, nil
}

// ResetDefaults restores default workspace paths while preserving DefaultConfigID/AutoStartDefault if present.
func (s *Store) ResetDefaults() (Settings, error) {
	return s.Update(func(st *Settings) {
		def := DefaultSettings(s.baseDir)
		st.ConfigsDir = def.ConfigsDir
		st.ExtraConfigsDirs = nil
		st.SuitesDir = def.SuitesDir
		st.ExtraSuitesDirs = nil
		st.RuntimesDir = def.RuntimesDir
		st.ExtraRuntimesDirs = nil
		st.EngineRuntimeDirs = nil
		st.ModelsDir = def.ModelsDir
		st.ExtraModelsDirs = nil
	})
}

// OpenFolder opens an existing directory in the OS file explorer.
func OpenFolder(dir string) error {
	clean := filepath.Clean(strings.TrimSpace(dir))
	if clean == "" {
		return errors.New("directory path is empty")
	}
	if err := os.MkdirAll(clean, 0o755); err != nil {
		return fmt.Errorf("create directory %s: %w", clean, err)
	}
	var cmd *exec.Cmd
	switch runtime.GOOS {
	case "windows":
		cmd = exec.Command("explorer.exe", clean)
	case "darwin":
		cmd = exec.Command("open", clean)
	default:
		cmd = exec.Command("xdg-open", clean)
	}
	return cmd.Start()
}
