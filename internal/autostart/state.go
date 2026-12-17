package autostart

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// AppState remembers which model config was running before LlamaWatcher exited.
type AppState struct {
	LastRunningConfigID string               `json:"last_running_config_id"`
	WasRunning          bool                 `json:"was_running"`
	UpdatedAt           time.Time            `json:"updated_at"`
	LastRunAt           map[string]time.Time `json:"last_run_at,omitempty"`
}

// StateStore persists AppState safely under data/state.json.
type StateStore struct {
	mu   sync.Mutex
	path string
}

func NewStateStore(dataDir string) *StateStore {
	return &StateStore{
		path: filepath.Join(dataDir, "state.json"),
	}
}

func (s *StateStore) Load() AppState {
	s.mu.Lock()
	defer s.mu.Unlock()
	data, err := os.ReadFile(s.path)
	if err != nil {
		return AppState{}
	}
	var st AppState
	if err := json.Unmarshal(data, &st); err != nil {
		return AppState{}
	}
	return st
}

func (s *StateStore) MarkStarted(configID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	var st AppState
	if data, err := os.ReadFile(s.path); err == nil {
		_ = json.Unmarshal(data, &st)
	}
	now := time.Now().UTC()
	if st.LastRunAt == nil {
		st.LastRunAt = make(map[string]time.Time)
	}
	st.LastRunningConfigID = configID
	st.WasRunning = true
	st.UpdatedAt = now
	if configID != "" {
		st.LastRunAt[configID] = now
	}
	return s.saveLocked(st)
}

func (s *StateStore) MarkStopped() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	var st AppState
	if data, err := os.ReadFile(s.path); err == nil {
		_ = json.Unmarshal(data, &st)
	}
	st.WasRunning = false
	st.UpdatedAt = time.Now().UTC()
	return s.saveLocked(st)
}

func (s *StateStore) saveLocked(st AppState) error {
	if err := os.MkdirAll(filepath.Dir(s.path), 0o700); err != nil {
		return err
	}
	b, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(s.path, b, 0o600); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return nil
}

// BuildStartupCommand builds the OS login-autostart command line. When configsDir
// is empty, --configs is omitted so LlamaWatcher uses its persisted settings.json path.
func BuildStartupCommand(exePath, configsDir string) string {
	return BuildStartupCommandWithHome(exePath, configsDir, "")
}

// BuildStartupCommandWithHome builds the OS login-autostart command line preserving optional --home and --configs overrides.
func BuildStartupCommandWithHome(exePath, configsDir, homeDir string) string {
	exePath = strings.TrimSpace(exePath)
	configsDir = strings.TrimSpace(configsDir)
	homeDir = strings.TrimSpace(homeDir)
	var parts []string
	parts = append(parts, fmt.Sprintf(`"%s"`, exePath))
	if homeDir != "" {
		parts = append(parts, fmt.Sprintf(`--home "%s"`, homeDir))
	}
	if configsDir != "" {
		parts = append(parts, fmt.Sprintf(`--configs "%s"`, configsDir))
	}
	parts = append(parts, "--autostart")
	return strings.Join(parts, " ")
}
