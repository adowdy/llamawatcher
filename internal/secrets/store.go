package secrets

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
)

// EngineAPIKeyName is the reserved secret name used for the LlamaWatcher-managed inference API key.
const EngineAPIKeyName = "engine_api_key"

var validNamePattern = regexp.MustCompile(`^[a-zA-Z][a-zA-Z0-9_-]{0,63}$`)

// Store persists named secrets in a 0600 JSON file inside dataDir.
type Store struct {
	mu    sync.RWMutex
	path  string
	items map[string]string
}

// ValidateName ensures secret identifiers are safe alphanumeric/underscore/hyphen keys.
func ValidateName(name string) error {
	if !validNamePattern.MatchString(name) {
		return fmt.Errorf("invalid secret name %q: must start with a letter and use only letters, digits, '-' or '_'", name)
	}
	return nil
}

// NewStore loads data/secrets.json if present or initializes an empty store.
func NewStore(dataDir string) (*Store, error) {
	s := &Store{
		path:  filepath.Join(dataDir, "secrets.json"),
		items: make(map[string]string),
	}
	if err := s.load(); err != nil {
		return nil, err
	}
	return s, nil
}

func (s *Store) load() error {
	data, err := os.ReadFile(s.path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return fmt.Errorf("read secrets %s: %w", s.path, err)
	}
	var loaded map[string]string
	if err := json.Unmarshal(data, &loaded); err != nil {
		return fmt.Errorf("parse secrets %s: %w", s.path, err)
	}
	for k, v := range loaded {
		if ValidateName(k) == nil && v != "" {
			s.items[k] = v
		}
	}
	return nil
}

// Get retrieves a secret value by name.
func (s *Store) Get(name string) (string, bool) {
	if s == nil {
		return "", false
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	v, ok := s.items[name]
	return v, ok && v != ""
}

// Set creates or updates a named secret and persists secrets.json atomically (0600).
func (s *Store) Set(name, value string) error {
	if err := ValidateName(name); err != nil {
		return err
	}
	if strings.TrimSpace(value) == "" {
		return errors.New("secret value cannot be empty")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	prev, had := s.items[name]
	s.items[name] = value
	if err := s.saveLocked(); err != nil {
		if had {
			s.items[name] = prev
		} else {
			delete(s.items, name)
		}
		return err
	}
	return nil
}

// Delete removes a named secret from the store.
func (s *Store) Delete(name string) error {
	if err := ValidateName(name); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	prev, had := s.items[name]
	if !had {
		return nil
	}
	delete(s.items, name)
	if err := s.saveLocked(); err != nil {
		s.items[name] = prev
		return err
	}
	return nil
}

// Names returns all configured secret names sorted alphabetically.
func (s *Store) Names() []string {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]string, 0, len(s.items))
	for k := range s.items {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// GenerateEngineAPIKey creates and saves a fresh random lw_sk_... key under EngineAPIKeyName.
func (s *Store) GenerateEngineAPIKey() (string, error) {
	raw := make([]byte, 24)
	if _, err := rand.Read(raw); err != nil {
		return "", err
	}
	key := "lw_sk_" + hex.EncodeToString(raw)
	if err := s.Set(EngineAPIKeyName, key); err != nil {
		return "", err
	}
	return key, nil
}

func (s *Store) saveLocked() error {
	dir := filepath.Dir(s.path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("create secrets dir %s: %w", dir, err)
	}
	b, err := json.MarshalIndent(s.items, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, "secrets-*.json.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(b); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Chmod(0o600); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return os.Rename(tmpName, s.path)
}
