package forensics

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
)

const maxCrashRecords = 200

// Store persists structured CrashRecord entries in a bounded JSONL file (newest-first in memory).
type Store struct {
	mu      sync.RWMutex
	path    string
	records []CrashRecord
}

func NewStore(jsonlPath string) *Store {
	s := &Store{path: jsonlPath}
	_ = s.load()
	return s
}

func (s *Store) load() error {
	if s.path == "" {
		return nil
	}
	f, err := os.Open(s.path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	defer f.Close()

	var loaded []CrashRecord
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 16*1024), 1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var rec CrashRecord
		if json.Unmarshal([]byte(line), &rec) == nil {
			loaded = append(loaded, rec)
		}
	}
	slices.Reverse(loaded)
	if len(loaded) > maxCrashRecords {
		loaded = loaded[:maxCrashRecords]
	}
	s.mu.Lock()
	s.records = loaded
	s.mu.Unlock()
	return sc.Err()
}

// Record appends a crash/recovery event to memory and data/crashes.jsonl.
func (s *Store) Record(rec CrashRecord) (CrashRecord, error) {
	if rec.ID == "" {
		rec.ID = fmt.Sprintf("cr-%d", time.Now().UnixNano())
	}
	if rec.Timestamp.IsZero() {
		rec.Timestamp = time.Now().UTC()
	}

	s.mu.Lock()
	s.records = append([]CrashRecord{rec}, s.records...)
	if len(s.records) > maxCrashRecords {
		s.records = s.records[:maxCrashRecords]
	}
	s.mu.Unlock()

	if s.path == "" {
		return rec, nil
	}
	if err := os.MkdirAll(filepath.Dir(s.path), 0o755); err != nil {
		return rec, err
	}
	f, err := os.OpenFile(s.path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return rec, err
	}
	defer f.Close()
	b, err := json.Marshal(rec)
	if err != nil {
		return rec, err
	}
	_, err = f.Write(append(b, '\n'))
	return rec, err
}

// List returns crash records ordered newest-first.
func (s *Store) List() []CrashRecord {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]CrashRecord, len(s.records))
	copy(out, s.records)
	return out
}

// Clear removes all persisted crash records.
func (s *Store) Clear() error {
	s.mu.Lock()
	s.records = nil
	s.mu.Unlock()
	if s.path == "" {
		return nil
	}
	if err := os.Remove(s.path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return nil
}
