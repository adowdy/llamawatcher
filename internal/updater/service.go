package updater

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
)

// Hooks connects the update loop to the host application.
type Hooks struct {
	// Enabled is re-read every cycle so toggling the setting takes effect without a restart.
	Enabled func() bool
	// Endpoint returns the running model server's base URL ("" when no model is running).
	Endpoint func() string
	// APIKey returns the bearer key for the model server ("" if none).
	APIKey func() string
	// Apply is called after the new binary is installed at targetExe. It must relaunch the
	// app and exit; it returns an error only if relaunch failed (the install is then rolled back).
	Apply func(targetExe string) error
}

// Config tunes the loop.
type Config struct {
	ExePath        string
	TargetExePath  string // destination for the updated binary (defaults to ExePath)
	Relocating     bool   // true when updating will relocate from Downloads/Temp to TargetExePath
	RelocatedFrom  string // non-empty when this process was just relaunched after relocation
	CurrentVersion string
	CurrentCommit  string
	CurrentBuilt   time.Time
	Repo           string        // optional owner/name used to build release_url
	InitialDelay   time.Duration // default 30s
	CheckEvery     time.Duration // default 10m
	IdleEvery      time.Duration // default 15s
	NotifyOnly     bool          // when true, detect updates and wait for StartApply()
	// UnknownIdleMax bounds how long an un-probeable busy/idle state defers an update (default 30m).
	UnknownIdleMax time.Duration
}

// Status is a snapshot for the dashboard UI and diagnostics.
type Status struct {
	Enabled          bool      `json:"enabled"`
	CurrentVersion   string    `json:"current_version"`
	CurrentHash      string    `json:"current_commit"`
	CurrentBuiltAt   string    `json:"current_built_at,omitempty"`
	UpdateAvailable  bool      `json:"update_available"`
	AvailableVersion string    `json:"available_version,omitempty"`
	AvailableCommit  string    `json:"available_commit,omitempty"`
	AvailableBuiltAt string    `json:"available_built_at,omitempty"`
	AvailableSize    int64     `json:"available_size,omitempty"`
	ReleaseURL       string    `json:"release_url,omitempty"`
	ExePath          string    `json:"exe_path,omitempty"`
	TargetExePath    string    `json:"target_exe_path,omitempty"`
	WillRelocate     bool      `json:"will_relocate,omitempty"`
	RelocatedFrom    string    `json:"relocated_from,omitempty"`
	Phase            string    `json:"phase"`
	LastCheck        time.Time `json:"last_check"`
	LastError        string    `json:"last_error,omitempty"`
	Pending          string    `json:"pending_commit,omitempty"`
	Applying         bool      `json:"applying"`
}

// Service polls the release channel and applies updates automatically or on user trigger.
type Service struct {
	client *Client
	cfg    Config
	hooks  Hooks
	hc     *http.Client

	mu              sync.Mutex
	status          Status
	pendingManifest *Manifest
	pendingAsset    *Asset
}

// NewService builds the update loop.
func NewService(client *Client, cfg Config, hooks Hooks) *Service {
	if cfg.InitialDelay <= 0 {
		cfg.InitialDelay = 30 * time.Second
	}
	if cfg.CheckEvery <= 0 {
		cfg.CheckEvery = 10 * time.Minute
	}
	if cfg.IdleEvery <= 0 {
		cfg.IdleEvery = 15 * time.Second
	}
	if cfg.UnknownIdleMax <= 0 {
		cfg.UnknownIdleMax = 30 * time.Minute
	}
	if strings.TrimSpace(cfg.TargetExePath) == "" {
		cfg.TargetExePath = cfg.ExePath
	}
	curVer := strings.TrimSpace(cfg.CurrentVersion)
	if curVer == "" {
		curVer = short(cfg.CurrentCommit)
	}
	curBuiltAt := ""
	if !cfg.CurrentBuilt.IsZero() {
		curBuiltAt = cfg.CurrentBuilt.UTC().Format(time.RFC3339)
	}
	return &Service{
		client: client, cfg: cfg, hooks: hooks,
		hc: &http.Client{Timeout: 4 * time.Second},
		status: Status{
			Enabled:        true,
			CurrentVersion: curVer,
			CurrentHash:    cfg.CurrentCommit,
			CurrentBuiltAt: curBuiltAt,
			ExePath:        cfg.ExePath,
			TargetExePath:  cfg.TargetExePath,
			WillRelocate:   cfg.Relocating,
			RelocatedFrom:  strings.TrimSpace(cfg.RelocatedFrom),
			Phase:          "idle",
		},
	}
}

// Status returns a copy of the current state.
func (s *Service) Status() Status {
	s.mu.Lock()
	defer s.mu.Unlock()
	st := s.status
	if s.hooks.Enabled != nil {
		st.Enabled = s.hooks.Enabled()
	}
	return st
}

func (s *Service) set(fn func(*Status)) {
	s.mu.Lock()
	fn(&s.status)
	s.mu.Unlock()
}

// Run blocks until ctx is done, checking for updates on an interval.
func (s *Service) Run(ctx context.Context) {
	// Small initial delay so startup (model load, tray) is not competing with an HTTP probe.
	select {
	case <-ctx.Done():
		return
	case <-time.After(s.cfg.InitialDelay):
	}
	for {
		if s.hooks.Enabled == nil || s.hooks.Enabled() {
			s.checkOnce(ctx)
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(s.cfg.CheckEvery):
		}
	}
}

// CheckNow immediately checks the release manifest and returns the updated Status.
func (s *Service) CheckNow(ctx context.Context) Status {
	s.mu.Lock()
	if s.status.Applying {
		st := s.status
		s.mu.Unlock()
		return st
	}
	s.status.Phase = "checking"
	s.status.LastError = ""
	s.mu.Unlock()

	m, err := s.client.FetchManifest(ctx)
	s.mu.Lock()
	s.status.LastCheck = time.Now()
	if err != nil {
		s.status.LastError = err.Error()
		s.status.Phase = "error"
		st := s.status
		s.mu.Unlock()
		log.Printf("updater: check failed: %v", err)
		return st
	}
	s.recordManifestLocked(m)
	st := s.status
	s.mu.Unlock()
	return st
}

// StartApply begins downloading, verifying, swapping, and relaunching a detected update.
func (s *Service) StartApply() error {
	s.mu.Lock()
	if s.status.Applying {
		s.mu.Unlock()
		return errors.New("update already in progress")
	}
	if !s.status.UpdateAvailable || s.pendingAsset == nil {
		s.mu.Unlock()
		return errors.New("no update available")
	}
	asset := *s.pendingAsset
	commit := s.status.AvailableCommit
	s.status.Applying = true
	s.status.Phase = "downloading"
	s.status.LastError = ""
	s.mu.Unlock()

	go s.applyAsset(asset, commit)
	return nil
}

func (s *Service) applyAsset(asset Asset, commit string) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()

	targetExe := s.cfg.TargetExePath
	newPath := targetExe + ".new"
	log.Printf("updater: downloading %s -> %s", short(commit), targetExe)
	if err := s.client.Download(ctx, asset, newPath); err != nil {
		log.Printf("updater: download failed: %v", err)
		s.set(func(st *Status) {
			st.Applying = false
			st.Phase = "error"
			st.LastError = err.Error()
		})
		return
	}
	s.set(func(st *Status) {
		st.Pending = commit
		st.Phase = "installing"
	})
	log.Printf("updater: installing %s at %s", short(commit), targetExe)
	hadOld, err := Install(targetExe, newPath)
	if err != nil {
		log.Printf("updater: install failed: %v", err)
		_ = os.Remove(newPath)
		s.set(func(st *Status) {
			st.Applying = false
			st.Phase = "error"
			st.LastError = err.Error()
		})
		return
	}
	s.set(func(st *Status) {
		st.Phase = "relaunching"
	})
	// Give the dashboard's 1s poll a moment to observe "relaunching" before exiting.
	time.Sleep(300 * time.Millisecond)
	if s.hooks.Apply != nil {
		if err := s.hooks.Apply(targetExe); err != nil {
			log.Printf("updater: relaunch failed, rolling back: %v", err)
			if rbErr := RollbackInstall(targetExe, newPath, hadOld); rbErr != nil {
				log.Printf("updater: ROLLBACK FAILED: %v (previous binary at %s.old)", rbErr, targetExe)
			}
			s.set(func(st *Status) {
				st.Applying = false
				st.Phase = "error"
				st.LastError = fmt.Sprintf("relaunch: %v", err)
			})
		}
	}
}

func (s *Service) recordManifestLocked(m Manifest) {
	s.status.LastError = ""
	if !IsNewer(m, s.cfg.CurrentCommit, s.cfg.CurrentBuilt) {
		s.status.UpdateAvailable = false
		s.status.AvailableVersion = ""
		s.status.AvailableCommit = ""
		s.status.AvailableBuiltAt = ""
		s.status.AvailableSize = 0
		s.status.ReleaseURL = ""
		s.status.Pending = ""
		s.status.Phase = "idle"
		s.pendingManifest = nil
		s.pendingAsset = nil
		return
	}
	asset, ok := m.Assets[PlatformKey()]
	if !ok {
		log.Printf("updater: manifest %s has no asset for %s", short(m.Commit), PlatformKey())
		s.status.UpdateAvailable = false
		s.status.Phase = "idle"
		s.pendingManifest = nil
		s.pendingAsset = nil
		return
	}
	availVer := strings.TrimSpace(m.Version)
	if availVer == "" {
		availVer = short(m.Commit)
	}
	relURL := ""
	if repo := strings.TrimSpace(s.cfg.Repo); repo != "" {
		if strings.TrimSpace(m.Version) != "" {
			relURL = "https://github.com/" + repo + "/releases/tag/" + strings.TrimSpace(m.Version)
		} else {
			relURL = "https://github.com/" + repo + "/releases/latest"
		}
	}
	mCopy := m
	aCopy := asset
	s.pendingManifest = &mCopy
	s.pendingAsset = &aCopy
	s.status.UpdateAvailable = true
	s.status.AvailableVersion = availVer
	s.status.AvailableCommit = m.Commit
	s.status.AvailableBuiltAt = m.BuiltAt
	s.status.AvailableSize = asset.Size
	s.status.ReleaseURL = relURL
	s.status.Phase = "available"
}

func (s *Service) checkOnce(ctx context.Context) {
	s.mu.Lock()
	if s.status.Applying {
		s.mu.Unlock()
		return
	}
	s.mu.Unlock()

	m, err := s.client.FetchManifest(ctx)
	s.mu.Lock()
	s.status.LastCheck = time.Now()
	if err != nil {
		s.status.LastError = err.Error()
		if !s.status.UpdateAvailable {
			s.status.Phase = "error"
		}
		s.mu.Unlock()
		log.Printf("updater: check failed: %v", err)
		return
	}
	s.recordManifestLocked(m)
	avail := s.status.UpdateAvailable
	var asset Asset
	if s.pendingAsset != nil {
		asset = *s.pendingAsset
	}
	s.mu.Unlock()

	if !avail || s.cfg.NotifyOnly {
		return
	}

	targetExe := s.cfg.TargetExePath
	newPath := targetExe + ".new"
	log.Printf("updater: update available %s -> %s; downloading", short(s.cfg.CurrentCommit), short(m.Commit))
	if err := s.client.Download(ctx, asset, newPath); err != nil {
		s.set(func(st *Status) { st.LastError = err.Error(); st.Phase = "error" })
		log.Printf("updater: download failed: %v", err)
		return
	}
	s.set(func(st *Status) { st.Pending = m.Commit })

	if !s.waitUntilIdle(ctx) {
		_ = os.Remove(newPath)
		return
	}
	// Re-check the toggle: the user may have disabled updates while we waited.
	if s.hooks.Enabled != nil && !s.hooks.Enabled() {
		_ = os.Remove(newPath)
		return
	}

	s.set(func(st *Status) { st.Applying = true; st.Phase = "installing" })
	log.Printf("updater: installing %s", short(m.Commit))
	hadOld, err := Install(targetExe, newPath)
	if err != nil {
		s.set(func(st *Status) { st.Applying = false; st.Phase = "error"; st.LastError = err.Error() })
		log.Printf("updater: install failed: %v", err)
		_ = os.Remove(newPath)
		return
	}
	if s.hooks.Apply != nil {
		if err := s.hooks.Apply(targetExe); err != nil {
			log.Printf("updater: relaunch failed, rolling back: %v", err)
			if rbErr := RollbackInstall(targetExe, newPath, hadOld); rbErr != nil {
				log.Printf("updater: ROLLBACK FAILED: %v (previous binary at %s.old)", rbErr, targetExe)
			}
			s.set(func(st *Status) { st.Applying = false; st.Phase = "error"; st.LastError = fmt.Sprintf("relaunch: %v", err) })
		}
	}
}

// waitUntilIdle returns true once the model server has no in-flight work (or no model runs).
func (s *Service) waitUntilIdle(ctx context.Context) bool {
	var unknownSince time.Time
	idleStreak := 0
	for {
		endpoint := ""
		if s.hooks.Endpoint != nil {
			endpoint = s.hooks.Endpoint()
		}
		if endpoint == "" {
			return true // nothing serving: safe to restart now
		}
		key := ""
		if s.hooks.APIKey != nil {
			key = s.hooks.APIKey()
		}
		switch ProbeIdle(ctx, s.hc, endpoint, key) {
		case Idle:
			unknownSince = time.Time{}
			idleStreak++
			if idleStreak >= 2 { // two consecutive idle probes, avoids racing a request that just arrived
				return true
			}
		case Busy:
			unknownSince = time.Time{}
			idleStreak = 0
		default:
			idleStreak = 0
			if unknownSince.IsZero() {
				unknownSince = time.Now()
			} else if time.Since(unknownSince) >= s.cfg.UnknownIdleMax {
				log.Printf("updater: cannot determine server activity for %s; proceeding", s.cfg.UnknownIdleMax)
				return true
			}
		}
		select {
		case <-ctx.Done():
			return false
		case <-time.After(s.cfg.IdleEvery):
		}
	}
}

func short(c string) string {
	if len(c) > 7 {
		return c[:7]
	}
	if c == "" {
		return "dev"
	}
	return c
}
