package updater

import (
	"context"
	"fmt"
	"log"
	"net/http"
	"os"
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
	// Apply is called after the new binary is swapped into place. It must relaunch the
	// app and exit; it returns an error only if relaunch failed (the swap is then rolled back).
	Apply func() error
}

// Config tunes the loop.
type Config struct {
	ExePath       string
	CurrentCommit string
	CurrentBuilt  time.Time
	CheckEvery    time.Duration // default 10m
	IdleEvery     time.Duration // default 15s
	// UnknownIdleMax bounds how long an un-probeable busy/idle state defers an update (default 30m).
	UnknownIdleMax time.Duration
}

// Status is a snapshot for logs/diagnostics.
type Status struct {
	LastCheck   time.Time `json:"last_check"`
	LastError   string    `json:"last_error,omitempty"`
	Pending     string    `json:"pending_commit,omitempty"`
	Applying    bool      `json:"applying"`
	CurrentHash string    `json:"current_commit"`
}

// Service polls the release channel and applies updates when the server is idle.
type Service struct {
	client *Client
	cfg    Config
	hooks  Hooks
	hc     *http.Client

	mu     sync.Mutex
	status Status
}

// NewService builds the update loop.
func NewService(client *Client, cfg Config, hooks Hooks) *Service {
	if cfg.CheckEvery <= 0 {
		cfg.CheckEvery = 10 * time.Minute
	}
	if cfg.IdleEvery <= 0 {
		cfg.IdleEvery = 15 * time.Second
	}
	if cfg.UnknownIdleMax <= 0 {
		cfg.UnknownIdleMax = 30 * time.Minute
	}
	return &Service{
		client: client, cfg: cfg, hooks: hooks,
		hc:     &http.Client{Timeout: 4 * time.Second},
		status: Status{CurrentHash: cfg.CurrentCommit},
	}
}

// Status returns a copy of the current state.
func (s *Service) Status() Status {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.status
}

func (s *Service) set(fn func(*Status)) {
	s.mu.Lock()
	fn(&s.status)
	s.mu.Unlock()
}

// Run blocks until ctx is done, checking for updates on an interval.
func (s *Service) Run(ctx context.Context) {
	// Small initial delay so startup (model load, tray) is not competing with a download.
	select {
	case <-ctx.Done():
		return
	case <-time.After(30 * time.Second):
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

func (s *Service) checkOnce(ctx context.Context) {
	m, err := s.client.FetchManifest(ctx)
	s.set(func(st *Status) {
		st.LastCheck = time.Now()
		st.LastError = ""
		if err != nil {
			st.LastError = err.Error()
		}
	})
	if err != nil {
		log.Printf("updater: check failed: %v", err)
		return
	}
	if !IsNewer(m, s.cfg.CurrentCommit, s.cfg.CurrentBuilt) {
		s.set(func(st *Status) { st.Pending = "" })
		return
	}
	asset, ok := m.Assets[PlatformKey()]
	if !ok {
		log.Printf("updater: manifest %s has no asset for %s", short(m.Commit), PlatformKey())
		return
	}

	newPath := s.cfg.ExePath + ".new"
	log.Printf("updater: update available %s -> %s; downloading", short(s.cfg.CurrentCommit), short(m.Commit))
	if err := s.client.Download(ctx, asset, newPath); err != nil {
		s.set(func(st *Status) { st.LastError = err.Error() })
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

	s.set(func(st *Status) { st.Applying = true })
	log.Printf("updater: installing %s", short(m.Commit))
	if err := Swap(s.cfg.ExePath, newPath); err != nil {
		s.set(func(st *Status) { st.Applying = false; st.LastError = err.Error() })
		log.Printf("updater: swap failed: %v", err)
		_ = os.Remove(newPath)
		return
	}
	if s.hooks.Apply != nil {
		if err := s.hooks.Apply(); err != nil {
			log.Printf("updater: relaunch failed, rolling back: %v", err)
			_ = os.Rename(s.cfg.ExePath, newPath)
			if rbErr := os.Rename(s.cfg.ExePath+".old", s.cfg.ExePath); rbErr != nil {
				log.Printf("updater: ROLLBACK FAILED: %v (previous binary at %s.old)", rbErr, s.cfg.ExePath)
			}
			_ = os.Remove(newPath)
			s.set(func(st *Status) { st.Applying = false; st.LastError = fmt.Sprintf("relaunch: %v", err) })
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
