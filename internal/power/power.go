package power

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"
)

const (
	ActionRestart  = "restart"
	ActionShutdown = "shutdown"

	DefaultForceTimeout = 60 * time.Second
	DefaultMinGrace     = 5 * time.Second
	DefaultPollInterval = 2 * time.Second
)

// PowerStatus reports the current state of any pending or completed host power action.
type PowerStatus struct {
	State        string    `json:"state"` // idle | pending | executing | cancelled | failed
	Action       string    `json:"action,omitempty"`
	Phase        string    `json:"phase,omitempty"`
	StartedAt    time.Time `json:"started_at,omitempty"`
	ForceAt      time.Time `json:"force_at,omitempty"`
	RemainingSec int       `json:"remaining_sec"`
	OpenAppCount int       `json:"open_app_count"`
	Error        string    `json:"error,omitempty"`
}

// Executor abstracts OS-level desktop app closing and host restart/shutdown commands.
type Executor interface {
	RequestGracefulClose(ctx context.Context) (openApps int, err error)
	CountOpenApps(ctx context.Context) int
	ExecutePower(ctx context.Context, action string, force bool) error
	AbortOS(ctx context.Context) error
}

// Manager coordinates graceful app cleanup and forced fallback on timeout for host power actions.
type Manager struct {
	mu            sync.RWMutex
	executor      Executor
	preShutdownFn func()
	minGrace      time.Duration
	pollInterval  time.Duration
	status        PowerStatus
	cancel        context.CancelFunc
}

func NewManager(preShutdown func()) *Manager {
	return &Manager{
		executor:      newOSExecutor(),
		preShutdownFn: preShutdown,
		minGrace:      DefaultMinGrace,
		pollInterval:  DefaultPollInterval,
		status:        PowerStatus{State: "idle"},
	}
}

func (m *Manager) SetExecutor(exec Executor) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if exec != nil {
		m.executor = exec
	}
}

func (m *Manager) SetTimings(minGrace, pollInterval time.Duration) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.minGrace = minGrace
	m.pollInterval = pollInterval
}

func (m *Manager) GetStatus() PowerStatus {
	m.mu.RLock()
	defer m.mu.RUnlock()
	st := m.status
	if st.State == "pending" && !st.ForceAt.IsZero() {
		rem := int(time.Until(st.ForceAt).Seconds())
		if rem < 0 {
			rem = 0
		}
		st.RemainingSec = rem
	}
	return st
}

// Trigger starts a graceful-then-forced host restart or shutdown with the given timeout (default 60s).
func (m *Manager) Trigger(action string, timeoutSec int) (PowerStatus, error) {
	if timeoutSec <= 0 {
		timeoutSec = int(DefaultForceTimeout.Seconds())
	}
	if timeoutSec < 5 {
		timeoutSec = 5
	}
	if timeoutSec > 300 {
		timeoutSec = 300
	}
	return m.triggerWithDuration(action, time.Duration(timeoutSec)*time.Second)
}

func (m *Manager) triggerWithDuration(action string, forceTimeout time.Duration) (PowerStatus, error) {
	act := strings.ToLower(strings.TrimSpace(action))
	if act != ActionRestart && act != ActionShutdown {
		return PowerStatus{}, fmt.Errorf("invalid power action %q: must be restart or shutdown", action)
	}
	if forceTimeout <= 0 {
		forceTimeout = DefaultForceTimeout
	}

	m.mu.Lock()
	if m.status.State == "pending" || m.status.State == "executing" {
		m.mu.Unlock()
		return PowerStatus{}, fmt.Errorf("host %s is already %s", m.status.Action, m.status.State)
	}

	now := time.Now()
	forceAt := now.Add(forceTimeout)
	ctx, cancel := context.WithCancel(context.Background())

	exec := m.executor
	preFn := m.preShutdownFn
	minGrace := m.minGrace
	pollInterval := m.pollInterval

	m.cancel = cancel
	m.status = PowerStatus{
		State:        "pending",
		Action:       act,
		Phase:        "Stopping inference server...",
		StartedAt:    now,
		ForceAt:      forceAt,
		RemainingSec: int(forceTimeout.Seconds()),
	}
	st := m.status
	m.mu.Unlock()

	go m.run(ctx, cancel, act, now, forceAt, minGrace, pollInterval, exec, preFn)
	return st, nil
}

func (m *Manager) Cancel() (PowerStatus, error) {
	m.mu.Lock()
	if m.status.State != "pending" || m.cancel == nil {
		m.mu.Unlock()
		return PowerStatus{}, errors.New("no pending host power action to cancel")
	}
	cancel := m.cancel
	exec := m.executor
	m.status.State = "cancelled"
	m.status.Phase = "Cancelled"
	m.status.RemainingSec = 0
	m.cancel = nil
	st := m.status
	m.mu.Unlock()

	cancel()
	if exec != nil {
		_ = exec.AbortOS(context.Background())
	}
	return st, nil
}

func (m *Manager) run(
	ctx context.Context,
	cancel context.CancelFunc,
	action string,
	startedAt, forceAt time.Time,
	minGrace, pollInterval time.Duration,
	exec Executor,
	preFn func(),
) {
	defer cancel()

	if pollInterval <= 0 {
		pollInterval = 20 * time.Millisecond
	}

	if preFn != nil {
		preFn()
	}

	if ctx.Err() != nil {
		m.markCancelled(exec)
		return
	}

	openApps, _ := exec.RequestGracefulClose(ctx)
	m.mu.Lock()
	if m.status.State == "pending" {
		m.status.OpenAppCount = openApps
		rem := int(time.Until(forceAt).Seconds())
		if rem < 0 {
			rem = 0
		}
		m.status.Phase = fmt.Sprintf("Waiting for open apps to close (forcing %s in %ds)...", action, rem)
	}
	m.mu.Unlock()

	for {
		if ctx.Err() != nil {
			m.markCancelled(exec)
			return
		}
		now := time.Now()
		if !now.Before(forceAt) {
			break
		}

		openApps = exec.CountOpenApps(ctx)
		elapsed := now.Sub(startedAt)
		if elapsed >= minGrace && openApps == 0 {
			break
		}

		m.mu.Lock()
		if m.status.State != "pending" {
			m.mu.Unlock()
			return
		}
		m.status.OpenAppCount = openApps
		rem := int(time.Until(forceAt).Seconds())
		if rem < 0 {
			rem = 0
		}
		m.status.Phase = fmt.Sprintf("Waiting for %d open app(s) to close (forcing %s in %ds)...", openApps, action, rem)
		m.mu.Unlock()

		wait := pollInterval
		if left := time.Until(forceAt); left < wait {
			wait = left
		}
		if wait <= 0 {
			break
		}
		timer := time.NewTimer(wait)
		select {
		case <-ctx.Done():
			timer.Stop()
			m.markCancelled(exec)
			return
		case <-timer.C:
		}
	}

	if ctx.Err() != nil {
		m.markCancelled(exec)
		return
	}

	m.mu.Lock()
	if m.status.State != "pending" {
		m.mu.Unlock()
		return
	}
	m.status.State = "executing"
	m.status.RemainingSec = 0
	m.status.Phase = fmt.Sprintf("Executing forced %s...", action)
	m.cancel = nil
	m.mu.Unlock()

	if err := exec.ExecutePower(context.Background(), action, true); err != nil {
		m.mu.Lock()
		m.status.State = "failed"
		m.status.Phase = "Failed"
		m.status.Error = err.Error()
		m.mu.Unlock()
	}
}

func (m *Manager) markCancelled(exec Executor) {
	m.mu.Lock()
	m.status.State = "cancelled"
	m.status.Phase = "Cancelled"
	m.status.RemainingSec = 0
	m.cancel = nil
	m.mu.Unlock()
	if exec != nil {
		_ = exec.AbortOS(context.Background())
	}
}
