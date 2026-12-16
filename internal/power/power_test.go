package power

import (
	"context"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type mockExecutor struct {
	mu           sync.Mutex
	openCount    int
	gracefulHits int
	abortHits    int
	executed     []string
	execForce    []bool
	execErr      error
	execDoneCh   chan struct{}
}

func (m *mockExecutor) RequestGracefulClose(_ context.Context) (int, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.gracefulHits++
	return m.openCount, nil
}

func (m *mockExecutor) CountOpenApps(_ context.Context) int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.openCount
}

func (m *mockExecutor) ExecutePower(_ context.Context, action string, force bool) error {
	m.mu.Lock()
	m.executed = append(m.executed, action)
	m.execForce = append(m.execForce, force)
	err := m.execErr
	ch := m.execDoneCh
	m.mu.Unlock()
	if ch != nil {
		close(ch)
	}
	return err
}

func (m *mockExecutor) AbortOS(_ context.Context) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.abortHits++
	return nil
}

func TestPowerManagerValidationAndGracefulCompletion(t *testing.T) {
	var preCalled atomic.Int32
	mgr := NewManager(func() { preCalled.Add(1) })
	mock := &mockExecutor{openCount: 0, execDoneCh: make(chan struct{})}
	mgr.SetExecutor(mock)
	mgr.SetTimings(30*time.Millisecond, 10*time.Millisecond)

	if _, err := mgr.Trigger("sleep", 60); err == nil {
		t.Fatal("expected error for invalid power action")
	}

	st, err := mgr.triggerWithDuration(ActionRestart, 2*time.Second)
	if err != nil {
		t.Fatalf("Trigger restart: %v", err)
	}
	if st.State != "pending" || st.Action != ActionRestart {
		t.Fatalf("unexpected initial status: %+v", st)
	}

	// Duplicate trigger while pending must fail.
	if _, err := mgr.Trigger(ActionShutdown, 60); err == nil {
		t.Fatal("expected error triggering while already pending")
	}

	select {
	case <-mock.execDoneCh:
	case <-time.After(1 * time.Second):
		t.Fatal("timed out waiting for graceful ExecutePower")
	}

	if preCalled.Load() != 1 {
		t.Fatalf("expected preShutdown called once, got %d", preCalled.Load())
	}
	mock.mu.Lock()
	defer mock.mu.Unlock()
	if mock.gracefulHits != 1 || len(mock.executed) != 1 || mock.executed[0] != ActionRestart || !mock.execForce[0] {
		t.Fatalf("unexpected mock execution state: hits=%d exec=%v force=%v", mock.gracefulHits, mock.executed, mock.execForce)
	}
}

func TestPowerManagerForcesAfterTimeoutWhenAppsStayOpen(t *testing.T) {
	mgr := NewManager(nil)
	mock := &mockExecutor{openCount: 3, execDoneCh: make(chan struct{})}
	mgr.SetExecutor(mock)
	mgr.SetTimings(15*time.Millisecond, 10*time.Millisecond)

	if _, err := mgr.triggerWithDuration(ActionShutdown, 80*time.Millisecond); err != nil {
		t.Fatalf("triggerWithDuration: %v", err)
	}

	select {
	case <-mock.execDoneCh:
	case <-time.After(1 * time.Second):
		t.Fatal("expected forced shutdown after 80ms timeout even with open apps")
	}

	mock.mu.Lock()
	defer mock.mu.Unlock()
	if len(mock.executed) != 1 || mock.executed[0] != ActionShutdown || !mock.execForce[0] {
		t.Fatalf("expected forced shutdown execution, got %v %v", mock.executed, mock.execForce)
	}
}

func TestPowerManagerCancelDuringCountdown(t *testing.T) {
	mgr := NewManager(nil)
	mock := &mockExecutor{openCount: 2}
	mgr.SetExecutor(mock)
	mgr.SetTimings(1*time.Second, 20*time.Millisecond)

	if _, err := mgr.triggerWithDuration(ActionRestart, 2*time.Second); err != nil {
		t.Fatalf("triggerWithDuration: %v", err)
	}
	time.Sleep(25 * time.Millisecond)

	st, err := mgr.Cancel()
	if err != nil {
		t.Fatalf("Cancel: %v", err)
	}
	if st.State != "cancelled" {
		t.Fatalf("expected cancelled state, got %+v", st)
	}

	time.Sleep(80 * time.Millisecond)
	mock.mu.Lock()
	defer mock.mu.Unlock()
	if len(mock.executed) != 0 {
		t.Fatalf("did not expect ExecutePower after cancel, got %v", mock.executed)
	}
	if mock.abortHits == 0 {
		t.Fatal("expected AbortOS called on cancel")
	}
}
