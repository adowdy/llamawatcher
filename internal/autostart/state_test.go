package autostart

import "testing"

func TestStateStoreStartStopPersistence(t *testing.T) {
	dir := t.TempDir()
	store := NewStateStore(dir)

	if st := store.Load(); st.WasRunning || st.LastRunningConfigID != "" {
		t.Fatalf("expected empty initial state, got %+v", st)
	}

	if err := store.MarkStarted("gemma-4-e2b"); err != nil {
		t.Fatalf("MarkStarted: %v", err)
	}
	st := store.Load()
	if !st.WasRunning || st.LastRunningConfigID != "gemma-4-e2b" {
		t.Fatalf("expected WasRunning=true gemma-4-e2b, got %+v", st)
	}

	if err := store.MarkStopped(); err != nil {
		t.Fatalf("MarkStopped: %v", err)
	}
	st = store.Load()
	if st.WasRunning || st.LastRunningConfigID != "gemma-4-e2b" {
		t.Fatalf("expected WasRunning=false with preserved LastRunningConfigID, got %+v", st)
	}
}
