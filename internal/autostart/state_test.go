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
	if st.LastRunAt["gemma-4-e2b"].IsZero() {
		t.Fatalf("expected LastRunAt for gemma-4-e2b, got %+v", st.LastRunAt)
	}

	if err := store.MarkStarted("qwen4-35b-a3b"); err != nil {
		t.Fatalf("MarkStarted second config: %v", err)
	}
	if err := store.MarkStopped(); err != nil {
		t.Fatalf("MarkStopped: %v", err)
	}
	st = store.Load()
	if st.WasRunning || st.LastRunningConfigID != "qwen4-35b-a3b" {
		t.Fatalf("expected WasRunning=false with preserved LastRunningConfigID, got %+v", st)
	}
	if st.LastRunAt["gemma-4-e2b"].IsZero() || st.LastRunAt["qwen4-35b-a3b"].IsZero() {
		t.Fatalf("expected both LastRunAt entries preserved across reloads, got %+v", st.LastRunAt)
	}
}

func TestBuildStartupCommand(t *testing.T) {
	if got := BuildStartupCommand(`C:\Apps\llamawatcher.exe`, ""); got != `"C:\Apps\llamawatcher.exe" --autostart` {
		t.Fatalf("expected no --configs flag when empty, got %q", got)
	}
	if got := BuildStartupCommand(`C:\Apps\llamawatcher.exe`, `D:\MyConfigs`); got != `"C:\Apps\llamawatcher.exe" --configs "D:\MyConfigs" --autostart` {
		t.Fatalf("expected --configs flag when set, got %q", got)
	}
	if got := BuildStartupCommandWithHome(`C:\Apps\llamawatcher.exe`, `D:\MyConfigs`, `D:\LWHome`); got != `"C:\Apps\llamawatcher.exe" --home "D:\LWHome" --configs "D:\MyConfigs" --autostart` {
		t.Fatalf("expected --home and --configs flags, got %q", got)
	}
}
