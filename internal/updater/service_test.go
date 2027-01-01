package updater

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func serviceFixture(t *testing.T, applyErr error) (*Service, string, *int) {
	t.Helper()
	payload := []byte("NEW-BINARY")
	sum := sha256.Sum256(payload)
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/latest.json":
			fmt.Fprintf(w, `{"commit":"bbb2222","built_at":"2030-01-01T00:00:00Z","assets":{%q:{"name":"x","url":%q,"sha256":%q,"size":%d}}}`,
				PlatformKey(), srv.URL+"/bin", hex.EncodeToString(sum[:]), len(payload))
		case "/bin":
			_, _ = w.Write(payload)
		}
	}))
	t.Cleanup(srv.Close)

	exe := filepath.Join(t.TempDir(), "llamawatcher.exe")
	if err := os.WriteFile(exe, []byte("OLD-BINARY"), 0o755); err != nil {
		t.Fatal(err)
	}
	applied := 0
	svc := NewService(&Client{HTTP: srv.Client(), ManifestURL: srv.URL + "/latest.json"}, Config{
		ExePath:       exe,
		CurrentCommit: "aaa1111",
		CurrentBuilt:  time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
		IdleEvery:     10 * time.Millisecond,
	}, Hooks{
		Endpoint: func() string { return "" }, // no model running -> apply immediately
		Apply:    func(_ string) error { applied++; return applyErr },
	})
	return svc, exe, &applied
}

func TestServiceAppliesUpdate(t *testing.T) {
	svc, exe, applied := serviceFixture(t, nil)
	svc.checkOnce(context.Background())
	if *applied != 1 {
		t.Fatalf("Apply called %d times, want 1", *applied)
	}
	if b, _ := os.ReadFile(exe); string(b) != "NEW-BINARY" {
		t.Fatalf("exe = %q, want NEW-BINARY", b)
	}
	if b, _ := os.ReadFile(exe + ".old"); string(b) != "OLD-BINARY" {
		t.Fatalf(".old = %q, want previous binary kept for manual rollback", b)
	}
}

func TestServiceRollsBackWhenRelaunchFails(t *testing.T) {
	svc, exe, applied := serviceFixture(t, errors.New("boom"))
	svc.checkOnce(context.Background())
	if *applied != 1 {
		t.Fatalf("Apply called %d times", *applied)
	}
	if b, _ := os.ReadFile(exe); string(b) != "OLD-BINARY" {
		t.Fatalf("exe = %q, want original restored after failed relaunch", b)
	}
	if _, err := os.Stat(exe + ".new"); !os.IsNotExist(err) {
		t.Fatal("staged .new must be cleaned up")
	}
}

func TestServiceWaitsWhileBusy(t *testing.T) {
	svc, _, _ := serviceFixture(t, nil)
	busy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"concurrency":{"running":1,"queued":0}}`))
	}))
	defer busy.Close()
	svc.hooks.Endpoint = func() string { return busy.URL }

	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()
	if svc.waitUntilIdle(ctx) {
		t.Fatal("must not report idle while a request is running")
	}
}

func TestProbeIdleStrataStatus(t *testing.T) {
	inFlight := 1
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/status" {
			http.NotFound(w, r)
			return
		}
		fmt.Fprintf(w, `{"service":"strata","concurrency":{"serving":1,"requested":1},"activity":{"requests":5,"in_flight":%d}}`, inFlight)
	}))
	defer srv.Close()

	if got := ProbeIdle(context.Background(), srv.Client(), srv.URL, ""); got != Busy {
		t.Fatalf("ProbeIdle(strata busy) = %v, want Busy", got)
	}
	inFlight = 0
	if got := ProbeIdle(context.Background(), srv.Client(), srv.URL, ""); got != Idle {
		t.Fatalf("ProbeIdle(strata idle) = %v, want Idle", got)
	}
}

func TestServiceNotifyOnlyAndStartApply(t *testing.T) {
	payload := []byte("NEW-V021-BINARY")
	sum := sha256.Sum256(payload)
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/latest.json":
			fmt.Fprintf(w, `{"version":"v0.2.1","commit":"ccc3333","built_at":"2030-01-01T00:00:00Z","assets":{%q:{"name":"lw.exe","url":%q,"sha256":%q,"size":%d}}}`,
				PlatformKey(), srv.URL+"/bin", hex.EncodeToString(sum[:]), len(payload))
		case "/bin":
			_, _ = w.Write(payload)
		}
	}))
	defer srv.Close()

	exe := filepath.Join(t.TempDir(), "llamawatcher.exe")
	if err := os.WriteFile(exe, []byte("OLD-V020-BINARY"), 0o755); err != nil {
		t.Fatal(err)
	}
	appliedCh := make(chan struct{}, 1)
	svc := NewService(&Client{HTTP: srv.Client(), ManifestURL: srv.URL + "/latest.json"}, Config{
		ExePath:        exe,
		CurrentVersion: "v0.2.0",
		CurrentCommit:  "aaa1111",
		CurrentBuilt:   time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
		Repo:           "adowdy/llamawatcher",
		NotifyOnly:     true,
	}, Hooks{
		Apply: func(_ string) error {
			appliedCh <- struct{}{}
			return nil
		},
	})

	// CheckNow in NotifyOnly mode detects update without downloading or applying.
	st := svc.CheckNow(context.Background())
	if !st.UpdateAvailable || st.AvailableVersion != "v0.2.1" || st.Applying || st.Phase != "available" {
		t.Fatalf("unexpected CheckNow status: %+v", st)
	}
	if st.ReleaseURL != "https://github.com/adowdy/llamawatcher/releases/tag/v0.2.1" {
		t.Fatalf("unexpected ReleaseURL: %q", st.ReleaseURL)
	}
	if b, _ := os.ReadFile(exe); string(b) != "OLD-V020-BINARY" {
		t.Fatalf("NotifyOnly check must not modify exe, got %q", b)
	}

	// StartApply downloads, swaps, and invokes Apply; concurrent call returns error.
	if err := svc.StartApply(); err != nil {
		t.Fatalf("StartApply: %v", err)
	}
	if err := svc.StartApply(); err == nil {
		t.Fatal("expected error from concurrent StartApply")
	}

	select {
	case <-appliedCh:
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for Apply callback")
	}
	if b, _ := os.ReadFile(exe); string(b) != "NEW-V021-BINARY" {
		t.Fatalf("exe = %q, want NEW-V021-BINARY", b)
	}
}

func TestShouldRelocateWithDirs(t *testing.T) {
	base := t.TempDir()
	downloads := filepath.Join(base, "Downloads")
	downloads2 := filepath.Join(base, "Downloads2")
	temp := filepath.Join(base, "Temp")
	portable := filepath.Join(base, "Portable")
	canonical := filepath.Join(base, "Programs", "LlamaWatcher", "llamawatcher.exe")

	cases := []struct {
		name string
		exe  string
		home string
		want bool
	}{
		{"downloads root", filepath.Join(downloads, "llamawatcher.exe"), "", true},
		{"downloads nested", filepath.Join(downloads, "sub", "llamawatcher.exe"), "", true},
		{"temp folder", filepath.Join(temp, "llamawatcher.exe"), "", true},
		{"downloads2 prefix boundary", filepath.Join(downloads2, "llamawatcher.exe"), "", false},
		{"portable folder", filepath.Join(portable, "llamawatcher.exe"), "", false},
		{"canonical folder", canonical, "", false},
		{"explicit --home overrides relocation", filepath.Join(downloads, "llamawatcher.exe"), filepath.Join(base, "my-home"), false},
	}
	for _, c := range cases {
		if got := shouldRelocateWithDirs(c.exe, c.home, []string{downloads, temp}); got != c.want {
			t.Errorf("%s: shouldRelocateWithDirs(%q, %q) = %v, want %v", c.name, c.exe, c.home, got, c.want)
		}
	}
}

func TestInstallAndRollbackNewAndExisting(t *testing.T) {
	dir := t.TempDir()
	// New target (hadOld = false)
	targetNew := filepath.Join(dir, "sub", "llamawatcher.exe")
	stagedNew := targetNew + ".new"
	if err := os.MkdirAll(filepath.Dir(stagedNew), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(stagedNew, []byte("V3"), 0o755); err != nil {
		t.Fatal(err)
	}
	hadOld, err := Install(targetNew, stagedNew)
	if err != nil || hadOld {
		t.Fatalf("Install(new) = (hadOld=%v, err=%v), want (false, nil)", hadOld, err)
	}
	if b, _ := os.ReadFile(targetNew); string(b) != "V3" {
		t.Fatalf("targetNew = %q, want V3", b)
	}
	if err := RollbackInstall(targetNew, stagedNew, hadOld); err != nil {
		t.Fatalf("RollbackInstall(new): %v", err)
	}
	if _, err := os.Stat(targetNew); !os.IsNotExist(err) {
		t.Fatalf("expected rolled-back new target removed, stat err = %v", err)
	}

	// Existing target (hadOld = true)
	targetOld := filepath.Join(dir, "existing.exe")
	stagedOld := targetOld + ".new"
	_ = os.WriteFile(targetOld, []byte("V2"), 0o755)
	_ = os.WriteFile(stagedOld, []byte("V3"), 0o755)
	hadOld, err = Install(targetOld, stagedOld)
	if err != nil || !hadOld {
		t.Fatalf("Install(existing) = (hadOld=%v, err=%v), want (true, nil)", hadOld, err)
	}
	if b, _ := os.ReadFile(targetOld); string(b) != "V3" {
		t.Fatalf("targetOld = %q, want V3", b)
	}
	if err := RollbackInstall(targetOld, stagedOld, hadOld); err != nil {
		t.Fatalf("RollbackInstall(existing): %v", err)
	}
	if b, _ := os.ReadFile(targetOld); string(b) != "V2" {
		t.Fatalf("targetOld after rollback = %q, want V2", b)
	}
}

func TestServiceRelocatesFromDownloadsToTargetDir(t *testing.T) {
	payload := []byte("V031-RELOCATED")
	sum := sha256.Sum256(payload)
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/latest.json":
			fmt.Fprintf(w, `{"version":"v0.3.1","commit":"ddd4444","built_at":"2030-01-01T00:00:00Z","assets":{%q:{"name":"lw.exe","url":%q,"sha256":%q,"size":%d}}}`,
				PlatformKey(), srv.URL+"/bin", hex.EncodeToString(sum[:]), len(payload))
		case "/bin":
			_, _ = w.Write(payload)
		}
	}))
	defer srv.Close()

	base := t.TempDir()
	downloadsExe := filepath.Join(base, "Downloads", "llamawatcher-windows-amd64.exe")
	targetExe := filepath.Join(base, "Programs", "LlamaWatcher", "llamawatcher.exe")
	if err := os.MkdirAll(filepath.Dir(downloadsExe), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(downloadsExe, []byte("V030-DOWNLOADS"), 0o755); err != nil {
		t.Fatal(err)
	}

	gotTarget := make(chan string, 1)
	svc := NewService(&Client{HTTP: srv.Client(), ManifestURL: srv.URL + "/latest.json"}, Config{
		ExePath:        downloadsExe,
		TargetExePath:  targetExe,
		Relocating:     true,
		CurrentVersion: "v0.3.0",
		CurrentCommit:  "aaa1111",
		CurrentBuilt:   time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
		NotifyOnly:     true,
	}, Hooks{
		Apply: func(installedExe string) error {
			gotTarget <- installedExe
			return nil
		},
	})

	st := svc.CheckNow(context.Background())
	if !st.UpdateAvailable || !st.WillRelocate || st.TargetExePath != targetExe {
		t.Fatalf("unexpected status before apply: %+v", st)
	}
	if err := svc.StartApply(); err != nil {
		t.Fatalf("StartApply: %v", err)
	}
	select {
	case installed := <-gotTarget:
		if installed != targetExe {
			t.Fatalf("Apply got %q, want %q", installed, targetExe)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for relocated Apply")
	}
	if b, _ := os.ReadFile(targetExe); string(b) != "V031-RELOCATED" {
		t.Fatalf("targetExe = %q, want V031-RELOCATED", b)
	}
	if b, _ := os.ReadFile(downloadsExe); string(b) != "V030-DOWNLOADS" {
		t.Fatalf("original Downloads exe should remain untouched, got %q", b)
	}
}
