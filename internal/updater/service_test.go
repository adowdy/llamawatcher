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
		Apply:    func() error { applied++; return applyErr },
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
		Apply: func() error {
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
