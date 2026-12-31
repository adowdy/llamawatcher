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
