package instance

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"
	"time"
)

func TestWriteReadRemovePIDOwnership(t *testing.T) {
	dir := t.TempDir()
	otherPID := os.Getpid() + 99999
	info := Info{
		PID:       otherPID,
		URL:       "http://127.0.0.1:7860",
		Host:      "127.0.0.1",
		Port:      7860,
		BaseDir:   dir,
		StartedAt: time.Now().UTC(),
	}
	if err := Write(dir, info); err != nil {
		t.Fatalf("Write: %v", err)
	}
	got, err := Read(dir)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if got.PID != otherPID || got.URL != info.URL {
		t.Fatalf("unexpected Read result: %+v", got)
	}

	// Remove must not delete an instance file owned by a different PID.
	if err := Remove(dir); err != nil {
		t.Fatalf("Remove mismatch PID: %v", err)
	}
	if _, err := os.Stat(Path(dir)); err != nil {
		t.Fatalf("expected instance file to remain for other PID: %v", err)
	}

	// Now write with our own PID and verify Remove deletes it.
	info.PID = os.Getpid()
	if err := Write(dir, info); err != nil {
		t.Fatalf("Write self PID: %v", err)
	}
	if err := Remove(dir); err != nil {
		t.Fatalf("Remove self PID: %v", err)
	}
	if _, err := os.Stat(Path(dir)); !os.IsNotExist(err) {
		t.Fatalf("expected instance file removed, got err=%v", err)
	}
}

func TestCheckExistingLiveAndStale(t *testing.T) {
	dir := t.TempDir()

	// Stale/unreachable URL should report false.
	if err := Write(dir, Info{PID: os.Getpid(), URL: "http://127.0.0.1:1"}); err != nil {
		t.Fatalf("Write stale: %v", err)
	}
	if _, live := CheckExisting(context.Background(), dir); live {
		t.Fatal("expected stale endpoint to return live=false")
	}

	// Non-LlamaWatcher HTTP server should report false.
	foreign := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer foreign.Close()
	if err := Write(dir, Info{PID: os.Getpid(), URL: foreign.URL}); err != nil {
		t.Fatalf("Write foreign: %v", err)
	}
	if _, live := CheckExisting(context.Background(), dir); live {
		t.Fatal("expected non-llamawatcher endpoint to return live=false")
	}

	// Valid LlamaWatcher /api/auth/status should report true.
	lw := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/auth/status" {
			http.NotFound(w, r)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"setup_required": false,
			"authenticated":  false,
		})
	}))
	defer lw.Close()
	if err := Write(dir, Info{PID: os.Getpid(), URL: lw.URL}); err != nil {
		t.Fatalf("Write live: %v", err)
	}
	got, live := CheckExisting(context.Background(), dir)
	if !live || got.URL != lw.URL {
		t.Fatalf("expected live=true for valid daemon, got live=%v info=%+v", live, got)
	}
}

func TestCheckExistingHTTPSLoopback(t *testing.T) {
	dir := t.TempDir()

	tlsSrv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/auth/status" {
			http.NotFound(w, r)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"setup_required": false,
			"authenticated":  true,
		})
	}))
	defer tlsSrv.Close()

	if err := Write(dir, Info{PID: os.Getpid(), URL: tlsSrv.URL, TLS: true}); err != nil {
		t.Fatalf("Write https instance: %v", err)
	}
	got, live := CheckExisting(context.Background(), dir)
	if !live || !got.TLS || got.URL != tlsSrv.URL {
		t.Fatalf("expected live=true and TLS=true for loopback HTTPS daemon, got live=%v info=%+v", live, got)
	}

	for _, host := range []string{"127.0.0.1", "localhost", "::1", "[::1]"} {
		if !isLoopbackHost(host) {
			t.Errorf("expected isLoopbackHost(%q)=true", host)
		}
	}
	for _, host := range []string{"192.168.1.50", "ad-gamerig", "example.com", ""} {
		if isLoopbackHost(host) {
			t.Errorf("expected isLoopbackHost(%q)=false", host)
		}
	}
}
