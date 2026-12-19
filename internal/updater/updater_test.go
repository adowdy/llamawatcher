package updater

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestIsNewer(t *testing.T) {
	built := time.Date(2026, 12, 19, 10, 0, 0, 0, time.UTC)
	later := built.Add(time.Hour).Format(time.RFC3339)
	earlier := built.Add(-time.Hour).Format(time.RFC3339)
	cases := []struct {
		name string
		m    Manifest
		cur  string
		want bool
	}{
		{"same commit", Manifest{Commit: "aaa", BuiltAt: later}, "aaa", false},
		{"newer", Manifest{Commit: "bbb", BuiltAt: later}, "aaa", true},
		{"older build is not a downgrade target", Manifest{Commit: "bbb", BuiltAt: earlier}, "aaa", false},
		{"dev build never updates", Manifest{Commit: "bbb", BuiltAt: later}, "", false},
		{"unparseable built_at falls back to commit inequality", Manifest{Commit: "bbb", BuiltAt: "x"}, "aaa", true},
	}
	for _, c := range cases {
		if got := IsNewer(c.m, c.cur, built); got != c.want {
			t.Errorf("%s: got %v want %v", c.name, got, c.want)
		}
	}
}

func newTestClient(srv *httptest.Server) *Client {
	return &Client{HTTP: srv.Client(), ManifestURL: srv.URL + "/latest.json"}
}

func TestDownloadVerifiesChecksum(t *testing.T) {
	payload := []byte("MZ-fake-binary")
	sum := sha256.Sum256(payload)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { _, _ = w.Write(payload) }))
	defer srv.Close()
	c := newTestClient(srv)
	dest := filepath.Join(t.TempDir(), "new.exe")

	good := Asset{URL: srv.URL + "/x", SHA256: hex.EncodeToString(sum[:]), Size: int64(len(payload))}
	if err := c.Download(context.Background(), good, dest); err != nil {
		t.Fatalf("good download: %v", err)
	}

	bad := good
	bad.SHA256 = hex.EncodeToString(make([]byte, 32))
	dest2 := filepath.Join(t.TempDir(), "bad.exe")
	if err := c.Download(context.Background(), bad, dest2); err == nil {
		t.Fatal("expected sha256 mismatch error")
	}
	if _, err := os.Stat(dest2); !os.IsNotExist(err) {
		t.Fatal("corrupt download must be removed")
	}
}

func TestDownloadRejectsForeignURL(t *testing.T) {
	c := NewClient("adowdy/llamawatcher")
	err := c.Download(context.Background(), Asset{URL: "https://evil.example/x.exe", SHA256: hex.EncodeToString(make([]byte, 32))}, filepath.Join(t.TempDir(), "x"))
	if err == nil {
		t.Fatal("expected URL allow-list rejection")
	}
}

func TestFetchManifest(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"commit":"abc1234","built_at":"2026-12-19T10:00:00Z","assets":{"windows-amd64":{"name":"llamawatcher-windows-amd64.exe","url":"u","sha256":"s"}}}`))
	}))
	defer srv.Close()
	m, err := newTestClient(srv).FetchManifest(context.Background())
	if err != nil || m.Commit != "abc1234" || m.Assets["windows-amd64"].Name == "" {
		t.Fatalf("manifest: %+v err=%v", m, err)
	}
}

func TestSwapAndRollback(t *testing.T) {
	dir := t.TempDir()
	exe := filepath.Join(dir, "llamawatcher.exe")
	nw := exe + ".new"
	_ = os.WriteFile(exe, []byte("old"), 0o755)
	_ = os.WriteFile(nw, []byte("new"), 0o755)
	if err := Swap(exe, nw); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(exe); string(b) != "new" {
		t.Fatalf("exe not replaced: %q", b)
	}
	if b, _ := os.ReadFile(exe + ".old"); string(b) != "old" {
		t.Fatalf(".old missing: %q", b)
	}

	// New binary missing: swap must restore the original.
	exe2 := filepath.Join(dir, "b.exe")
	_ = os.WriteFile(exe2, []byte("keep"), 0o755)
	if err := Swap(exe2, filepath.Join(dir, "does-not-exist")); err == nil {
		t.Fatal("expected error")
	}
	if b, _ := os.ReadFile(exe2); string(b) != "keep" {
		t.Fatalf("rollback failed: %q", b)
	}
}

func TestProbeIdle(t *testing.T) {
	mk := func(body string, code int) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/status" {
				w.WriteHeader(code)
				_, _ = w.Write([]byte(body))
				return
			}
			http.NotFound(w, r)
		}))
	}
	hc := &http.Client{Timeout: 2 * time.Second}

	idle := mk(`{"concurrency":{"running":0,"queued":0},"activity":{"in_flight":0}}`, 200)
	defer idle.Close()
	if got := ProbeIdle(context.Background(), hc, idle.URL, ""); got != Idle {
		t.Errorf("idle: got %v", got)
	}
	busy := mk(`{"concurrency":{"running":1,"queued":0}}`, 200)
	defer busy.Close()
	if got := ProbeIdle(context.Background(), hc, busy.URL, ""); got != Busy {
		t.Errorf("busy: got %v", got)
	}
	unk := mk(``, 401)
	defer unk.Close()
	if got := ProbeIdle(context.Background(), hc, unk.URL, ""); got != IdleUnknown {
		t.Errorf("unknown: got %v", got)
	}
}
