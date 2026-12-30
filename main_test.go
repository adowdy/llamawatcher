package main

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/json"
	"encoding/pem"
	"math/big"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/adowdy/llamawatcher/internal/autostart"
	"github.com/adowdy/llamawatcher/internal/instance"
	"github.com/adowdy/llamawatcher/internal/settings"
)

func TestResolveStartupConfigIDPrecedence(t *testing.T) {
	st := settings.Settings{DefaultConfigID: "gemma-4-e2b", AutoStartDefault: true}
	prev := autostart.AppState{LastRunningConfigID: "qwen4-35b-a3b", WasRunning: true}

	if got := resolveStartupConfigID("cli-override", st, prev); got != "cli-override" {
		t.Fatalf("expected cli flag precedence, got %q", got)
	}
	if got := resolveStartupConfigID("", st, prev); got != "gemma-4-e2b" {
		t.Fatalf("expected AutoStartDefault precedence over last-running, got %q", got)
	}
	st.AutoStartDefault = false
	if got := resolveStartupConfigID("", st, prev); got != "qwen4-35b-a3b" {
		t.Fatalf("expected fallback to WasRunning when AutoStartDefault=false, got %q", got)
	}
	prev.WasRunning = false
	if got := resolveStartupConfigID("", st, prev); got != "" {
		t.Fatalf("expected empty when neither auto-start nor WasRunning is active, got %q", got)
	}
}

func TestShouldOpenBrowserOnLaunch(t *testing.T) {
	if !shouldOpenBrowserOnLaunch(false, false) {
		t.Fatal("expected normal launch to open browser")
	}
	if shouldOpenBrowserOnLaunch(true, false) {
		t.Fatal("expected --autostart launch to stay quiet")
	}
	if shouldOpenBrowserOnLaunch(false, true) {
		t.Fatal("expected --no-browser launch to skip opening browser")
	}
}

func TestBuildDashboardURL(t *testing.T) {
	cases := []struct {
		host string
		port int
		tls  bool
		want string
	}{
		{"127.0.0.1", 7860, false, "http://127.0.0.1:7860"},
		{"0.0.0.0", 7860, false, "http://127.0.0.1:7860"},
		{"::", 7860, false, "http://127.0.0.1:7860"},
		{"127.0.0.1", 7860, true, "https://127.0.0.1:7860"},
		{"0.0.0.0", 8443, true, "https://127.0.0.1:8443"},
		{"::1", 7860, true, "https://[::1]:7860"},
		{"ad-gamerig", 7860, true, "https://ad-gamerig:7860"},
	}
	for _, tc := range cases {
		if got := buildDashboardURL(tc.host, tc.port, tc.tls); got != tc.want {
			t.Errorf("buildDashboardURL(%q, %d, %v) = %q, want %q", tc.host, tc.port, tc.tls, got, tc.want)
		}
	}
}

func writeTestSelfSignedCert(t *testing.T, dir string) (string, string) {
	t.Helper()
	priv, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatalf("generate ecdsa key: %v", err)
	}
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		Subject:      pkix.Name{CommonName: "localhost"},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(24 * time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		IPAddresses:  []net.IP{net.ParseIP("127.0.0.1")},
		DNSNames:     []string{"localhost"},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &priv.PublicKey, priv)
	if err != nil {
		t.Fatalf("create certificate: %v", err)
	}
	keyBytes, err := x509.MarshalECPrivateKey(priv)
	if err != nil {
		t.Fatalf("marshal private key: %v", err)
	}
	certPath := filepath.Join(dir, "server.crt")
	keyPath := filepath.Join(dir, "server.key")
	if err := os.WriteFile(certPath, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), 0o600); err != nil {
		t.Fatalf("write cert: %v", err)
	}
	if err := os.WriteFile(keyPath, pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyBytes}), 0o600); err != nil {
		t.Fatalf("write key: %v", err)
	}
	return certPath, keyPath
}

func TestBuildServerTLSConfigAndServeTLS(t *testing.T) {
	dir := t.TempDir()

	// Missing cert/key returns a clear error pointing to docs/https-homelab.md.
	if _, err := buildServerTLSConfig(filepath.Join(dir, "missing.crt"), filepath.Join(dir, "missing.key")); err == nil || !strings.Contains(err.Error(), "docs/https-homelab.md") {
		t.Fatalf("expected helpful TLS load error, got %v", err)
	}

	certPath, keyPath := writeTestSelfSignedCert(t, dir)
	tlsCfg, err := buildServerTLSConfig(certPath, keyPath)
	if err != nil {
		t.Fatalf("buildServerTLSConfig: %v", err)
	}
	if tlsCfg.MinVersion != tls.VersionTLS12 || len(tlsCfg.Certificates) != 1 {
		t.Fatalf("unexpected TLS config: minVersion=%x certs=%d", tlsCfg.MinVersion, len(tlsCfg.Certificates))
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	defer ln.Close()

	srv := &http.Server{
		TLSConfig: tlsCfg,
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.TLS == nil {
				http.Error(w, "expected TLS connection", http.StatusBadRequest)
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"setup_required": false,
				"authenticated":  false,
			})
		}),
	}
	go func() { _ = srv.ServeTLS(ln, "", "") }()
	defer func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
	}()

	port := ln.Addr().(*net.TCPAddr).Port
	url := buildDashboardURL("0.0.0.0", port, true)
	if !strings.HasPrefix(url, "https://127.0.0.1:") {
		t.Fatalf("unexpected HTTPS dashboard URL: %q", url)
	}
	if !instance.ProbeLive(context.Background(), instance.Info{PID: os.Getpid(), URL: url, TLS: true}) {
		t.Fatalf("expected instance.ProbeLive to succeed against local HTTPS server %s", url)
	}
}
