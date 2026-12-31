package instance

import (
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// Info records the running LlamaWatcher daemon endpoint and PID in data/instance.json.
type Info struct {
	PID       int       `json:"pid"`
	URL       string    `json:"url"`
	Host      string    `json:"host"`
	Port      int       `json:"port"`
	TLS       bool      `json:"tls,omitempty"`
	BaseDir   string    `json:"base_dir"`
	StartedAt time.Time `json:"started_at"`
}

// Path returns the canonical instance.json file path inside dataDir.
func Path(dataDir string) string {
	return filepath.Join(dataDir, "instance.json")
}

// Write atomically writes info to data/instance.json with 0600 permissions.
func Write(dataDir string, info Info) error {
	if err := os.MkdirAll(dataDir, 0o700); err != nil {
		return fmt.Errorf("create data dir %s: %w", dataDir, err)
	}
	b, err := json.MarshalIndent(info, "", "  ")
	if err != nil {
		return err
	}
	target := Path(dataDir)
	tmp, err := os.CreateTemp(dataDir, "instance-*.json.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(b); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Chmod(0o600); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return os.Rename(tmpName, target)
}

// Read parses data/instance.json if present.
func Read(dataDir string) (Info, error) {
	data, err := os.ReadFile(Path(dataDir))
	if err != nil {
		return Info{}, err
	}
	var info Info
	if err := json.Unmarshal(data, &info); err != nil {
		return Info{}, err
	}
	return info, nil
}

// Remove deletes data/instance.json only when it belongs to the current process PID.
func Remove(dataDir string) error {
	info, err := Read(dataDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	if info.PID != os.Getpid() {
		return nil
	}
	err = os.Remove(Path(dataDir))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	return err
}

// ProbeLive verifies whether info points to a responsive LlamaWatcher HTTP/HTTPS server.
func ProbeLive(ctx context.Context, info Info) bool {
	baseURL := strings.TrimRight(strings.TrimSpace(info.URL), "/")
	if baseURL == "" {
		return false
	}
	probeCtx, cancel := context.WithTimeout(ctx, 800*time.Millisecond)
	defer cancel()

	req, err := http.NewRequestWithContext(probeCtx, http.MethodGet, baseURL+"/api/auth/status", nil)
	if err != nil {
		return false
	}
	client := &http.Client{Timeout: 800 * time.Millisecond}
	if u, parseErr := url.Parse(baseURL); parseErr == nil && strings.EqualFold(u.Scheme, "https") && isLoopbackHost(u.Hostname()) {
		// Allow self-signed / LAN-hostname certs when probing our own loopback daemon for single-instance detection.
		tr := &http.Transport{
			TLSClientConfig: &tls.Config{InsecureSkipVerify: true}, //nolint:gosec // loopback single-instance liveness probe only
		}
		defer tr.CloseIdleConnections()
		client.Transport = tr
	}
	resp, err := client.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false
	}
	var payload map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		return false
	}
	_, hasSetup := payload["setup_required"].(bool)
	_, hasAuth := payload["authenticated"].(bool)
	return hasSetup || hasAuth
}

func isLoopbackHost(host string) bool {
	h := strings.TrimSpace(strings.Trim(host, "[]"))
	if strings.EqualFold(h, "localhost") {
		return true
	}
	ip := net.ParseIP(h)
	return ip != nil && ip.IsLoopback()
}

// CheckExisting checks whether a live LlamaWatcher daemon is already recorded in data/instance.json.
func CheckExisting(ctx context.Context, dataDir string) (Info, bool) {
	info, err := Read(dataDir)
	if err != nil {
		return Info{}, false
	}
	if !ProbeLive(ctx, info) {
		return Info{}, false
	}
	return info, true
}
