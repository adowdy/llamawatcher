// Package updater implements LlamaWatcher's self-update channel: poll a rolling
// GitHub Release manifest, download + verify the new binary, and swap it in place.
package updater

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

// Asset describes one downloadable build in the manifest.
type Asset struct {
	Name   string `json:"name"`
	URL    string `json:"url"`
	SHA256 string `json:"sha256"`
	Size   int64  `json:"size"`
}

// Manifest is the latest.json published next to the release assets.
type Manifest struct {
	Version string           `json:"version,omitempty"`
	Commit  string           `json:"commit"`
	BuiltAt string           `json:"built_at"`
	Assets  map[string]Asset `json:"assets"`
}

// PlatformKey is the manifest asset key for the running OS/arch, e.g. "windows-amd64".
func PlatformKey() string { return runtime.GOOS + "-" + runtime.GOARCH }

// ManifestURL is the stable URL of the rolling release manifest for repo ("owner/name").
func ManifestURL(repo string) string {
	return "https://github.com/" + repo + "/releases/download/latest/latest.json"
}

// Client talks to the release channel.
type Client struct {
	HTTP        *http.Client
	ManifestURL string
	// AllowedURLPrefix restricts where assets may be downloaded from (defaults to the
	// repo's release download path derived from ManifestURL).
	AllowedURLPrefix string
}

// NewClient builds a Client for a GitHub repo.
func NewClient(repo string) *Client {
	return &Client{
		HTTP:             &http.Client{Timeout: 10 * time.Minute},
		ManifestURL:      ManifestURL(repo),
		AllowedURLPrefix: "https://github.com/" + repo + "/releases/download/",
	}
}

// FetchManifest downloads and decodes latest.json.
func (c *Client) FetchManifest(ctx context.Context) (Manifest, error) {
	var m Manifest
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.ManifestURL, nil)
	if err != nil {
		return m, err
	}
	req.Header.Set("User-Agent", "llamawatcher-updater")
	req.Header.Set("Cache-Control", "no-cache")
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return m, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return m, fmt.Errorf("manifest: HTTP %d", resp.StatusCode)
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&m); err != nil {
		return m, fmt.Errorf("manifest: %w", err)
	}
	if strings.TrimSpace(m.Commit) == "" {
		return m, errors.New("manifest: missing commit")
	}
	return m, nil
}

// IsNewer reports whether m is a different, not-older build than the current one.
// A zero currentBuilt (unknown) falls back to commit inequality alone.
func IsNewer(m Manifest, currentCommit string, currentBuilt time.Time) bool {
	if currentCommit == "" || m.Commit == "" || m.Commit == currentCommit {
		return false
	}
	if mb, err := time.Parse(time.RFC3339, m.BuiltAt); err == nil && !currentBuilt.IsZero() {
		return mb.After(currentBuilt) // never downgrade
	}
	return true
}

// Download fetches the asset to dest, verifying size and sha256. dest is removed on failure.
func (c *Client) Download(ctx context.Context, a Asset, dest string) error {
	if c.AllowedURLPrefix != "" && !strings.HasPrefix(a.URL, c.AllowedURLPrefix) {
		return fmt.Errorf("asset URL %q is outside the allowed release path", a.URL)
	}
	if len(a.SHA256) != 64 {
		return errors.New("asset has no valid sha256")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, a.URL, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "llamawatcher-updater")
	req.Header.Set("Cache-Control", "no-cache")
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("download: HTTP %d", resp.StatusCode)
	}
	if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
		return err
	}
	f, err := os.OpenFile(dest, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o755)
	if err != nil {
		return err
	}
	h := sha256.New()
	n, copyErr := io.Copy(io.MultiWriter(f, h), resp.Body)
	closeErr := f.Close()
	fail := func(e error) error { _ = os.Remove(dest); return e }
	if copyErr != nil {
		return fail(copyErr)
	}
	if closeErr != nil {
		return fail(closeErr)
	}
	if a.Size > 0 && n != a.Size {
		return fail(fmt.Errorf("size mismatch: got %d want %d", n, a.Size))
	}
	if got := hex.EncodeToString(h.Sum(nil)); !strings.EqualFold(got, a.SHA256) {
		return fail(fmt.Errorf("sha256 mismatch: got %s want %s", got, a.SHA256))
	}
	return nil
}

// Swap replaces exePath with newPath. The running binary is renamed to exePath+".old"
// first (a running .exe can be renamed but not overwritten on Windows); on failure the
// original is restored.
func Swap(exePath, newPath string) error {
	old := exePath + ".old"
	_ = os.Remove(old)
	if err := os.Rename(exePath, old); err != nil {
		return fmt.Errorf("move current binary aside: %w", err)
	}
	if err := os.Rename(newPath, exePath); err != nil {
		if rbErr := os.Rename(old, exePath); rbErr != nil {
			return fmt.Errorf("install new binary: %w (rollback also failed: %v)", err, rbErr)
		}
		return fmt.Errorf("install new binary: %w", err)
	}
	return nil
}

// CleanupOld best-effort removes the previous binary left by Swap.
func CleanupOld(exePath string) { _ = os.Remove(exePath + ".old") }
