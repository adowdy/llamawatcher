package cli

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adowdy/llamawatcher/internal/instance"
)

func TestIsSubcommandAndReorderFlags(t *testing.T) {
	for _, cmd := range []string{"agent-guide", "env", "status", "configs", "run", "stop", "restart", "logs", "bench"} {
		if !IsSubcommand(cmd) {
			t.Fatalf("expected IsSubcommand(%q)=true", cmd)
		}
	}
	if IsSubcommand("--headless") || IsSubcommand("--home") {
		t.Fatal("daemon flags must not be treated as CLI subcommands")
	}
	reordered := reorderFlags([]string{"gemma-4-e2b", "--wait-healthy", "--timeout", "90"}, map[string]bool{"timeout": true})
	if strings.Join(reordered, " ") != "--wait-healthy --timeout 90 gemma-4-e2b" {
		t.Fatalf("unexpected reordered flags: %v", reordered)
	}
}

func TestCLIDiscoveryAuthAndCommands(t *testing.T) {
	homeDir := t.TempDir()
	dataDir := filepath.Join(homeDir, "data")
	if err := os.MkdirAll(dataDir, 0o700); err != nil {
		t.Fatal(err)
	}

	var gotAuth string
	var gotWait string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		switch r.URL.Path {
		case "/llms.txt":
			_, _ = w.Write([]byte("# Live Guide\n"))
		case "/api/runner/start":
			gotWait = r.URL.Query().Get("wait")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"state":            "healthy",
				"active_config_id": "gemma-4-e2b",
				"endpoint_url":     "http://127.0.0.1:8083",
			})
		case "/api/logs":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"logs": []map[string]string{
					{"stream": "stdout", "message": "line 1"},
					{"stream": "stdout", "message": "line 2"},
					{"stream": "stdout", "message": "line 3"},
				},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	if err := instance.Write(dataDir, instance.Info{PID: os.Getpid(), URL: srv.URL}); err != nil {
		t.Fatal(err)
	}

	var out, errBuf bytes.Buffer
	code := Run([]string{"agent-guide", "--home", homeDir, "--token", "lw_tok_test"}, &out, &errBuf)
	if code != 0 || !strings.Contains(out.String(), "# Live Guide") || gotAuth != "Bearer lw_tok_test" {
		t.Fatalf("agent-guide failed: code=%d out=%q err=%q auth=%q", code, out.String(), errBuf.String(), gotAuth)
	}

	out.Reset()
	errBuf.Reset()
	code = Run([]string{"run", "gemma-4-e2b", "--wait-healthy", "--home", homeDir, "--token", "lw_tok_test"}, &out, &errBuf)
	if code != 0 || gotWait != "healthy" || !strings.Contains(out.String(), "state=healthy") {
		t.Fatalf("run failed: code=%d wait=%q out=%q err=%q", code, gotWait, out.String(), errBuf.String())
	}

	out.Reset()
	errBuf.Reset()
	code = Run([]string{"logs", "--tail", "2", "--home", homeDir, "--token", "lw_tok_test"}, &out, &errBuf)
	if code != 0 || strings.Contains(out.String(), "line 1") || !strings.Contains(out.String(), "line 3") {
		t.Fatalf("logs --tail 2 failed: code=%d out=%q err=%q", code, out.String(), errBuf.String())
	}
}
