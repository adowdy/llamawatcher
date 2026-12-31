package config

import (
	"net"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestParseAndBuildCommand(t *testing.T) {
	tmpDir := t.TempDir()
	binName := "llama-server"
	if runtime.GOOS == "windows" {
		binName = "llama-server.exe"
	}
	fakeExe := filepath.Join(tmpDir, binName)
	if err := os.WriteFile(fakeExe, []byte("stub"), 0o755); err != nil {
		t.Fatalf("write stub binary: %v", err)
	}

	raw := `
name: Test Config
runtime_dir: ` + tmpDir + `
host: 0.0.0.0
port: 8085
model: C:\weights\model.gguf
mmproj: C:\weights\mmproj.gguf
env:
  CUDA_VISIBLE_DEVICES: "0"
args:
  ctx-size: 65536
  -ngl: 99
  jinja: true
  no-mmap: false
  override-tensor:
    - per_layer_token_embd=CPU
    - blk.0.ffn=GPU
extra_args:
  - --verbose
`

	rc, err := ParseRunConfigYAML(raw, "test-cfg")
	if err != nil {
		t.Fatalf("ParseRunConfigYAML: %v", err)
	}

	app := DefaultAppConfig()
	preview := BuildCommand(app, rc)

	if len(preview.LaunchErrors) != 0 {
		t.Fatalf("expected no launch errors, got %v", preview.LaunchErrors)
	}
	if preview.ExePath != fakeExe {
		t.Fatalf("expected exe %q, got %q", fakeExe, preview.ExePath)
	}
	if preview.EndpointURL != "http://127.0.0.1:8085" {
		t.Fatalf("unexpected endpoint URL: %s", preview.EndpointURL)
	}
	if preview.Env["CUDA_VISIBLE_DEVICES"] != "0" {
		t.Fatalf("expected env CUDA_VISIBLE_DEVICES=0, got %v", preview.Env)
	}

	joined := strings.Join(preview.Args, " ")
	for _, want := range []string{
		"--host 0.0.0.0",
		"--port 8085",
		"--model C:\\weights\\model.gguf",
		"--mmproj C:\\weights\\mmproj.gguf",
		"--ctx-size 65536",
		"-ngl 99",
		"--jinja",
		"--override-tensor per_layer_token_embd=CPU",
		"--override-tensor blk.0.ffn=GPU",
		"--verbose",
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("expected %q in args %q", want, joined)
		}
	}
	if strings.Contains(joined, "--no-mmap") {
		t.Errorf("did not expect false bool flag --no-mmap in args %q", joined)
	}
}

func TestValidateID(t *testing.T) {
	for _, good := range []string{"qwen4-35b_v2", "muse-glimmer-1.5-30b-basalt-nvfp4", "llama-3.3-70b"} {
		if err := ValidateID(good); err != nil {
			t.Errorf("expected valid ID %q, got %v", good, err)
		}
	}
	for _, bad := range []string{"_app", ".hidden", "../escape", "a..b", "trailing.", "bad space", "a/b", `a\b`, ""} {
		if err := ValidateID(bad); err == nil {
			t.Errorf("expected error for invalid ID %q", bad)
		}
	}

	// Every committed example run config filename must pass ValidateID so it can be edited/renamed/deleted in the UI.
	examplesDir := filepath.Join("..", "..", "configs", "examples")
	entries, err := os.ReadDir(examplesDir)
	if err != nil {
		t.Fatalf("ReadDir(%s): %v", examplesDir, err)
	}
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || strings.HasPrefix(name, "_") {
			continue
		}
		ext := strings.ToLower(filepath.Ext(name))
		if ext != ".yaml" && ext != ".yml" {
			continue
		}
		id := strings.TrimSuffix(name, filepath.Ext(name))
		if err := ValidateID(id); err != nil {
			t.Errorf("example config %s has invalid ID %q: %v", name, id, err)
		}
	}
}

func TestCheckPortInUse(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	if !CheckPortInUse("0.0.0.0", port) {
		_ = ln.Close()
		t.Fatalf("expected CheckPortInUse true on active listener port %d", port)
	}
	_ = ln.Close()
	if CheckPortInUse("127.0.0.1", port) {
		t.Fatalf("expected CheckPortInUse false after listener closed on port %d", port)
	}
}

func TestSetAllowRemoteRunYAML(t *testing.T) {
	dir := t.TempDir()
	raw := "# Keep this comment\nname: Test Model\nmodel: model.gguf\nport: 8080\n"
	rc, err := SaveRunConfigYAML(dir, "test-model", raw)
	if err != nil {
		t.Fatal(err)
	}
	if rc.AllowRemoteRun {
		t.Fatal("expected AllowRemoteRun default false")
	}
	if rc.UpdatedAt.IsZero() {
		t.Fatal("expected UpdatedAt populated from file mod time")
	}
	updated, err := SetAllowRemoteRunYAML(dir, "test-model", true)
	if err != nil {
		t.Fatalf("SetAllowRemoteRunYAML(true): %v", err)
	}
	if !updated.AllowRemoteRun || !strings.Contains(updated.RawYAML, "# Keep this comment") {
		t.Fatalf("expected AllowRemoteRun=true and preserved comment, got:\n%s", updated.RawYAML)
	}
	disabled, err := SetAllowRemoteRunYAML(dir, "test-model", false)
	if err != nil {
		t.Fatalf("SetAllowRemoteRunYAML(false): %v", err)
	}
	if disabled.AllowRemoteRun {
		t.Fatal("expected AllowRemoteRun=false after disable")
	}
}
