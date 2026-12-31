package secrets

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adowdy/llamawatcher/internal/config"
)

func TestStoreCRUDAndGenerate(t *testing.T) {
	dir := t.TempDir()
	st, err := NewStore(dir)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	key, err := st.GenerateEngineAPIKey()
	if err != nil {
		t.Fatalf("GenerateEngineAPIKey: %v", err)
	}
	if !strings.HasPrefix(key, "lw_sk_") {
		t.Fatalf("expected lw_sk_ prefix, got %q", key)
	}
	if err := st.Set("hf_token", "hf_secret_123"); err != nil {
		t.Fatalf("Set hf_token: %v", err)
	}

	reloaded, err := NewStore(dir)
	if err != nil {
		t.Fatalf("reload NewStore: %v", err)
	}
	gotKey, ok := reloaded.Get(EngineAPIKeyName)
	if !ok || gotKey != key {
		t.Fatalf("expected reloaded key %q, got %q ok=%v", key, gotKey, ok)
	}
	names := reloaded.Names()
	if len(names) != 2 || names[0] != EngineAPIKeyName || names[1] != "hf_token" {
		t.Fatalf("unexpected secret names: %v", names)
	}
	if err := reloaded.Delete("hf_token"); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	if _, ok := reloaded.Get("hf_token"); ok {
		t.Fatal("expected hf_token deleted")
	}
}

func TestResolvePlaceholdersAndCleanup(t *testing.T) {
	dir := t.TempDir()
	runDir := filepath.Join(dir, ".run")
	st, err := NewStore(dir)
	if err != nil {
		t.Fatal(err)
	}
	_ = st.Set(EngineAPIKeyName, "lw_sk_testvalue")

	resolved, files, err := ResolveString("${secret:engine_api_key}", st, runDir)
	if err != nil || resolved != "lw_sk_testvalue" || len(files) != 0 {
		t.Fatalf("unexpected secret resolve: val=%q files=%v err=%v", resolved, files, err)
	}

	filePath, files, err := ResolveString("${secret_file:engine_api_key}", st, runDir)
	if err != nil || len(files) != 1 || filePath != files[0] {
		t.Fatalf("unexpected secret_file resolve: path=%q files=%v err=%v", filePath, files, err)
	}
	content, err := os.ReadFile(filePath)
	if err != nil || strings.TrimSpace(string(content)) != "lw_sk_testvalue" {
		t.Fatalf("unexpected temp secret file content: %q err=%v", string(content), err)
	}
	CleanupFiles(files)
	if _, err := os.Stat(filePath); !os.IsNotExist(err) {
		t.Fatalf("expected temp file cleaned up, err=%v", err)
	}

	// Missing secret returns clear error.
	if _, _, err := ResolveString("${secret:missing_key}", st, runDir); err == nil {
		t.Fatal("expected error for missing secret")
	}
}

func TestWarningsAndRedaction(t *testing.T) {
	safeRC := config.RunConfig{
		Env: map[string]string{
			"LLAMA_API_KEY": "${secret:engine_api_key}",
			"OMP_THREADS":   "8",
		},
		Args: map[string]any{
			"api-key-file": "${secret_file:engine_api_key}",
		},
	}
	if w := DetectInlineCredentialWarnings(safeRC); len(w) != 0 {
		t.Fatalf("expected no warnings for placeholder config, got %v", w)
	}
	if !UsesSecret(safeRC, EngineAPIKeyName) {
		t.Fatal("expected UsesSecret to detect engine_api_key")
	}

	unsafeRC := config.RunConfig{
		Env: map[string]string{
			"HF_TOKEN": "hf_literal_secret",
		},
		Args: map[string]any{
			"api-key": "sk-plaintext",
		},
	}
	if w := DetectInlineCredentialWarnings(unsafeRC); len(w) != 2 {
		t.Fatalf("expected 2 inline credential warnings, got %v", w)
	}
	redEnv := RedactEnv(unsafeRC.Env)
	if redEnv["HF_TOKEN"] != "[REDACTED]" {
		t.Fatalf("expected HF_TOKEN redacted, got %+v", redEnv)
	}
	redCmd := RedactCommandLine(`llama-server --api-key sk-plaintext --host 127.0.0.1`)
	if strings.Contains(redCmd, "sk-plaintext") || !strings.Contains(redCmd, "[REDACTED]") {
		t.Fatalf("expected command line redacted, got %q", redCmd)
	}
	placeholderCmd := RedactCommandLine(`llama-server --api-key ${secret:engine_api_key}`)
	if !strings.Contains(placeholderCmd, "${secret:engine_api_key}") {
		t.Fatalf("expected placeholder preserved, got %q", placeholderCmd)
	}

	yamlIn := "name: test\nenv:\n  HF_TOKEN: hf_abc\n  LLAMA_API_KEY: ${secret:engine_api_key}\nargs:\n  api-key: sk-123\n  api-key-file: ${secret_file:engine_api_key}\n  fit-max-tokens: true\n"
	yamlOut := RedactYAML(yamlIn)
	if strings.Contains(yamlOut, "hf_abc") || strings.Contains(yamlOut, "sk-123") {
		t.Fatalf("expected literals redacted in YAML:\n%s", yamlOut)
	}
	if !strings.Contains(yamlOut, "${secret:engine_api_key}") || !strings.Contains(yamlOut, "${secret_file:engine_api_key}") {
		t.Fatalf("expected placeholders preserved in YAML:\n%s", yamlOut)
	}
	if !strings.Contains(yamlOut, "fit-max-tokens: true") {
		t.Fatalf("expected fit-max-tokens NOT redacted in YAML:\n%s", yamlOut)
	}
	if IsSensitiveEnvKey("fit-max-tokens") || IsSensitiveEnvKey("max-tokens") {
		t.Fatal("expected fit-max-tokens/max-tokens not flagged as sensitive")
	}
}
