package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"
)

// VerifyUpstreamLlamaCppSchema checks that an introspected llama-server --help schema still exposes all core flags
// required by LlamaWatcher and validates every built-in starter template without unknown-flag warnings.
func VerifyUpstreamLlamaCppSchema(schema *RuntimeSchema) []string {
	var issues []string
	if schema == nil || !schema.Available {
		return []string{"runtime schema is unavailable"}
	}
	requiredFlags := []string{
		"host",
		"port",
		"model",
		"ctx-size",
		"n-gpu-layers",
		"flash-attn",
		"cache-type-k",
		"cache-type-v",
		"jinja",
		"threads",
	}
	for _, flag := range requiredFlags {
		_, inFlags := schema.Flags[flag]
		_, inAliases := schema.Aliases[flag]
		if !inFlags && !inAliases {
			issues = append(issues, fmt.Sprintf("missing core llama-server flag --%s", flag))
		}
	}

	adapter, err := ResolveEngine(EngineLlamaCpp)
	if err != nil {
		return append(issues, err.Error())
	}
	for _, tpl := range adapter.ListTemplates() {
		raw, rerr := adapter.RenderTemplateYAML(tpl.ID, tpl.DefaultName, "/models")
		if rerr != nil {
			issues = append(issues, fmt.Sprintf("template %s render error: %v", tpl.ID, rerr))
			continue
		}
		rc, perr := ParseRunConfigYAML(raw, tpl.SuggestedID)
		if perr != nil {
			issues = append(issues, fmt.Sprintf("template %s parse error: %v", tpl.ID, perr))
			continue
		}
		for _, w := range adapter.ValidateArgs(rc, schema) {
			issues = append(issues, fmt.Sprintf("template %s schema warning: %s", tpl.ID, w))
		}
	}
	return issues
}

func TestUpstreamLlamaCppSchemaContract(t *testing.T) {
	const sampleHelp = `----- common params -----
--host HOST                             ip address to listen (default: 127.0.0.1)
--port PORT                             port to listen (default: 8080)
-m, --model FNAME                       model path to load
--mmproj FILE                           path to multimodal projector file
-c, --ctx-size N                        size of the prompt context
-ngl, --n-gpu-layers N                  max layers to offload to GPU
-fa, --flash-attn [on|off|auto]         set Flash Attention use
-ctk, --cache-type-k TYPE               KV cache data type for K
-ctv, --cache-type-v TYPE               KV cache data type for V
--jinja                                 use jinja template for chat
-t, --threads N                         number of CPU threads
--temp N                                temperature
--top-k N                               top-k sampling
--top-p N                               top-p sampling
--min-p N                               min-p sampling
--reasoning-budget N                    reasoning token budget
`
	schema := ParseHelpOutput(sampleHelp, "version: b99999 (upstream-contract)")
	schema.Available = true
	if issues := VerifyUpstreamLlamaCppSchema(schema); len(issues) > 0 {
		t.Fatalf("schema contract check failed: %v", issues)
	}
}

func TestUpstreamLlamaCppBinaryCompat(t *testing.T) {
	binPath := strings.TrimSpace(os.Getenv("LLAMAWATCHER_UPSTREAM_LLAMA_SERVER"))
	if binPath == "" {
		t.Skip("set LLAMAWATCHER_UPSTREAM_LLAMA_SERVER to run live llama-server upstream contract checks")
	}

	schema := LoadRuntimeSchemaForExecutableWithEngine(EngineLlamaCpp, binPath)
	if !schema.Available {
		t.Fatalf("LoadRuntimeSchemaForExecutable(%s) failed: %s", binPath, schema.Error)
	}
	t.Logf("Introspected upstream llama-server version=%q flags=%d", schema.Version, len(schema.Flags))
	if issues := VerifyUpstreamLlamaCppSchema(schema); len(issues) > 0 {
		t.Fatalf("upstream CLI contract regressions detected:\n%s", strings.Join(issues, "\n"))
	}

	modelPath := strings.TrimSpace(os.Getenv("LLAMAWATCHER_UPSTREAM_MODEL"))
	if modelPath == "" {
		return
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	_ = ln.Close()

	cmd := exec.Command(binPath, "--host", "127.0.0.1", "--port", fmt.Sprintf("%d", port), "--model", modelPath, "--ctx-size", "512", "--n-gpu-layers", "0")
	var logs bytes.Buffer
	cmd.Stdout = &logs
	cmd.Stderr = &logs
	if err := cmd.Start(); err != nil {
		t.Fatalf("start upstream llama-server: %v", err)
	}
	defer func() {
		if cmd.Process != nil {
			_ = cmd.Process.Kill()
			_ = cmd.Wait()
		}
	}()

	baseURL := fmt.Sprintf("http://127.0.0.1:%d", port)
	client := &http.Client{Timeout: 10 * time.Second}
	deadline := time.Now().Add(45 * time.Second)
	healthy := false
	for time.Now().Before(deadline) {
		resp, gerr := client.Get(baseURL + "/health")
		if gerr == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				healthy = true
				break
			}
		}
		time.Sleep(500 * time.Millisecond)
	}
	if !healthy {
		t.Fatalf("llama-server did not become healthy in time; logs:\n%s", logs.String())
	}

	modelsResp, err := client.Get(baseURL + "/v1/models")
	if err != nil || modelsResp.StatusCode != http.StatusOK {
		t.Fatalf("/v1/models failed: err=%v resp=%+v", err, modelsResp)
	}
	_ = modelsResp.Body.Close()

	chatBody := `{"model":"local","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":16,"temperature":0}`
	chatResp, err := client.Post(baseURL+"/v1/chat/completions", "application/json", strings.NewReader(chatBody))
	if err != nil {
		t.Fatalf("/v1/chat/completions error: %v", err)
	}
	rawBody, _ := io.ReadAll(chatResp.Body)
	_ = chatResp.Body.Close()
	if chatResp.StatusCode != http.StatusOK {
		t.Fatalf("/v1/chat/completions status=%d body=%s", chatResp.StatusCode, string(rawBody))
	}
	var parsed map[string]any
	if err := json.Unmarshal(rawBody, &parsed); err != nil {
		t.Fatalf("invalid JSON from /v1/chat/completions: %v", err)
	}
	if _, ok := parsed["choices"]; !ok {
		t.Fatalf("expected choices in /v1/chat/completions response: %s", string(rawBody))
	}
}
