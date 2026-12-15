package config

import (
	"reflect"
	"strings"
	"testing"
)

func TestImportPowerShellMultilineAndEnv(t *testing.T) {
	cmd := "$env:GGML_CUDA_ENABLE_UNIFIED_MEMORY=\"1\"; `\n" +
		"& \"C:\\llamacpp\\llama-server.exe\" `\n" +
		"  -m \"D:\\My Models\\Qwen3.5-35B-A3B.gguf\" `\n" +
		"  --mmproj \"D:\\My Models\\mmproj.gguf\" `\n" +
		"  --host 0.0.0.0 `\n" +
		"  --port 8081 `\n" +
		"  -ngl 999 -c 32768 --flash-attn=on --jinja `\n" +
		"  -ot \".ffn_.*_exps.=CPU\" `\n" +
		"  --override-tensor \"blk\\.0\\.ffn=GPU\""

	res, err := ImportCommand(cmd, DefaultsConfig{})
	if err != nil {
		t.Fatalf("ImportCommand: %v", err)
	}
	if len(res.Warnings) != 0 {
		t.Fatalf("expected no warnings, got %v", res.Warnings)
	}
	rc := res.Config
	if rc.RuntimeDir != `C:\llamacpp` || rc.Binary != "llama-server.exe" {
		t.Fatalf("runtime mismatch: dir=%q bin=%q", rc.RuntimeDir, rc.Binary)
	}
	if rc.Host != "0.0.0.0" || rc.Port != 8081 {
		t.Fatalf("host/port mismatch: %s:%d", rc.Host, rc.Port)
	}
	if rc.Model != `D:\My Models\Qwen3.5-35B-A3B.gguf` || rc.MMProj != `D:\My Models\mmproj.gguf` {
		t.Fatalf("model/mmproj mismatch: %q / %q", rc.Model, rc.MMProj)
	}
	if rc.Env["GGML_CUDA_ENABLE_UNIFIED_MEMORY"] != "1" {
		t.Fatalf("env mismatch: %+v", rc.Env)
	}
	if rc.Args["n-gpu-layers"] != 999 || rc.Args["ctx-size"] != 32768 || rc.Args["flash-attn"] != "on" || rc.Args["jinja"] != true {
		t.Fatalf("args mismatch: %+v", rc.Args)
	}
	gotOT, ok := rc.Args["override-tensor"].([]any)
	wantOT := []any{".ffn_.*_exps.=CPU", `blk\.0\.ffn=GPU`}
	if !ok || !reflect.DeepEqual(gotOT, wantOT) {
		t.Fatalf("repeated override-tensor mismatch: got %#v, want %#v", rc.Args["override-tensor"], wantOT)
	}
	if _, err := ParseRunConfigYAML(res.RawYAML, res.SuggestedID); err != nil {
		t.Fatalf("generated YAML failed ParseRunConfigYAML: %v\n%s", err, res.RawYAML)
	}
}

func TestImportBashAndWarnings(t *testing.T) {
	cmd := `CUDA_VISIBLE_DEVICES=0 /opt/llama.cpp/llama-server \
  --model /models/gemma-4.gguf \
  --port 99999 \
  -ngl -1 \
  extra-token | tee server.log`

	res, err := ImportCommand(cmd, DefaultsConfig{})
	if err != nil {
		t.Fatalf("ImportCommand: %v", err)
	}
	if res.Config.Port != 8080 {
		t.Fatalf("expected invalid port to fall back to 8080, got %d", res.Config.Port)
	}
	if res.Config.Args["n-gpu-layers"] != -1 {
		t.Fatalf("expected negative integer -ngl -1 parsed cleanly, got %#v", res.Config.Args["n-gpu-layers"])
	}
	if len(res.Config.ExtraArgs) != 1 || res.Config.ExtraArgs[0] != "extra-token" {
		t.Fatalf("expected extra-token in extra_args, got %v", res.Config.ExtraArgs)
	}
	joinedWarnings := strings.Join(res.Warnings, "\n")
	for _, want := range []string{"invalid --port", "extra-token", `operator "|"`} {
		if !strings.Contains(joinedWarnings, want) {
			t.Fatalf("expected warning mentioning %q, got:\n%s", want, joinedWarnings)
		}
	}
}
