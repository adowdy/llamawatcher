package config

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestParseAndBuildPairCommand(t *testing.T) {
	tmpDir := t.TempDir()
	basaltBin := "basalt"
	llamaBin := "llama-server"
	if runtime.GOOS == "windows" {
		basaltBin = "basalt.exe"
		llamaBin = "llama-server.exe"
	}
	if err := os.WriteFile(filepath.Join(tmpDir, basaltBin), []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tmpDir, llamaBin), []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}
	plannerModel := filepath.Join(tmpDir, "Muse-Glimmer-1.5-30B-NVFP4.basalt")
	subModel := filepath.Join(tmpDir, "gemma-4-E4B-it-UD-Q4_K_XL.gguf")
	if err := os.WriteFile(plannerModel, []byte("m1"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(subModel, []byte("m2"), 0o644); err != nil {
		t.Fatal(err)
	}

	raw := `name: RTX 5090 Planner + Subagent Pair
engine: basalt
pair_alias: planner
runtime_dir: ` + tmpDir + `
host: 0.0.0.0
port: 8082
model: ` + plannerModel + `
args:
  max-context: 262144
  kv: int8
  api-key-file: ${secret_file:engine_api_key}
companion:
  name: Gemma 4 E4B (32K Subagent)
  alias: subagent
  engine: llama.cpp
  runtime_dir: ` + tmpDir + `
  model: ` + subModel + `
  args:
    ctx-size: 32768
    n-gpu-layers: 999
    flash-attn: "on"
`

	rc, err := ParseRunConfigYAML(raw, "rtx5090-pair")
	if err != nil {
		t.Fatalf("ParseRunConfigYAML: %v", err)
	}
	if !rc.IsPair() {
		t.Fatal("expected rc.IsPair()=true")
	}
	if rc.PlannerAlias() != "planner" || rc.CompanionAlias() != "subagent" {
		t.Fatalf("unexpected aliases: planner=%q companion=%q", rc.PlannerAlias(), rc.CompanionAlias())
	}

	apiRaw, isFile := ExtractPairAPIKeyRaw(rc)
	if !isFile || apiRaw != "${secret_file:engine_api_key}" {
		t.Fatalf("ExtractPairAPIKeyRaw = (%q, %v), want (${secret_file:engine_api_key}, true)", apiRaw, isFile)
	}

	// Internal loopback configs must strip external api-key flags so Pair Mux owns external auth.
	pInt := rc.PlannerInternalRunConfig(18082)
	if pInt.Host != "127.0.0.1" || pInt.Port != 18082 {
		t.Fatalf("unexpected internal planner bind: %s:%d", pInt.Host, pInt.Port)
	}
	if _, hasAuth := pInt.Args["api-key-file"]; hasAuth {
		t.Fatal("expected api-key-file stripped from internal planner config")
	}

	prev := BuildCommand(DefaultAppConfig(), rc)
	if !prev.IsPair || prev.Companion == nil {
		t.Fatalf("expected pair preview with Companion populated, got %+v", prev)
	}
	if len(prev.LaunchErrors) != 0 {
		t.Fatalf("expected no launch errors, got %v", prev.LaunchErrors)
	}
	if prev.EndpointURL != "http://127.0.0.1:8082" || prev.HealthURL != "http://127.0.0.1:8082/health" {
		t.Fatalf("unexpected public pair URLs: endpoint=%q health=%q", prev.EndpointURL, prev.HealthURL)
	}
	if prev.Engine != EngineBasalt || prev.Companion.Engine != EngineLlamaCpp {
		t.Fatalf("unexpected pair engines: planner=%q companion=%q", prev.Engine, prev.Companion.Engine)
	}

	// ApplyNetworkAndAuthDefaults must preserve companion block while updating top-level host/port/auth.
	patched := ApplyNetworkAndAuthDefaults(strings.ReplaceAll(raw, "  api-key-file: ${secret_file:engine_api_key}\n", ""), EngineBasalt, "0.0.0.0", 8082, true)
	rcPatched, err := ParseRunConfigYAML(patched, "rtx5090-pair")
	if err != nil {
		t.Fatalf("ParseRunConfigYAML(patched): %v\n%s", err, patched)
	}
	if !rcPatched.IsPair() || rcPatched.Companion.Model != subModel {
		t.Fatalf("companion block corrupted by ApplyNetworkAndAuthDefaults:\n%s", patched)
	}
	if k, isF := ExtractPairAPIKeyRaw(rcPatched); !isF || k != "${secret_file:engine_api_key}" {
		t.Fatalf("expected api-key-file injected at top-level args, got (%q, %v)\n%s", k, isF, patched)
	}
}

func TestParseAndBuildSharedWeightsPairCommand(t *testing.T) {
	tmpDir := t.TempDir()
	basaltBin := "basalt"
	if runtime.GOOS == "windows" {
		basaltBin = "basalt.exe"
	}
	if err := os.WriteFile(filepath.Join(tmpDir, basaltBin), []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}
	modelPath := filepath.Join(tmpDir, "Muse-Glimmer-1.5-30B-NVFP4.basalt")
	if err := os.WriteFile(modelPath, []byte("m1"), 0o644); err != nil {
		t.Fatal(err)
	}

	raw := `name: Shared Pair Glimmer 2x128K
engine: basalt
pair_alias: planner
runtime_dir: ` + tmpDir + `
host: 0.0.0.0
port: 8082
model: ` + modelPath + `
subagent_profile:
  alias: subagent
  planner_reasoning_effort: medium
  reasoning_effort: low
args:
  max-context: 262144
  max-running: 2
  kv-pool: 262144
  kv: int8
  api-key-file: ${secret_file:engine_api_key}
`

	rc, err := ParseRunConfigYAML(raw, "shared-glimmer")
	if err != nil {
		t.Fatalf("ParseRunConfigYAML: %v", err)
	}
	if rc.IsPair() || !rc.IsSharedPair() || !rc.UsesPairMux() {
		t.Fatalf("expected IsSharedPair=true IsPair=false UsesPairMux=true, got isPair=%v isShared=%v mux=%v", rc.IsPair(), rc.IsSharedPair(), rc.UsesPairMux())
	}
	if rc.PlannerAlias() != "planner" || rc.CompanionAlias() != "subagent" {
		t.Fatalf("unexpected aliases: planner=%q companion=%q", rc.PlannerAlias(), rc.CompanionAlias())
	}

	prev := BuildCommand(DefaultAppConfig(), rc)
	if !prev.IsPair || !prev.SharedWeights || prev.Companion != nil {
		t.Fatalf("expected SharedWeights preview with nil Companion, got %+v", prev)
	}
	if len(prev.LaunchErrors) != 0 {
		t.Fatalf("unexpected launch errors: %v", prev.LaunchErrors)
	}
	if prev.EndpointURL != "http://127.0.0.1:8082" || prev.HealthURL != "http://127.0.0.1:8082/health" {
		t.Fatalf("unexpected shared pair URLs: endpoint=%q health=%q", prev.EndpointURL, prev.HealthURL)
	}
}
