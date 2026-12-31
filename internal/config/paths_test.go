package config

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestResolveModelPathFullAndShorthand(t *testing.T) {
	tmp := t.TempDir()
	modelsDir := filepath.Join(tmp, "models")
	nestedDir := filepath.Join(modelsDir, "unsloth__Qwen4")
	if err := os.MkdirAll(nestedDir, 0o755); err != nil {
		t.Fatal(err)
	}

	topBasalt := filepath.Join(modelsDir, "Qwen4-35B-A3B-NVFP4.basalt")
	nestedGGUF := filepath.Join(nestedDir, "demo-q4.gguf")
	nestedMMProj := filepath.Join(nestedDir, "mmproj-BF16.gguf")
	externalGGUF := filepath.Join(tmp, "external-model.gguf")
	for _, p := range []string{topBasalt, nestedGGUF, nestedMMProj, externalGGUF} {
		if err := os.WriteFile(p, []byte("stub"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	app := MergeWorkspaceDirs(DefaultAppConfig(), filepath.Join(tmp, "runtimes"), modelsDir, nil)

	// 1. Absolute path preserved verbatim.
	if got := ResolveModelPath(app, externalGGUF); got != externalGGUF {
		t.Fatalf("expected absolute path %q unchanged, got %q", externalGGUF, got)
	}

	// 2. Top-level shorthand inside ModelsDir resolves to full path.
	if got := ResolveModelPath(app, "Qwen4-35B-A3B-NVFP4.basalt"); got != topBasalt {
		t.Fatalf("expected top-level shorthand -> %q, got %q", topBasalt, got)
	}

	// 3. Nested Hugging Face folder shorthand resolves recursively (exact and case-insensitive).
	if got := ResolveModelPath(app, "demo-q4.gguf"); got != nestedGGUF {
		t.Fatalf("expected nested shorthand -> %q, got %q", nestedGGUF, got)
	}
	if got := ResolveModelPath(app, "unsloth__Qwen4/mmproj-bf16.gguf"); !strings.EqualFold(got, nestedMMProj) {
		t.Fatalf("expected nested relative shorthand -> %q, got %q", nestedMMProj, got)
	}

	// 4. BuildCommand for Basalt & llama.cpp uses resolved model/mmproj paths with zero missing-file warnings.
	basaltDir := filepath.Join(tmp, "runtimes", "basalt", "basalt-v0.8.0-windows-x64")
	if err := os.MkdirAll(filepath.Join(basaltDir, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	binName := "basalt"
	if runtime.GOOS == "windows" {
		binName = "basalt.exe"
	}
	if err := os.WriteFile(filepath.Join(basaltDir, "bin", binName), []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}

	bPrev := BuildCommand(app, RunConfig{
		Engine:     EngineBasalt,
		RuntimeDir: "basalt-v0.8.0-windows-x64",
		Host:       "127.0.0.1",
		Port:       8082,
		Model:      "Qwen4-35B-A3B-NVFP4.basalt",
	})
	if len(bPrev.LaunchErrors) != 0 || len(bPrev.Warnings) != 0 {
		t.Fatalf("expected zero errors/warnings for Basalt shorthand, errors=%v warnings=%v", bPrev.LaunchErrors, bPrev.Warnings)
	}
	if bPrev.WorkingDir != basaltDir {
		t.Fatalf("expected Basalt WorkingDir=%q, got %q", basaltDir, bPrev.WorkingDir)
	}
	if !strings.Contains(strings.Join(bPrev.Args, " "), topBasalt) {
		t.Fatalf("expected Basalt args to contain %q, got %v", topBasalt, bPrev.Args)
	}

	llamaDir := filepath.Join(tmp, "runtimes", "llama-b13355")
	if err := os.MkdirAll(llamaDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(llamaDir, DefaultBinaryName()), []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}

	lPrev := BuildCommand(app, RunConfig{
		Engine:     EngineLlamaCpp,
		RuntimeDir: "llama-b13355",
		Host:       "127.0.0.1",
		Port:       8084,
		Model:      "demo-q4.gguf",
		MMProj:     "mmproj-BF16.gguf",
	})
	if len(lPrev.LaunchErrors) != 0 || len(lPrev.Warnings) != 0 {
		t.Fatalf("expected zero errors/warnings for llama.cpp shorthand, errors=%v warnings=%v", lPrev.LaunchErrors, lPrev.Warnings)
	}
	if lPrev.WorkingDir != llamaDir {
		t.Fatalf("expected llama.cpp WorkingDir=%q, got %q", llamaDir, lPrev.WorkingDir)
	}
	joinedLArgs := strings.Join(lPrev.Args, " ")
	if !strings.Contains(joinedLArgs, nestedGGUF) || !strings.Contains(joinedLArgs, nestedMMProj) {
		t.Fatalf("expected llama.cpp args to contain %q and %q, got %v", nestedGGUF, nestedMMProj, lPrev.Args)
	}

	// 5. Missing shorthand points to ModelsDir in warning so user sees searched directory.
	missPrev := BuildCommand(app, RunConfig{
		Engine:     EngineBasalt,
		RuntimeDir: "basalt-v0.8.0-windows-x64",
		Host:       "127.0.0.1",
		Port:       8082,
		Model:      "missing-pack.basalt",
	})
	wantMissing := filepath.Join(modelsDir, "missing-pack.basalt")
	if len(missPrev.Warnings) == 0 || !strings.Contains(strings.Join(missPrev.Warnings, "\n"), wantMissing) {
		t.Fatalf("expected warning mentioning searched path %q, got %v", wantMissing, missPrev.Warnings)
	}
}

func TestResolveRuntimeDirShorthandWithEngineRuntimeDirs(t *testing.T) {
	tmp := t.TempDir()
	runtimesDir := filepath.Join(tmp, "runtimes")
	basaltContainer := filepath.Join(runtimesDir, "basalt")
	basaltVer := filepath.Join(basaltContainer, "basalt-v0.8.0-windows-x64")
	if err := os.MkdirAll(basaltVer, 0o755); err != nil {
		t.Fatal(err)
	}

	app := MergeWorkspaceDirs(DefaultAppConfig(), runtimesDir, "", map[string]string{
		EngineBasalt: basaltContainer,
	})

	if got := ResolveRuntimeDirShorthand(app, EngineBasalt, "basalt-v0.8.0-windows-x64"); got != basaltVer {
		t.Fatalf("expected %q, got %q", basaltVer, got)
	}
	// Case-insensitive match
	if got := ResolveRuntimeDirShorthand(app, EngineBasalt, "BASALT-V0.8.0-WINDOWS-X64"); !strings.EqualFold(got, basaltVer) {
		t.Fatalf("expected case-insensitive %q, got %q", basaltVer, got)
	}
	// Full path preserved
	if got := ResolveRuntimeDirShorthand(app, EngineBasalt, basaltVer); got != basaltVer {
		t.Fatalf("expected full path %q preserved, got %q", basaltVer, got)
	}
}

func TestResolveModelPathAcrossExtraModelsDirs(t *testing.T) {
	tmp := t.TempDir()
	primaryDir := filepath.Join(tmp, "weights-c")
	extraDir := filepath.Join(tmp, "weights-e")
	extraNested := filepath.Join(extraDir, "org__glimmer")
	if err := os.MkdirAll(primaryDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(extraNested, 0o755); err != nil {
		t.Fatal(err)
	}

	inPrimary := filepath.Join(primaryDir, "shared.gguf")
	inExtraDirect := filepath.Join(extraDir, "Muse-Glimmer-1.5-30B-NVFP4.basalt")
	inExtraNested := filepath.Join(extraNested, "gemma-4-E4B-it-UD-Q4_K_XL.gguf")
	inExtraShadow := filepath.Join(extraDir, "shared.gguf")
	for _, p := range []string{inPrimary, inExtraDirect, inExtraNested, inExtraShadow} {
		if err := os.WriteFile(p, []byte("stub"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	app := MergeWorkspaceDirs(DefaultAppConfig(), "", primaryDir, nil, []string{extraDir})

	// Primary folder wins when both primary and extra hold the same filename.
	if got := ResolveModelPath(app, "shared.gguf"); got != inPrimary {
		t.Fatalf("expected primary model %q, got %q", inPrimary, got)
	}
	// Extra folder direct and nested models resolve cleanly.
	if got := ResolveModelPath(app, "Muse-Glimmer-1.5-30B-NVFP4.basalt"); got != inExtraDirect {
		t.Fatalf("expected extra direct %q, got %q", inExtraDirect, got)
	}
	if got := ResolveModelPath(app, "gemma-4-E4B-it-UD-Q4_K_XL.gguf"); got != inExtraNested {
		t.Fatalf("expected extra nested %q, got %q", inExtraNested, got)
	}
}

func TestResolveRuntimeDirAcrossExtraRuntimesDirs(t *testing.T) {
	tmp := t.TempDir()
	primaryRt := filepath.Join(tmp, "rt-primary")
	extraRt := filepath.Join(tmp, "rt-extra")
	extraLlama := filepath.Join(extraRt, "llama-b14000-cuda")
	extraBasalt := filepath.Join(extraRt, "basalt", "basalt-v0.10.2-windows-x64")
	for _, d := range []string{primaryRt, extraLlama, filepath.Join(extraBasalt, "bin")} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(extraLlama, DefaultBinaryName()), []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}
	basaltBin := "basalt"
	if runtime.GOOS == "windows" {
		basaltBin = "basalt.exe"
	}
	if err := os.WriteFile(filepath.Join(extraBasalt, "bin", basaltBin), []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}

	app := MergeWorkspaceDirs(DefaultAppConfig(), primaryRt, "", nil)
	app = MergeExtraRuntimesDirs(app, []string{extraRt})

	// Shorthand resolution finds runtimes inside extra runtime folders (direct and engine-nested).
	if got := ResolveRuntimeDirShorthand(app, EngineLlamaCpp, "llama-b14000-cuda"); got != extraLlama {
		t.Fatalf("expected extra llama runtime %q, got %q", extraLlama, got)
	}
	if got := ResolveRuntimeDirShorthand(app, EngineBasalt, "basalt-v0.10.2-windows-x64"); got != extraBasalt {
		t.Fatalf("expected extra basalt runtime %q, got %q", extraBasalt, got)
	}

	// Empty runtime_dir auto-discovers installed runtimes across extra runtime folders.
	if got := ResolveDefaultRuntimeDir(app, EngineLlamaCpp, DefaultBinaryName(), primaryRt); got != extraLlama {
		t.Fatalf("expected default runtime auto-discovery %q, got %q", extraLlama, got)
	}
	if got := ResolveDefaultRuntimeDir(app, EngineBasalt, basaltBin, primaryRt); got != extraBasalt {
		t.Fatalf("expected default basalt runtime auto-discovery %q, got %q", extraBasalt, got)
	}
}
