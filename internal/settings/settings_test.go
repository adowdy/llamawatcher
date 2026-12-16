package settings

import (
	"path/filepath"
	"testing"
)

func TestSettingsStorePersistenceAndDefaults(t *testing.T) {
	base := t.TempDir()
	store := NewStore(base)

	def := store.Load()
	if def.ConfigsDir != filepath.Join(base, "configs") {
		t.Fatalf("unexpected default ConfigsDir: %s", def.ConfigsDir)
	}
	if def.SuitesDir != filepath.Join(base, "suites") {
		t.Fatalf("unexpected default SuitesDir: %s", def.SuitesDir)
	}
	if def.EngineRuntimeDirs["basalt"] != filepath.Join(LocalDataDir(base), "runtimes", "basalt") {
		t.Fatalf("unexpected default basalt runtime dir: %+v", def.EngineRuntimeDirs)
	}

	customConfigs := filepath.Join(base, "custom-configs")
	customBasalt := filepath.Join(base, "custom-basalt")
	updated, err := store.Update(func(st *Settings) {
		st.ConfigsDir = customConfigs
		st.EngineRuntimeDirs["basalt"] = customBasalt
		st.DefaultConfigID = "gemma-4-e2b"
		st.AutoStartDefault = true
	})
	if err != nil {
		t.Fatalf("Update: %v", err)
	}
	if updated.ConfigsDir != customConfigs || updated.EngineRuntimeDirs["basalt"] != customBasalt || updated.DefaultConfigID != "gemma-4-e2b" || !updated.AutoStartDefault {
		t.Fatalf("unexpected updated settings: %+v", updated)
	}

	reloaded := NewStore(base).Load()
	if reloaded.ConfigsDir != customConfigs || reloaded.EngineRuntimeDirs["basalt"] != customBasalt || reloaded.DefaultConfigID != "gemma-4-e2b" || !reloaded.AutoStartDefault {
		t.Fatalf("expected persisted settings on reload, got %+v", reloaded)
	}

	reset, err := store.ResetDefaults()
	if err != nil {
		t.Fatalf("ResetDefaults: %v", err)
	}
	if reset.ConfigsDir != filepath.Join(base, "configs") {
		t.Fatalf("expected reset ConfigsDir, got %s", reset.ConfigsDir)
	}
	if reset.EngineRuntimeDirs["basalt"] != filepath.Join(LocalDataDir(base), "runtimes", "basalt") {
		t.Fatalf("expected reset basalt runtime dir, got %+v", reset.EngineRuntimeDirs)
	}
	if reset.DefaultConfigID != "gemma-4-e2b" {
		t.Fatalf("expected DefaultConfigID preserved across path reset, got %s", reset.DefaultConfigID)
	}
}

func TestResolveBaseDirAndCustomHomeSelfContained(t *testing.T) {
	envHome := filepath.Join(t.TempDir(), "env-home")
	flagHome := filepath.Join(t.TempDir(), "flag-home")

	t.Setenv(EnvHomeDir, envHome)
	if !IsCustomHome("") {
		t.Fatal("expected IsCustomHome=true when LLAMAWATCHER_HOME is set")
	}
	if got := ResolveBaseDir(""); got != envHome {
		t.Fatalf("expected env home %q, got %q", envHome, got)
	}
	if got := ResolveBaseDir(flagHome); got != flagHome {
		t.Fatalf("expected flag home %q to override env, got %q", flagHome, got)
	}
	if got := LocalDataDir(flagHome); got != flagHome {
		t.Fatalf("expected LocalDataDir to stay inside custom home %q, got %q", flagHome, got)
	}
	def := DefaultSettings(flagHome)
	if def.ModelsDir != filepath.Join(flagHome, "models") || def.RuntimesDir != filepath.Join(flagHome, "runtimes") {
		t.Fatalf("expected self-contained dirs under custom home, got %+v", def)
	}
}
