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
	if def.RuntimesDir != filepath.Join(LocalDataDir(base), "engines") {
		t.Fatalf("unexpected default engines dir: %s", def.RuntimesDir)
	}
	if len(def.EngineRuntimeDirs) != 0 {
		t.Fatalf("expected empty default EngineRuntimeDirs, got %+v", def.EngineRuntimeDirs)
	}

	customConfigs := filepath.Join(base, "custom-configs")
	customBasalt := filepath.Join(base, "custom-basalt")
	updated, err := store.Update(func(st *Settings) {
		st.ConfigsDir = customConfigs
		if st.EngineRuntimeDirs == nil {
			st.EngineRuntimeDirs = map[string]string{}
		}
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
	if reset.RuntimesDir != filepath.Join(LocalDataDir(base), "engines") || len(reset.EngineRuntimeDirs) != 0 {
		t.Fatalf("expected reset single parent engines dir and empty EngineRuntimeDirs, got dir=%s engineDirs=%+v", reset.RuntimesDir, reset.EngineRuntimeDirs)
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
	if def.ModelsDir != filepath.Join(flagHome, "models") || def.RuntimesDir != filepath.Join(flagHome, "engines") {
		t.Fatalf("expected self-contained dirs under custom home, got %+v", def)
	}
}

func TestExtraModelsDirsNormalizationPersistenceAndReset(t *testing.T) {
	base := t.TempDir()
	store := NewStore(base)
	primary := filepath.Join(base, "weights-c")
	extra1 := filepath.Join(base, "weights-e")
	extra2 := filepath.Join(base, "weights-d")

	updated, err := store.Update(func(st *Settings) {
		st.ModelsDir = primary
		st.ExtraModelsDirs = []string{
			" ",
			primary, // duplicate of primary -> excluded
			extra1,
			extra1 + string(filepath.Separator), // duplicate -> excluded
			extra2,
		}
	})
	if err != nil {
		t.Fatalf("Update: %v", err)
	}
	if len(updated.ExtraModelsDirs) != 2 || updated.ExtraModelsDirs[0] != extra1 || updated.ExtraModelsDirs[1] != extra2 {
		t.Fatalf("unexpected ExtraModelsDirs: %+v", updated.ExtraModelsDirs)
	}
	all := updated.AllModelsDirs()
	if len(all) != 3 || all[0] != primary || all[1] != extra1 || all[2] != extra2 {
		t.Fatalf("unexpected AllModelsDirs: %+v", all)
	}

	reloaded := NewStore(base).Load()
	if len(reloaded.ExtraModelsDirs) != 2 || reloaded.ExtraModelsDirs[0] != extra1 {
		t.Fatalf("expected persisted ExtraModelsDirs on reload, got %+v", reloaded.ExtraModelsDirs)
	}

	reset, err := store.ResetDefaults()
	if err != nil {
		t.Fatalf("ResetDefaults: %v", err)
	}
	if len(reset.ExtraModelsDirs) != 0 {
		t.Fatalf("expected ExtraModelsDirs cleared on ResetDefaults, got %+v", reset.ExtraModelsDirs)
	}
}
