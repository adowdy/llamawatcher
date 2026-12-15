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

	customConfigs := filepath.Join(base, "custom-configs")
	updated, err := store.Update(func(st *Settings) {
		st.ConfigsDir = customConfigs
		st.DefaultConfigID = "gemma-4-e2b"
		st.AutoStartDefault = true
	})
	if err != nil {
		t.Fatalf("Update: %v", err)
	}
	if updated.ConfigsDir != customConfigs || updated.DefaultConfigID != "gemma-4-e2b" || !updated.AutoStartDefault {
		t.Fatalf("unexpected updated settings: %+v", updated)
	}

	reloaded := NewStore(base).Load()
	if reloaded.ConfigsDir != customConfigs || reloaded.DefaultConfigID != "gemma-4-e2b" || !reloaded.AutoStartDefault {
		t.Fatalf("expected persisted settings on reload, got %+v", reloaded)
	}

	reset, err := store.ResetDefaults()
	if err != nil {
		t.Fatalf("ResetDefaults: %v", err)
	}
	if reset.ConfigsDir != filepath.Join(base, "configs") {
		t.Fatalf("expected reset ConfigsDir, got %s", reset.ConfigsDir)
	}
	if reset.DefaultConfigID != "gemma-4-e2b" {
		t.Fatalf("expected DefaultConfigID preserved across path reset, got %s", reset.DefaultConfigID)
	}
}
