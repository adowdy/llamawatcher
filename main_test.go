package main

import (
	"testing"

	"github.com/adowdy/llamawatcher/internal/autostart"
	"github.com/adowdy/llamawatcher/internal/settings"
)

func TestResolveStartupConfigIDPrecedence(t *testing.T) {
	st := settings.Settings{DefaultConfigID: "gemma-4-e2b", AutoStartDefault: true}
	prev := autostart.AppState{LastRunningConfigID: "qwen4-35b-a3b", WasRunning: true}

	if got := resolveStartupConfigID("cli-override", st, prev); got != "cli-override" {
		t.Fatalf("expected cli flag precedence, got %q", got)
	}
	if got := resolveStartupConfigID("", st, prev); got != "gemma-4-e2b" {
		t.Fatalf("expected AutoStartDefault precedence over last-running, got %q", got)
	}
	st.AutoStartDefault = false
	if got := resolveStartupConfigID("", st, prev); got != "qwen4-35b-a3b" {
		t.Fatalf("expected fallback to WasRunning when AutoStartDefault=false, got %q", got)
	}
	prev.WasRunning = false
	if got := resolveStartupConfigID("", st, prev); got != "" {
		t.Fatalf("expected empty when neither auto-start nor WasRunning is active, got %q", got)
	}
}

func TestShouldOpenBrowserOnLaunch(t *testing.T) {
	if !shouldOpenBrowserOnLaunch(false, false) {
		t.Fatal("expected normal launch to open browser")
	}
	if shouldOpenBrowserOnLaunch(true, false) {
		t.Fatal("expected --autostart launch to stay quiet")
	}
	if shouldOpenBrowserOnLaunch(false, true) {
		t.Fatal("expected --no-browser launch to skip opening browser")
	}
}
