package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/adowdy/llamawatcher/internal/autostart"
	"github.com/adowdy/llamawatcher/internal/runner"
	"github.com/adowdy/llamawatcher/internal/secrets"
	"github.com/adowdy/llamawatcher/internal/settings"
	"github.com/adowdy/llamawatcher/internal/updater"
	"github.com/adowdy/llamawatcher/internal/version"
)

// startSelfUpdater runs the release-channel update check loop for stamped (CI-built) binaries.
// It checks every 30 seconds in notify-only mode so the dashboard shows an Update button; when
// triggered, it downloads & verifies the binary, installs it (relocating Downloads/Temp copies
// to %LOCALAPPDATA%\Programs\LlamaWatcher with a Start Menu shortcut, or swapping in place for
// canonical/portable installs), refreshes Windows autostart to point at the new executable,
// relaunches itself (same flags, same active model), and shuts down.
func startSelfUpdater(ctx context.Context, store *settings.Store, mgr *runner.Manager, sec *secrets.Store, configsDirFlag, homeFlag, updatedFrom string, shutdown func()) *updater.Service {
	exe, err := os.Executable()
	if err != nil {
		log.Printf("updater disabled: resolve executable: %v", err)
		return nil
	}
	if resolved, rerr := filepath.EvalSymlinks(exe); rerr == nil {
		exe = resolved
	}
	updater.CleanupOld(exe)

	relocating := updater.ShouldRelocate(exe, homeFlag)
	targetExe := exe
	if relocating {
		if canon := updater.CanonicalExePath(); canon != "" {
			targetExe = canon
			updater.CleanupOld(targetExe)
		} else {
			relocating = false
		}
	}

	svc := updater.NewService(updater.NewClient(version.Repo), updater.Config{
		ExePath:        exe,
		TargetExePath:  targetExe,
		Relocating:     relocating,
		RelocatedFrom:  strings.TrimSpace(updatedFrom),
		CurrentVersion: version.Display(),
		CurrentCommit:  version.Commit,
		CurrentBuilt:   version.BuiltTime(),
		Repo:           version.Repo,
		InitialDelay:   5 * time.Second,
		CheckEvery:     30 * time.Second,
		NotifyOnly:     true,
	}, updater.Hooks{
		Enabled: func() bool { return store.Load().AutoUpdateEnabled() },
		Endpoint: func() string {
			st := mgr.GetStatus()
			if st.State == runner.StateHealthy || st.State == runner.StateStarting {
				return st.EndpointURL
			}
			return ""
		},
		APIKey: func() string {
			if sec == nil {
				return ""
			}
			v, _ := sec.Get(secrets.EngineAPIKeyName)
			return v
		},
		Apply: func(installedExe string) error {
			if canon := updater.CanonicalExePath(); canon != "" && updater.SamePath(installedExe, canon) {
				if err := updater.EnsureStartMenuShortcut(installedExe); err != nil {
					log.Printf("updater: ensure Start Menu shortcut failed: %v", err)
				}
			}
			if autostart.Supported() && autostart.IsEnabled() {
				if err := autostart.SetEnabledForExe(true, installedExe, configsDirFlag, homeFlag); err != nil {
					log.Printf("updater: refresh Windows autostart failed: %v", err)
				}
			}
			relocateSource := ""
			if !updater.SamePath(installedExe, exe) {
				relocateSource = exe
			}
			args := relaunchArgs(strings.TrimSpace(mgr.GetStatus().ActiveConfigID), relocateSource)
			if err := updater.Relaunch(installedExe, args); err != nil {
				return err
			}
			log.Printf("updater: relaunched %s; shutting down old instance", installedExe)
			shutdown()
			os.Exit(0)
			return nil
		},
	})
	go svc.Run(ctx)
	return svc
}

// relaunchArgs rebuilds the current invocation's flags for the new process: every flag that
// was explicitly set is preserved, except per-launch ones, plus --no-browser (no tab storm on
// update), --start <active model> (the model that was serving comes straight back), optional
// --updated-from <old exe> after relocation, and --wait-pid (so the new process waits for this
// one to release its ports).
func relaunchArgs(activeConfigID, relocatedFrom string) []string {
	var args []string
	hadStart := ""
	flag.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "wait-pid", "no-browser", "autostart", "updated-from":
			return
		case "start":
			hadStart = f.Value.String()
			return
		}
		args = append(args, fmt.Sprintf("--%s=%s", f.Name, f.Value.String()))
	})
	start := activeConfigID
	if start == "" {
		start = hadStart
	}
	if start != "" {
		args = append(args, "--start="+start)
	}
	if strings.TrimSpace(relocatedFrom) != "" {
		args = append(args, "--updated-from="+strings.TrimSpace(relocatedFrom))
	}
	args = append(args, "--no-browser", fmt.Sprintf("--wait-pid=%d", os.Getpid()))
	return args
}
