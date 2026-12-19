package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"

	"github.com/adowdy/llamawatcher/internal/runner"
	"github.com/adowdy/llamawatcher/internal/secrets"
	"github.com/adowdy/llamawatcher/internal/settings"
	"github.com/adowdy/llamawatcher/internal/updater"
	"github.com/adowdy/llamawatcher/internal/version"
)

// startSelfUpdater runs the release-channel update loop for stamped (CI-built) binaries.
// On an update it swaps the exe, relaunches itself (same flags, same active model),
// then shuts down; the new process waits for this PID to exit before starting.
func startSelfUpdater(ctx context.Context, store *settings.Store, mgr *runner.Manager, sec *secrets.Store, shutdown func()) {
	exe, err := os.Executable()
	if err != nil {
		log.Printf("updater disabled: resolve executable: %v", err)
		return
	}
	if resolved, rerr := filepath.EvalSymlinks(exe); rerr == nil {
		exe = resolved
	}

	svc := updater.NewService(updater.NewClient(version.Repo), updater.Config{
		ExePath:       exe,
		CurrentCommit: version.Commit,
		CurrentBuilt:  version.BuiltTime(),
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
		Apply: func() error {
			args := relaunchArgs(strings.TrimSpace(mgr.GetStatus().ActiveConfigID))
			if err := updater.Relaunch(exe, args); err != nil {
				return err
			}
			log.Printf("updater: relaunched %s; shutting down old instance", filepath.Base(exe))
			shutdown()
			os.Exit(0)
			return nil
		},
	})
	go svc.Run(ctx)
}

// relaunchArgs rebuilds the current invocation's flags for the new process: every flag that
// was explicitly set is preserved, except per-launch ones, plus --no-browser (no tab storm on
// update), --start <active model> (the model that was serving comes straight back) and
// --wait-pid (so the new process waits for this one to release its ports).
func relaunchArgs(activeConfigID string) []string {
	var args []string
	hadStart := ""
	flag.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "wait-pid", "no-browser", "autostart":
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
	args = append(args, "--no-browser", fmt.Sprintf("--wait-pid=%d", os.Getpid()))
	return args
}
