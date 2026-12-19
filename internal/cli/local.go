package cli

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/adowdy/llamawatcher/internal/autostart"
	"github.com/adowdy/llamawatcher/internal/instance"
	"github.com/adowdy/llamawatcher/internal/settings"
	"github.com/adowdy/llamawatcher/internal/updater"
	"github.com/adowdy/llamawatcher/internal/version"
)

// runVersion prints the stamped build identity.
func runVersion(_ []string, stdout io.Writer) error {
	fmt.Fprintf(stdout, "llamawatcher %s\n", version.String())
	return nil
}

// runAutostart manages OS login autostart for *this* executable:
//
//	llamawatcher autostart enable|disable|status [--home DIR] [--configs DIR]
func runAutostart(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("autostart", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	home := fs.String("home", "", "LlamaWatcher home directory override")
	configs := fs.String("configs", "", "Configs directory override")
	if err := fs.Parse(reorderFlags(args, map[string]bool{"home": true, "configs": true})); err != nil {
		return err
	}
	if !autostart.Supported() {
		return fmt.Errorf("login autostart is not supported on this platform")
	}
	action := "status"
	if fs.NArg() > 0 {
		action = strings.ToLower(fs.Arg(0))
	}
	switch action {
	case "enable":
		if err := autostart.SetEnabledWithHome(true, *configs, *home); err != nil {
			return err
		}
		fmt.Fprintln(stdout, "autostart enabled")
	case "disable":
		if err := autostart.SetEnabledWithHome(false, *configs, *home); err != nil {
			return err
		}
		fmt.Fprintln(stdout, "autostart disabled")
	case "status":
		fmt.Fprintf(stdout, "autostart enabled: %v\n", autostart.IsEnabled())
	default:
		return fmt.Errorf("usage: llamawatcher autostart enable|disable|status")
	}
	return nil
}

// runUpdate checks the release channel; with --apply it installs the update when no
// LlamaWatcher instance is running (a running instance updates itself).
func runUpdate(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("update", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	apply := fs.Bool("apply", false, "Download and install the update if no instance is running")
	home := fs.String("home", "", "LlamaWatcher home directory override")
	if err := fs.Parse(reorderFlags(args, map[string]bool{"home": true})); err != nil {
		return err
	}

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
	defer cancel()
	c := updater.NewClient(version.Repo)
	m, err := c.FetchManifest(ctx)
	if err != nil {
		return fmt.Errorf("check for updates: %w", err)
	}
	fmt.Fprintf(stdout, "current: %s\nlatest:  %s (built %s)\n", version.Short(), m.Commit[:min(7, len(m.Commit))], m.BuiltAt)

	if !version.IsRelease() {
		fmt.Fprintln(stdout, "this is an unstamped dev build; it does not self-update")
		return nil
	}
	if !updater.IsNewer(m, version.Commit, version.BuiltTime()) {
		fmt.Fprintln(stdout, "up to date")
		return nil
	}
	fmt.Fprintln(stdout, "update available")
	if !*apply {
		fmt.Fprintln(stdout, "run `llamawatcher update --apply` (with LlamaWatcher stopped), or leave the app running and it will update itself")
		return nil
	}

	dataDir := filepath.Join(settings.ResolveBaseDir(*home), "data")
	if info, live := instance.CheckExisting(ctx, dataDir); live {
		return fmt.Errorf("LlamaWatcher is running (pid %d); it will update itself when idle, or stop it first", info.PID)
	}
	asset, ok := m.Assets[updater.PlatformKey()]
	if !ok {
		return fmt.Errorf("release has no asset for %s", updater.PlatformKey())
	}
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	newPath := exe + ".new"
	fmt.Fprintf(stdout, "downloading %s ...\n", asset.Name)
	if err := c.Download(ctx, asset, newPath); err != nil {
		return err
	}
	if err := updater.Swap(exe, newPath); err != nil {
		_ = os.Remove(newPath)
		return err
	}
	fmt.Fprintln(stdout, "updated; start LlamaWatcher to use the new version")
	return nil
}
