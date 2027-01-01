//go:build windows

package updater

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
)

// CanonicalExePath returns the standard per-user Windows install location (no Admin/UAC needed).
func CanonicalExePath() string {
	localAppData := strings.TrimSpace(os.Getenv("LOCALAPPDATA"))
	if localAppData == "" {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			localAppData = filepath.Join(home, "AppData", "Local")
		}
	}
	if localAppData == "" {
		return ""
	}
	return filepath.Join(localAppData, "Programs", "LlamaWatcher", "llamawatcher.exe")
}

// ShouldRelocate reports whether exePath should migrate to CanonicalExePath on update.
func ShouldRelocate(exePath, homeFlag string) bool {
	canon := CanonicalExePath()
	if canon != "" && SamePath(exePath, canon) {
		return false
	}
	var dirs []string
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		dirs = append(dirs, filepath.Join(home, "Downloads"))
	}
	for _, d := range []string{os.TempDir(), os.Getenv("TEMP"), os.Getenv("TMP")} {
		if strings.TrimSpace(d) != "" {
			dirs = append(dirs, d)
		}
	}
	return shouldRelocateWithDirs(exePath, homeFlag, dirs)
}

// StartMenuShortcutPath returns the current user's Start Menu shortcut path for LlamaWatcher.
func StartMenuShortcutPath() string {
	appData := strings.TrimSpace(os.Getenv("APPDATA"))
	if appData == "" {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			appData = filepath.Join(home, "AppData", "Roaming")
		}
	}
	if appData == "" {
		return ""
	}
	return filepath.Join(appData, "Microsoft", "Windows", "Start Menu", "Programs", "LlamaWatcher.lnk")
}

// EnsureStartMenuShortcut creates or updates the Start Menu shortcut to targetExe.
func EnsureStartMenuShortcut(targetExe string) error {
	shortcutPath := StartMenuShortcutPath()
	if shortcutPath == "" {
		return fmt.Errorf("cannot resolve Start Menu Programs directory")
	}
	absTarget, err := filepath.Abs(strings.TrimSpace(targetExe))
	if err != nil {
		return fmt.Errorf("resolve target exe: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(shortcutPath), 0o755); err != nil {
		return fmt.Errorf("create Start Menu folder: %w", err)
	}

	psScript := "$ws = New-Object -ComObject WScript.Shell; " +
		"$lnk = $ws.CreateShortcut($env:LW_SHORTCUT_PATH); " +
		"$lnk.TargetPath = $env:LW_TARGET_PATH; " +
		"$lnk.WorkingDirectory = $env:LW_WORKDIR; " +
		"$lnk.Description = 'LlamaWatcher'; " +
		"$lnk.Save()"

	cmd := exec.Command("powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", psScript)
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	cmd.Env = append(os.Environ(),
		"LW_SHORTCUT_PATH="+shortcutPath,
		"LW_TARGET_PATH="+absTarget,
		"LW_WORKDIR="+filepath.Dir(absTarget),
	)
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("create Start Menu shortcut: %w (%s)", err, strings.TrimSpace(string(out)))
	}
	return nil
}
