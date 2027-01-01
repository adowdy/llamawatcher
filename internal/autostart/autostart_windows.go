//go:build windows

package autostart

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"golang.org/x/sys/windows/registry"
)

const (
	runKeyPath = `Software\Microsoft\Windows\CurrentVersion\Run`
	valueName  = "LlamaWatcher"
)

// Supported reports whether OS login autostart is supported on this platform.
func Supported() bool { return true }

// IsEnabled checks whether LlamaWatcher is registered under HKCU Run.
func IsEnabled() bool {
	k, err := registry.OpenKey(registry.CURRENT_USER, runKeyPath, registry.QUERY_VALUE)
	if err != nil {
		return false
	}
	defer k.Close()
	val, _, err := k.GetStringValue(valueName)
	return err == nil && val != ""
}

// SetEnabled adds or removes the HKCU Run startup entry for the current executable and configs dir.
func SetEnabled(enabled bool, configsDir string) error {
	return SetEnabledWithHome(enabled, configsDir, "")
}

// SetEnabledWithHome adds or removes the HKCU Run startup entry preserving optional --home and --configs overrides.
func SetEnabledWithHome(enabled bool, configsDir, homeDir string) error {
	if !enabled {
		return SetEnabledForExe(false, "", configsDir, homeDir)
	}
	exePath, err := os.Executable()
	if err != nil {
		return fmt.Errorf("resolve executable path: %w", err)
	}
	return SetEnabledForExe(true, exePath, configsDir, homeDir)
}

// SetEnabledForExe adds or removes the HKCU Run startup entry pointing explicitly at exePath.
// Used by the self-updater so Windows login autostart always tracks the newly installed binary.
func SetEnabledForExe(enabled bool, exePath, configsDir, homeDir string) error {
	k, _, err := registry.CreateKey(registry.CURRENT_USER, runKeyPath, registry.SET_VALUE)
	if err != nil {
		return fmt.Errorf("open Windows Run key: %w", err)
	}
	defer k.Close()

	if !enabled {
		err := k.DeleteValue(valueName)
		if err == registry.ErrNotExist {
			return nil
		}
		return err
	}

	exePath = strings.TrimSpace(exePath)
	if exePath == "" {
		return fmt.Errorf("executable path is empty")
	}
	exePath, err = filepath.Abs(exePath)
	if err != nil {
		return err
	}
	var resolvedConfigs string
	if trimmed := strings.TrimSpace(configsDir); trimmed != "" {
		absConfigs, err := filepath.Abs(trimmed)
		if err != nil {
			absConfigs = trimmed
		}
		resolvedConfigs = absConfigs
	}
	var resolvedHome string
	if trimmed := strings.TrimSpace(homeDir); trimmed != "" {
		absHome, err := filepath.Abs(trimmed)
		if err != nil {
			absHome = trimmed
		}
		resolvedHome = absHome
	}

	cmdLine := BuildStartupCommandWithHome(exePath, resolvedConfigs, resolvedHome)
	return k.SetStringValue(valueName, cmdLine)
}
