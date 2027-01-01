package updater

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

// SamePath reports whether two filesystem paths refer to the same cleaned location.
func SamePath(a, b string) bool {
	a = strings.TrimSpace(a)
	b = strings.TrimSpace(b)
	if a == "" || b == "" {
		return false
	}
	ca := filepath.Clean(a)
	cb := filepath.Clean(b)
	if absA, err := filepath.Abs(ca); err == nil {
		ca = absA
	}
	if absB, err := filepath.Abs(cb); err == nil {
		cb = absB
	}
	if runtime.GOOS == "windows" {
		return strings.EqualFold(ca, cb)
	}
	return ca == cb
}

// isInsideDir reports whether path is equal to dir or strictly inside it using a path-separator boundary.
func isInsideDir(path, dir string) bool {
	path = strings.TrimSpace(path)
	dir = strings.TrimSpace(dir)
	if path == "" || dir == "" {
		return false
	}
	cp := filepath.Clean(path)
	cd := filepath.Clean(dir)
	if absP, err := filepath.Abs(cp); err == nil {
		cp = absP
	}
	if absD, err := filepath.Abs(cd); err == nil {
		cd = absD
	}
	if runtime.GOOS == "windows" {
		cp = strings.ToLower(cp)
		cd = strings.ToLower(cd)
	}
	if cp == cd {
		return true
	}
	sep := string(os.PathSeparator)
	if !strings.HasSuffix(cd, sep) {
		cd += sep
	}
	return strings.HasPrefix(cp, cd)
}

// shouldRelocateWithDirs implements the hybrid update rule: relocate to the canonical
// per-user install dir only when running from a transient location (e.g. Downloads/Temp)
// without an explicit --home override.
func shouldRelocateWithDirs(exePath, homeFlag string, relocateDirs []string) bool {
	if strings.TrimSpace(homeFlag) != "" || strings.TrimSpace(exePath) == "" {
		return false
	}
	for _, dir := range relocateDirs {
		if isInsideDir(exePath, dir) {
			return true
		}
	}
	return false
}

// Install places newPath at targetExe, creating parent directories as needed.
// If targetExe already exists, Swap preserves the prior copy as targetExe+".old" and hadOld is true.
func Install(targetExe, newPath string) (hadOld bool, err error) {
	if err := os.MkdirAll(filepath.Dir(targetExe), 0o755); err != nil {
		return false, fmt.Errorf("create install dir: %w", err)
	}
	if _, statErr := os.Stat(targetExe); statErr == nil {
		if err := Swap(targetExe, newPath); err != nil {
			return true, err
		}
		return true, nil
	}
	if err := os.Rename(newPath, targetExe); err != nil {
		return false, fmt.Errorf("install new binary: %w", err)
	}
	return false, nil
}

// RollbackInstall restores targetExe after a failed relaunch.
func RollbackInstall(targetExe, newPath string, hadOld bool) error {
	if hadOld {
		_ = os.Rename(targetExe, newPath)
		err := os.Rename(targetExe+".old", targetExe)
		_ = os.Remove(newPath)
		return err
	}
	_ = os.Remove(targetExe)
	_ = os.Remove(newPath)
	return nil
}
