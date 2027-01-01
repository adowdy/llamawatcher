//go:build !windows

package updater

// CanonicalExePath returns empty on non-Windows platforms (updates swap in place).
func CanonicalExePath() string { return "" }

// ShouldRelocate always returns false on non-Windows platforms.
func ShouldRelocate(_, _ string) bool { return false }

// StartMenuShortcutPath returns empty on non-Windows platforms.
func StartMenuShortcutPath() string { return "" }

// EnsureStartMenuShortcut is a no-op on non-Windows platforms.
func EnsureStartMenuShortcut(_ string) error { return nil }
