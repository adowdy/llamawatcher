//go:build !windows && !darwin && !linux

package forensics

// NotifyDesktop is a no-op on unsupported platforms.
func NotifyDesktop(_, _ string) {}
