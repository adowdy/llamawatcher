//go:build headless

package tray

import "github.com/adowdy/llamawatcher/internal/runner"

// Run in headless-only cross-compiled binaries signals readiness immediately without GUI tray initialization.
func Run(_ Callbacks, readyCh chan<- struct{}) {
	if readyCh != nil {
		close(readyCh)
	}
	select {}
}

// NotifyStatus is a no-op in headless builds.
func NotifyStatus(_ runner.Status) {}

// NotifyRefresh is a no-op in headless builds.
func NotifyRefresh() {}

// OpenBrowser is a no-op in headless builds.
func OpenBrowser(_ string) {}
