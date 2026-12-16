//go:build linux

package forensics

import "os/exec"

// NotifyDesktop sends a non-blocking Linux desktop notification via notify-send when available.
func NotifyDesktop(title, body string) {
	if _, err := exec.LookPath("notify-send"); err != nil {
		return
	}
	_ = exec.Command("notify-send", title, body).Start()
}
