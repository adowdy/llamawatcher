//go:build !windows

package updater

import (
	"os"
	"os/exec"
	"syscall"
	"time"
)

// Relaunch starts exe in its own session so it survives our exit.
func Relaunch(exe string, args []string) error {
	cmd := exec.Command(exe, args...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := cmd.Start(); err != nil {
		return err
	}
	return cmd.Process.Release()
}

// WaitForExit blocks until pid has exited or timeout elapses.
func WaitForExit(pid int, timeout time.Duration) {
	if pid <= 0 || pid == os.Getpid() {
		return
	}
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		p, err := os.FindProcess(pid)
		if err != nil || p.Signal(syscall.Signal(0)) != nil {
			return
		}
		time.Sleep(250 * time.Millisecond)
	}
}
