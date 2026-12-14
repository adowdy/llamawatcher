//go:build !windows

package runner

import (
	"os/exec"
	"syscall"
)

type osProcessHandle struct {
	pgid int
}

func configureCmd(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{
		Setpgid: true,
	}
}

func attachStartedProcess(cmd *exec.Cmd, _ string) (*osProcessHandle, error) {
	return &osProcessHandle{pgid: cmd.Process.Pid}, nil
}

func (h *osProcessHandle) terminateGracefully() {
	if h == nil || h.pgid <= 0 {
		return
	}
	_ = syscall.Kill(-h.pgid, syscall.SIGTERM)
}

func (h *osProcessHandle) forceKill() {
	if h == nil || h.pgid <= 0 {
		return
	}
	_ = syscall.Kill(-h.pgid, syscall.SIGKILL)
}

func (h *osProcessHandle) close() {}
