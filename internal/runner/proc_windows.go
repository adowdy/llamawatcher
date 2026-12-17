//go:build windows

package runner

import (
	"os/exec"
	"strings"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

type osProcessHandle struct {
	job windows.Handle
	pid uint32
}

func configureCmd(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{
		HideWindow:    true,
		CreationFlags: windows.CREATE_NEW_PROCESS_GROUP | windows.CREATE_NO_WINDOW,
	}
}

func attachStartedProcess(cmd *exec.Cmd, priority string) (*osProcessHandle, error) {
	pid := uint32(cmd.Process.Pid)

	// Open process handle to apply priority and assign to a Job Object.
	procHandle, err := windows.OpenProcess(windows.PROCESS_ALL_ACCESS, false, pid)
	if err != nil {
		return &osProcessHandle{pid: pid}, nil
	}
	defer windows.CloseHandle(procHandle)

	if cls := mapPriorityClass(priority); cls != 0 {
		_ = windows.SetPriorityClass(procHandle, cls)
	}

	job, err := windows.CreateJobObject(nil, nil)
	if err != nil {
		return &osProcessHandle{pid: pid}, nil
	}

	// Ensure child processes die automatically if llamawatcher exits or crashes.
	var info windows.JOBOBJECT_EXTENDED_LIMIT_INFORMATION
	info.BasicLimitInformation.LimitFlags = windows.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
	_, _ = windows.SetInformationJobObject(
		job,
		windows.JobObjectExtendedLimitInformation,
		uintptr(unsafe.Pointer(&info)),
		uint32(unsafe.Sizeof(info)),
	)
	_ = windows.AssignProcessToJobObject(job, procHandle)

	return &osProcessHandle{job: job, pid: pid}, nil
}

func mapPriorityClass(priority string) uint32 {
	switch strings.ToLower(strings.TrimSpace(priority)) {
	case "below_normal", "belownormal":
		return windows.BELOW_NORMAL_PRIORITY_CLASS
	case "high":
		return windows.HIGH_PRIORITY_CLASS
	case "normal", "":
		return windows.NORMAL_PRIORITY_CLASS
	default:
		return windows.NORMAL_PRIORITY_CLASS
	}
}

func (h *osProcessHandle) terminateGracefully() {
	if h == nil {
		return
	}
	if h.pid > 0 {
		// Try sending CTRL_BREAK_EVENT to the child process group first.
		_ = windows.GenerateConsoleCtrlEvent(windows.CTRL_BREAK_EVENT, h.pid)
	}
}

func (h *osProcessHandle) forceKill() {
	if h == nil {
		return
	}
	if h.job != 0 {
		_ = windows.TerminateJobObject(h.job, 1)
		return
	}
	if h.pid > 0 {
		if p, err := windows.OpenProcess(windows.PROCESS_TERMINATE, false, h.pid); err == nil {
			_ = windows.TerminateProcess(p, 1)
			_ = windows.CloseHandle(p)
		}
	}
}

func (h *osProcessHandle) close() {
	if h != nil && h.job != 0 {
		_ = windows.CloseHandle(h.job)
		h.job = 0
	}
}
