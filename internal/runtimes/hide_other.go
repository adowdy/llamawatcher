//go:build !windows

package runtimes

import "os/exec"

func hideWindow(_ *exec.Cmd) {}
