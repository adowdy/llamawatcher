//go:build !windows

package gpu

import "os/exec"

func hideWindow(_ *exec.Cmd) {}
