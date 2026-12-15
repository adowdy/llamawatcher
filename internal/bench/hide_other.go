//go:build !windows

package bench

import "os/exec"

func hideWindow(_ *exec.Cmd) {}
