//go:build !windows

package config

import "os/exec"

func hideWindow(_ *exec.Cmd) {}
