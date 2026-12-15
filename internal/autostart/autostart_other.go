//go:build !windows

package autostart

import "errors"

func Supported() bool { return false }

func IsEnabled() bool { return false }

func SetEnabled(_ bool, _ string) error {
	return errors.New("start-with-OS toggle is only implemented on Windows; use systemd on Linux")
}
