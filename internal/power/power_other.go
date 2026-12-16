//go:build !windows

package power

import (
	"context"
	"fmt"
	"os/exec"
	"runtime"
	"strings"
)

type unixExecutor struct{}

func newOSExecutor() Executor {
	return &unixExecutor{}
}

func (e *unixExecutor) RequestGracefulClose(_ context.Context) (int, error) {
	return 0, nil
}

func (e *unixExecutor) CountOpenApps(_ context.Context) int {
	return 0
}

func (e *unixExecutor) ExecutePower(ctx context.Context, action string, _ bool) error {
	if runtime.GOOS == "darwin" {
		flag := "-h"
		if action == ActionRestart {
			flag = "-r"
		}
		out, err := exec.CommandContext(ctx, "shutdown", flag, "now").CombinedOutput()
		if err != nil {
			return fmt.Errorf("shutdown %s now: %s (%w)", flag, strings.TrimSpace(string(out)), err)
		}
		return nil
	}

	subcmd := "poweroff"
	sdFlag := "-h"
	if action == ActionRestart {
		subcmd = "reboot"
		sdFlag = "-r"
	}
	if _, err := exec.LookPath("systemctl"); err == nil {
		if out, err := exec.CommandContext(ctx, "systemctl", subcmd).CombinedOutput(); err == nil {
			return nil
		} else if out2, err2 := exec.CommandContext(ctx, "systemctl", subcmd, "--force").CombinedOutput(); err2 == nil {
			return nil
		} else {
			_ = out
			_ = out2
		}
	}
	out, err := exec.CommandContext(ctx, "shutdown", sdFlag, "now").CombinedOutput()
	if err != nil {
		return fmt.Errorf("shutdown %s now: %s (%w)", sdFlag, strings.TrimSpace(string(out)), err)
	}
	return nil
}

func (e *unixExecutor) AbortOS(ctx context.Context) error {
	if runtime.GOOS == "linux" {
		_ = exec.CommandContext(ctx, "shutdown", "-c").Run()
	}
	return nil
}
