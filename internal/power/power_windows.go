//go:build windows

package power

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"syscall"
	"time"
)

type windowsExecutor struct{}

func newOSExecutor() Executor {
	return &windowsExecutor{}
}

func hideWindow(cmd *exec.Cmd) {
	if cmd.SysProcAttr == nil {
		cmd.SysProcAttr = &syscall.SysProcAttr{}
	}
	cmd.SysProcAttr.HideWindow = true
	cmd.SysProcAttr.CreationFlags |= 0x08000000 // CREATE_NO_WINDOW
}

func buildWindowFilterScript(closeWindows bool) string {
	selfPID := os.Getpid()
	closeSnippet := ""
	if closeWindows {
		closeSnippet = " | ForEach-Object { $_.CloseMainWindow() | Out-Null; $_ }"
	}
	return fmt.Sprintf(
		`$self = %d; $skip = @('explorer','searchhost','startmenuexperiencehost','shellexperiencehost','textinputhost','lockapp','systemsettings','applicationframehost','taskmgr'); `+
			`$procs = Get-Process | Where-Object { $_.Id -ne $self -and $_.MainWindowHandle -ne 0 -and $_.MainWindowTitle -ne '' -and ($skip -notcontains $_.ProcessName.ToLowerInvariant()) }%s; `+
			`Write-Output (@($procs).Count)`,
		selfPID, closeSnippet,
	)
}

func (e *windowsExecutor) runWindowProbe(ctx context.Context, closeWindows bool) (int, error) {
	qCtx, cancel := context.WithTimeout(ctx, 4*time.Second)
	defer cancel()

	cmd := exec.CommandContext(
		qCtx,
		"powershell",
		"-NoProfile",
		"-NonInteractive",
		"-Command",
		buildWindowFilterScript(closeWindows),
	)
	hideWindow(cmd)
	var out bytes.Buffer
	cmd.Stdout = &out
	if err := cmd.Run(); err != nil {
		return 0, err
	}
	n, err := strconv.Atoi(strings.TrimSpace(out.String()))
	if err != nil {
		return 0, nil
	}
	return n, nil
}

func (e *windowsExecutor) RequestGracefulClose(ctx context.Context) (int, error) {
	return e.runWindowProbe(ctx, true)
}

func (e *windowsExecutor) CountOpenApps(ctx context.Context) int {
	n, _ := e.runWindowProbe(ctx, false)
	return n
}

func (e *windowsExecutor) ExecutePower(ctx context.Context, action string, force bool) error {
	flag := "/s"
	if action == ActionRestart {
		flag = "/r"
	}
	args := []string{flag}
	if force {
		args = append(args, "/f")
	}
	args = append(args, "/t", "0", "/d", "p:4:1", "/c", fmt.Sprintf("LlamaWatcher: Host %s requested", action))

	cmd := exec.CommandContext(ctx, "shutdown.exe", args...)
	hideWindow(cmd)
	out, err := cmd.CombinedOutput()
	if err != nil {
		msg := strings.TrimSpace(string(out))
		if msg != "" {
			return fmt.Errorf("shutdown.exe %s: %s (%w)", flag, msg, err)
		}
		return fmt.Errorf("shutdown.exe %s: %w", flag, err)
	}
	return nil
}

func (e *windowsExecutor) AbortOS(ctx context.Context) error {
	cmd := exec.CommandContext(ctx, "shutdown.exe", "/a")
	hideWindow(cmd)
	_ = cmd.Run()
	return nil
}
