//go:build windows

package forensics

import (
	"fmt"
	"os/exec"
	"strings"
	"syscall"
)

const createNoWindow = 0x08000000

// NotifyDesktop triggers a non-blocking Windows toast notification (best-effort).
func NotifyDesktop(title, body string) {
	t := psEscapeSingle(title)
	b := psEscapeSingle(body)
	script := fmt.Sprintf(
		`try { [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null; `+
			`$tpl = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02); `+
			`$nodes = $tpl.GetElementsByTagName('text'); `+
			`$nodes.Item(0).AppendChild($tpl.CreateTextNode('%s')) > $null; `+
			`$nodes.Item(1).AppendChild($tpl.CreateTextNode('%s')) > $null; `+
			`$toast = [Windows.UI.Notifications.ToastNotification]::new($tpl); `+
			`[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('LlamaWatcher').Show($toast) } catch {}`,
		t, b,
	)
	cmd := exec.Command("powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script)
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: createNoWindow}
	_ = cmd.Start()
}

func psEscapeSingle(s string) string {
	s = strings.ReplaceAll(s, "\r", " ")
	s = strings.ReplaceAll(s, "\n", " ")
	return strings.ReplaceAll(s, "'", "''")
}
