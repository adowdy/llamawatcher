//go:build darwin

package forensics

import (
	"fmt"
	"os/exec"
	"strings"
)

// NotifyDesktop triggers a non-blocking macOS notification banner (best-effort).
func NotifyDesktop(title, body string) {
	t := strings.ReplaceAll(title, `"`, `'`)
	b := strings.ReplaceAll(body, `"`, `'`)
	script := fmt.Sprintf(`display notification "%s" with title "%s"`, b, t)
	_ = exec.Command("osascript", "-e", script).Start()
}
