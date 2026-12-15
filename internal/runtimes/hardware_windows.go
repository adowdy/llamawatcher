//go:build windows

package runtimes

import (
	"bytes"
	"context"
	"os/exec"
	"strings"
	"time"
)

func probePlatformGPUs(ctx context.Context) []DetectedGPU {
	qCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()

	cmd := exec.CommandContext(
		qCtx,
		"powershell",
		"-NoProfile",
		"-NonInteractive",
		"-Command",
		"Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + '|' + $_.AdapterCompatibility + '|' + $_.DriverVersion }",
	)
	hideWindow(cmd)
	var out bytes.Buffer
	cmd.Stdout = &out
	if err := cmd.Run(); err != nil {
		return nil
	}

	var gpus []DetectedGPU
	for _, rawLine := range strings.Split(strings.ReplaceAll(out.String(), "\r\n", "\n"), "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}
		parts := strings.Split(line, "|")
		name := strings.TrimSpace(parts[0])
		if name == "" {
			continue
		}
		compat := ""
		driver := ""
		if len(parts) > 1 {
			compat = strings.TrimSpace(parts[1])
		}
		if len(parts) > 2 {
			driver = strings.TrimSpace(parts[2])
		}
		vendor := detectVendorFromStrings(name, compat)
		gpus = append(gpus, DetectedGPU{
			Name:          name,
			Vendor:        vendor,
			Discrete:      isDiscreteGPU(vendor, name),
			DriverVersion: driver,
		})
	}
	return gpus
}
