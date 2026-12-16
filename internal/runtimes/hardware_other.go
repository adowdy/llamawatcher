//go:build !windows

package runtimes

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

func probePlatformGPUs(_ context.Context) []DetectedGPU {
	if runtime.GOOS == "darwin" {
		if runtime.GOARCH == "arm64" {
			return []DetectedGPU{{
				Name:     "Apple Silicon (Metal)",
				Vendor:   "apple",
				Discrete: true,
			}}
		}
		return nil
	}

	matches, err := filepath.Glob("/sys/class/drm/card*/device/vendor")
	if err != nil {
		return nil
	}
	var gpus []DetectedGPU
	for _, path := range matches {
		raw, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		id := strings.ToLower(strings.TrimSpace(string(raw)))
		switch id {
		case "0x10de":
			gpus = append(gpus, DetectedGPU{Name: "NVIDIA GPU", Vendor: "nvidia", Discrete: true})
		case "0x1002":
			gpus = append(gpus, DetectedGPU{Name: "AMD Radeon GPU", Vendor: "amd", Discrete: true})
		case "0x8086":
			gpus = append(gpus, DetectedGPU{Name: "Intel GPU", Vendor: "intel", Discrete: false})
		}
	}
	return gpus
}
