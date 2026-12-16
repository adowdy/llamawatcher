package gpu

import (
	"bytes"
	"encoding/json"
	"strconv"
	"strings"
)

// parseAppleTelemetry parses macOS system_profiler SPDisplaysDataType JSON + sysctl hw.memsize + vm_stat text.
func parseAppleTelemetry(spDisplaysJSON []byte, totalMemBytes uint64, vmStatOut string) []GPUInfo {
	var sp struct {
		Displays []struct {
			Name   string `json:"sppci_model"`
			Vendor string `json:"spdisplays_vendor"`
		} `json:"SPDisplaysDataType"`
	}
	gpuName := "Apple Silicon GPU"
	if err := json.Unmarshal(bytes.TrimSpace(spDisplaysJSON), &sp); err == nil && len(sp.Displays) > 0 {
		for _, d := range sp.Displays {
			if strings.Contains(strings.ToLower(d.Vendor), "apple") || strings.Contains(strings.ToLower(d.Name), "apple") {
				if strings.TrimSpace(d.Name) != "" {
					gpuName = strings.TrimSpace(d.Name)
					break
				}
			}
		}
	}

	totalMiB := int(totalMemBytes / (1024 * 1024))
	usedMiB := parseAppleVMStatUsedMiB(vmStatOut)
	if usedMiB > totalMiB && totalMiB > 0 {
		usedMiB = totalMiB
	}
	if totalMiB <= 0 && len(sp.Displays) == 0 {
		return nil
	}

	return []GPUInfo{
		{
			Index:          0,
			Name:           gpuName + " (Metal)",
			Vendor:         "apple",
			UnifiedMemory:  true,
			MemoryUsedMiB:  usedMiB,
			MemoryTotalMiB: totalMiB,
		},
	}
}

func parseAppleVMStatUsedMiB(vmStatOut string) int {
	if strings.TrimSpace(vmStatOut) == "" {
		return 0
	}
	var pageSize uint64 = 16384
	var active, wired, compressed uint64
	for _, line := range strings.Split(strings.ReplaceAll(vmStatOut, "\r\n", "\n"), "\n") {
		low := strings.ToLower(line)
		if strings.Contains(low, "page size of") {
			for _, f := range strings.Fields(line) {
				if n, err := strconv.ParseUint(strings.TrimSuffix(f, "bytes)"), 10, 64); err == nil && n > 0 {
					pageSize = n
					break
				}
			}
			continue
		}
		parts := strings.SplitN(line, ":", 2)
		if len(parts) != 2 {
			continue
		}
		key := strings.TrimSpace(strings.ToLower(parts[0]))
		valStr := strings.TrimSpace(strings.TrimSuffix(parts[1], "."))
		n, err := strconv.ParseUint(valStr, 10, 64)
		if err != nil {
			continue
		}
		switch {
		case strings.HasPrefix(key, "pages active"):
			active = n
		case strings.HasPrefix(key, "pages wired down"):
			wired = n
		case strings.HasPrefix(key, "pages occupied by compressor"):
			compressed = n
		}
	}
	usedBytes := (active + wired + compressed) * pageSize
	return int(usedBytes / (1024 * 1024))
}
