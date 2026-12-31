//go:build darwin

package sysinfo

import (
	"bytes"
	"context"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

func queryPlatform() Snapshot {
	var snap Snapshot
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	if raw := runSysctl(ctx, "hw.memsize"); raw != "" {
		if totalBytes, err := strconv.ParseUint(raw, 10, 64); err == nil && totalBytes > 0 {
			snap.MemTotalMiB = totalBytes / (1024 * 1024)
			snap.Available = true
		}
	}
	if raw := runSysctl(ctx, "hw.physicalcpu"); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			snap.PhysicalCores = n
		}
	}

	var vmOut bytes.Buffer
	vmCmd := exec.CommandContext(ctx, "vm_stat")
	vmCmd.Stdout = &vmOut
	if vmCmd.Run() == nil {
		usedMiB := parseDarwinVMStatUsedMiB(vmOut.String())
		if snap.MemTotalMiB > 0 && usedMiB > snap.MemTotalMiB {
			usedMiB = snap.MemTotalMiB
		}
		snap.MemUsedMiB = usedMiB
		snap.Available = true
	}
	return snap
}

func runSysctl(ctx context.Context, key string) string {
	var buf bytes.Buffer
	cmd := exec.CommandContext(ctx, "sysctl", "-n", key)
	cmd.Stdout = &buf
	if cmd.Run() != nil {
		return ""
	}
	return strings.TrimSpace(buf.String())
}

func parseDarwinVMStatUsedMiB(out string) uint64 {
	var pageSize uint64 = 16384
	var active, wired, compressed uint64
	for _, line := range strings.Split(strings.ReplaceAll(out, "\r\n", "\n"), "\n") {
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
	return ((active + wired + compressed) * pageSize) / (1024 * 1024)
}
