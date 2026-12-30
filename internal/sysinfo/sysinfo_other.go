//go:build !windows && !darwin

package sysinfo

import (
	"bufio"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
)

var (
	cpuMu     sync.Mutex
	hasPrev   bool
	prevIdle  uint64
	prevTotal uint64
)

func queryPlatform() Snapshot {
	var snap Snapshot

	if f, err := os.Open("/proc/meminfo"); err == nil {
		defer f.Close()
		var totalKB, availKB uint64
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			fields := strings.Fields(sc.Text())
			if len(fields) < 2 {
				continue
			}
			val, _ := strconv.ParseUint(fields[1], 10, 64)
			switch fields[0] {
			case "MemTotal:":
				totalKB = val
			case "MemAvailable:":
				availKB = val
			}
		}
		if totalKB > 0 {
			snap.MemTotalMiB = totalKB / 1024
			if availKB <= totalKB {
				snap.MemUsedMiB = (totalKB - availKB) / 1024
			}
			snap.Available = true
		}
	}

	if data, err := os.ReadFile("/proc/stat"); err == nil {
		lines := strings.SplitN(string(data), "\n", 2)
		if len(lines) > 0 && strings.HasPrefix(lines[0], "cpu ") {
			fields := strings.Fields(lines[0])[1:]
			var total, idle uint64
			for i, f := range fields {
				v, _ := strconv.ParseUint(f, 10, 64)
				total += v
				if i == 3 || i == 4 { // idle + iowait
					idle += v
				}
			}
			cpuMu.Lock()
			if hasPrev && total > prevTotal {
				dTotal := total - prevTotal
				dIdle := idle - prevIdle
				if dIdle <= dTotal {
					pct := float64(dTotal-dIdle) / float64(dTotal) * 100.0
					snap.CPUPercent = math.Round(pct*10) / 10
				}
			}
			prevIdle = idle
			prevTotal = total
			hasPrev = true
			cpuMu.Unlock()
			snap.Available = true
		}
	}

	if data, err := os.ReadFile("/proc/cpuinfo"); err == nil {
		snap.PhysicalCores = parseLinuxPhysicalCores(string(data))
	}

	return snap
}

func parseLinuxPhysicalCores(cpuinfo string) int {
	seen := map[string]bool{}
	physID := ""
	coreID := ""
	flush := func() {
		if coreID != "" {
			seen[physID+":"+coreID] = true
		}
		physID = ""
		coreID = ""
	}
	for _, line := range strings.Split(cpuinfo, "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			flush()
			continue
		}
		parts := strings.SplitN(trimmed, ":", 2)
		if len(parts) != 2 {
			continue
		}
		k := strings.TrimSpace(parts[0])
		v := strings.TrimSpace(parts[1])
		switch k {
		case "physical id":
			physID = v
		case "core id":
			coreID = v
		}
	}
	flush()
	return len(seen)
}
