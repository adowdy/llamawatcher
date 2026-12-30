package sysinfo

import (
	"runtime"
	"time"
)

// Snapshot captures live host CPU and system memory telemetry.
type Snapshot struct {
	Available     bool      `json:"available"`
	CPUCount      int       `json:"cpu_count"`
	PhysicalCores int       `json:"physical_cores"`
	CPUPercent    float64   `json:"cpu_percent"`
	MemUsedMiB    uint64    `json:"mem_used_mib"`
	MemTotalMiB   uint64    `json:"mem_total_mib"`
	MemUsedPct    float64   `json:"mem_used_pct"`
	Error         string    `json:"error,omitempty"`
	UpdatedAt     time.Time `json:"updated_at"`
}

// Query returns current host CPU utilization, core topology, and RAM usage.
func Query() Snapshot {
	snap := queryPlatform()
	snap.CPUCount = runtime.NumCPU()
	if snap.PhysicalCores <= 0 {
		// Conservative fallback when physical core count cannot be probed: assume 2-way SMT if >=4 logical CPUs.
		if snap.CPUCount >= 4 && snap.CPUCount%2 == 0 {
			snap.PhysicalCores = snap.CPUCount / 2
		} else {
			snap.PhysicalCores = snap.CPUCount
		}
	}
	if snap.PhysicalCores > snap.CPUCount && snap.CPUCount > 0 {
		snap.PhysicalCores = snap.CPUCount
	}
	snap.UpdatedAt = time.Now()
	if snap.MemTotalMiB > 0 {
		snap.MemUsedPct = float64(snap.MemUsedMiB) / float64(snap.MemTotalMiB) * 100.0
	}
	return snap
}
