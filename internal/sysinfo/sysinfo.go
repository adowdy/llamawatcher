package sysinfo

import (
	"runtime"
	"time"
)

// Snapshot captures live host CPU and system memory telemetry.
type Snapshot struct {
	Available   bool      `json:"available"`
	CPUCount    int       `json:"cpu_count"`
	CPUPercent  float64   `json:"cpu_percent"`
	MemUsedMiB  uint64    `json:"mem_used_mib"`
	MemTotalMiB uint64    `json:"mem_total_mib"`
	MemUsedPct  float64   `json:"mem_used_pct"`
	Error       string    `json:"error,omitempty"`
	UpdatedAt   time.Time `json:"updated_at"`
}

// Query returns current host CPU utilization and RAM usage.
func Query() Snapshot {
	snap := queryPlatform()
	snap.CPUCount = runtime.NumCPU()
	snap.UpdatedAt = time.Now()
	if snap.MemTotalMiB > 0 {
		snap.MemUsedPct = float64(snap.MemUsedMiB) / float64(snap.MemTotalMiB) * 100.0
	}
	return snap
}
