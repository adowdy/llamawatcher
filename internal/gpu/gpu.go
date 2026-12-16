package gpu

import (
	"bytes"
	"context"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
)

// GPUInfo represents live telemetry for a single NVIDIA GPU from nvidia-smi.
type GPUInfo struct {
	Index          int     `json:"index"`
	Name           string  `json:"name"`
	MemoryUsedMiB  int     `json:"memory_used_mib"`
	MemoryTotalMiB int     `json:"memory_total_mib"`
	UtilPercent    int     `json:"util_percent"`
	TempC          int     `json:"temp_c"`
	PowerDrawW     float64 `json:"power_draw_w"`
}

// Snapshot holds the latest GPU poll result.
type Snapshot struct {
	Available bool      `json:"available"`
	Error     string    `json:"error,omitempty"`
	UpdatedAt time.Time `json:"updated_at"`
	GPUs      []GPUInfo `json:"gpus"`
}

var (
	lastSnapMu sync.RWMutex
	lastSnap   Snapshot
	hasSnap    bool
)

// CachedGPUNames returns GPU names from the most recent snapshot (refreshing if absent or stale > 30s).
func CachedGPUNames() []string {
	lastSnapMu.RLock()
	cached := lastSnap
	ok := hasSnap
	lastSnapMu.RUnlock()

	if !ok || time.Since(cached.UpdatedAt) > 30*time.Second {
		ctx, cancel := context.WithTimeout(context.Background(), 1500*time.Millisecond)
		cached = Query(ctx)
		cancel()
	}
	if !cached.Available || len(cached.GPUs) == 0 {
		return nil
	}
	names := make([]string, 0, len(cached.GPUs))
	for _, g := range cached.GPUs {
		if n := strings.TrimSpace(g.Name); n != "" {
			names = append(names, n)
		}
	}
	return names
}

// Query queries nvidia-smi with a short timeout. Works identically on Windows and Linux.
func Query(ctx context.Context) Snapshot {
	snap := Snapshot{UpdatedAt: time.Now()}
	qCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()

	cmd := exec.CommandContext(
		qCtx,
		"nvidia-smi",
		"--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
		"--format=csv,noheader,nounits",
	)
	hideWindow(cmd)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = err.Error()
		}
		snap.Error = msg
		return snap
	}

	lines := strings.Split(strings.TrimSpace(stdout.String()), "\n")
	gpus := make([]GPUInfo, 0, len(lines))
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		parts := strings.Split(line, ",")
		if len(parts) < 7 {
			continue
		}
		idx, _ := strconv.Atoi(strings.TrimSpace(parts[0]))
		memUsed, _ := strconv.Atoi(strings.TrimSpace(parts[2]))
		memTotal, _ := strconv.Atoi(strings.TrimSpace(parts[3]))
		utilPct, _ := strconv.Atoi(strings.TrimSpace(parts[4]))
		tempC, _ := strconv.Atoi(strings.TrimSpace(parts[5]))
		powerW, _ := strconv.ParseFloat(strings.TrimSpace(parts[6]), 64)

		gpus = append(gpus, GPUInfo{
			Index:          idx,
			Name:           strings.TrimSpace(parts[1]),
			MemoryUsedMiB:  memUsed,
			MemoryTotalMiB: memTotal,
			UtilPercent:    utilPct,
			TempC:          tempC,
			PowerDrawW:     powerW,
		})
	}

	snap.Available = true
	snap.GPUs = gpus

	lastSnapMu.Lock()
	lastSnap = snap
	hasSnap = true
	lastSnapMu.Unlock()
	return snap
}
