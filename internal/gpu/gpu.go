package gpu

import (
	"context"
	"strings"
	"sync"
	"time"
)

// GPUInfo represents live telemetry for a single GPU adapter (NVIDIA, AMD, Intel, or Apple Silicon).
type GPUInfo struct {
	Index          int     `json:"index"`
	Name           string  `json:"name"`
	Vendor         string  `json:"vendor,omitempty"` // nvidia | amd | intel | apple
	UnifiedMemory  bool    `json:"unified_memory,omitempty"`
	MemoryUsedMiB  int     `json:"memory_used_mib"`
	MemoryTotalMiB int     `json:"memory_total_mib"`
	UtilPercent    int     `json:"util_percent"`
	TempC          int     `json:"temp_c"`
	PowerDrawW     float64 `json:"power_draw_w"`
}

// Snapshot holds the latest aggregated GPU poll result across registered telemetry providers.
type Snapshot struct {
	Available bool      `json:"available"`
	Provider  string    `json:"provider,omitempty"`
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

// Query polls all registered GPU telemetry providers and returns an aggregated snapshot.
func Query(ctx context.Context) Snapshot {
	snap := queryAllProviders(ctx)
	if snap.Available {
		lastSnapMu.Lock()
		lastSnap = snap
		hasSnap = true
		lastSnapMu.Unlock()
	}
	return snap
}
