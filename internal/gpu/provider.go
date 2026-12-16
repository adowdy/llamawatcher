package gpu

import (
	"context"
	"strings"
	"sync"
	"time"
)

// Provider queries GPU telemetry for one hardware vendor or platform backend.
type Provider interface {
	Name() string
	Query(ctx context.Context) (Snapshot, bool)
}

var (
	providersMu sync.RWMutex
	providers   []Provider
)

// RegisterProvider registers a GPU telemetry provider.
func RegisterProvider(p Provider) {
	if p == nil {
		return
	}
	providersMu.Lock()
	defer providersMu.Unlock()
	providers = append(providers, p)
}

func currentProviders() []Provider {
	providersMu.RLock()
	defer providersMu.RUnlock()
	out := make([]Provider, len(providers))
	copy(out, providers)
	return out
}

// ResetProvidersForTest replaces registered providers (for unit testing only).
func ResetProvidersForTest(list ...Provider) func() {
	providersMu.Lock()
	prev := make([]Provider, len(providers))
	copy(prev, providers)
	providers = append([]Provider{}, list...)
	providersMu.Unlock()
	return func() {
		providersMu.Lock()
		providers = prev
		providersMu.Unlock()
	}
}

func queryAllProviders(ctx context.Context) Snapshot {
	snap := Snapshot{UpdatedAt: time.Now()}
	list := currentProviders()

	var (
		allGPUs      []GPUInfo
		activeNames  []string
		errMessages  []string
		nextIndex    int
	)
	for _, p := range list {
		subSnap, ok := p.Query(ctx)
		if !ok || !subSnap.Available || len(subSnap.GPUs) == 0 {
			if subSnap.Error != "" {
				errMessages = append(errMessages, p.Name()+": "+subSnap.Error)
			}
			continue
		}
		activeNames = append(activeNames, p.Name())
		for _, g := range subSnap.GPUs {
			if g.Vendor == "" {
				g.Vendor = p.Name()
			}
			if len(activeNames) > 1 {
				g.Index = nextIndex
			}
			nextIndex++
			allGPUs = append(allGPUs, g)
		}
	}

	if len(allGPUs) > 0 {
		snap.Available = true
		snap.Provider = strings.Join(activeNames, "+")
		snap.GPUs = allGPUs
		return snap
	}
	if len(errMessages) > 0 {
		snap.Error = strings.Join(errMessages, "; ")
	} else {
		snap.Error = "no supported GPU telemetry tools found (nvidia-smi / amd-smi / rocm-smi / xpu-smi / Apple Metal)"
	}
	return snap
}
