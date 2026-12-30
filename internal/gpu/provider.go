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
		allGPUs        []GPUInfo
		activeNames    []string
		errMessages    []string
		seenVendors    = map[string]bool{}
		seenNames      = map[string]bool{}
		fallbackProvs  []Provider
		nextIndex      int
	)
	for _, p := range list {
		if p.Name() == "windows-registry" {
			fallbackProvs = append(fallbackProvs, p)
			continue
		}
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
			seenVendors[strings.ToLower(g.Vendor)] = true
			seenNames[strings.ToLower(strings.TrimSpace(g.Name))] = true
			if len(activeNames) > 1 {
				g.Index = nextIndex
			}
			nextIndex++
			allGPUs = append(allGPUs, g)
		}
	}

	// Run registry fallback providers only for vendors not already reported by an active SMI tool.
	for _, p := range fallbackProvs {
		subSnap, ok := p.Query(ctx)
		if !ok || !subSnap.Available || len(subSnap.GPUs) == 0 {
			continue
		}
		added := 0
		for _, fg := range subSnap.GPUs {
			v := strings.ToLower(strings.TrimSpace(fg.Vendor))
			key := strings.ToLower(strings.TrimSpace(fg.Name))
			if key == "" || seenNames[key] || seenVendors[v] {
				continue
			}
			// Skip tiny integrated display stubs (< 1 GiB) when a real GPU was already found.
			if len(allGPUs) > 0 && fg.MemoryTotalMiB < 1024 {
				continue
			}
			seenNames[key] = true
			fg.Index = nextIndex
			nextIndex++
			allGPUs = append(allGPUs, fg)
			added++
		}
		if added > 0 {
			activeNames = append(activeNames, p.Name())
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

func inferGPUVendorFromName(name string) string {
	low := strings.ToLower(strings.TrimSpace(name))
	switch {
	case strings.Contains(low, "nvidia") || strings.Contains(low, "geforce") || strings.Contains(low, "quadro") || strings.Contains(low, "tesla") || strings.Contains(low, "rtx "):
		return "nvidia"
	case strings.Contains(low, "amd") || strings.Contains(low, "radeon"):
		return "amd"
	case strings.Contains(low, "intel") || strings.Contains(low, "arc "):
		return "intel"
	case strings.Contains(low, "apple"):
		return "apple"
	default:
		return "unknown"
	}
}
