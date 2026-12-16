package gpu

import (
	"context"
	"testing"
	"time"
)

type stubProvider struct {
	name string
	snap Snapshot
	ok   bool
}

func (s stubProvider) Name() string { return s.name }
func (s stubProvider) Query(_ context.Context) (Snapshot, bool) {
	return s.snap, s.ok
}

func TestParseMultiVendorGPUs(t *testing.T) {
	nv := parseNvidiaSMI("0, NVIDIA GeForce RTX 5090, 4096, 32607, 12, 41, 65.5\n")
	if len(nv) != 1 || nv[0].Vendor != "nvidia" || nv[0].MemoryTotalMiB != 32607 {
		t.Fatalf("unexpected nvidia parse: %+v", nv)
	}

	rocm := parseROCmSMIJSON([]byte(`{
		"card0": {
			"Card Series": "AMD Radeon RX 7900 XTX",
			"VRAM Total Used Memory (B)": "2147483648",
			"VRAM Total Memory (B)": "25769803776",
			"GPU use (%)": "45",
			"Temperature (Sensor edge) (C)": "52",
			"Average Graphics Package Power (W)": "180.5"
		}
	}`))
	if len(rocm) != 1 || rocm[0].Vendor != "amd" || rocm[0].MemoryTotalMiB != 24576 || rocm[0].UtilPercent != 45 {
		t.Fatalf("unexpected rocm-smi parse: %+v", rocm)
	}

	intel := parseXPUSMIJSON([]byte(`{"device_list":[{"device_id":0,"device_name":"Intel Arc B580","memory_physical_size_mib":12288,"memory_used_mib":1024,"gpu_utilization":22,"gpu_temperature_c":48}]}`))
	if len(intel) != 1 || intel[0].Vendor != "intel" || intel[0].MemoryTotalMiB != 12288 {
		t.Fatalf("unexpected xpu-smi parse: %+v", intel)
	}

	apple := parseAppleTelemetry(
		[]byte(`{"SPDisplaysDataType":[{"sppci_model":"Apple M3 Max","spdisplays_vendor":"sppci_vendor_Apple"}]}`),
		64*1024*1024*1024,
		"Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages active: 100000.\nPages wired down: 50000.\nPages occupied by compressor: 10000.\n",
	)
	if len(apple) != 1 || apple[0].Vendor != "apple" || !apple[0].UnifiedMemory || apple[0].MemoryTotalMiB != 65536 || apple[0].MemoryUsedMiB <= 0 {
		t.Fatalf("unexpected apple telemetry parse: %+v", apple)
	}
}

func TestMultiProviderAggregation(t *testing.T) {
	restore := ResetProvidersForTest(
		stubProvider{
			name: "nvidia",
			ok:   true,
			snap: Snapshot{Available: true, UpdatedAt: time.Now(), GPUs: []GPUInfo{{Index: 0, Name: "RTX 5090"}}},
		},
		stubProvider{
			name: "amd",
			ok:   true,
			snap: Snapshot{Available: true, UpdatedAt: time.Now(), GPUs: []GPUInfo{{Index: 0, Name: "RX 7900 XTX"}}},
		},
	)
	defer restore()

	snap := queryAllProviders(context.Background())
	if !snap.Available || snap.Provider != "nvidia+amd" || len(snap.GPUs) != 2 {
		t.Fatalf("unexpected multi-provider snapshot: %+v", snap)
	}
	if snap.GPUs[0].Vendor != "nvidia" || snap.GPUs[1].Vendor != "amd" || snap.GPUs[1].Index != 1 {
		t.Fatalf("expected re-indexed GPUs across providers, got %+v", snap.GPUs)
	}
}
