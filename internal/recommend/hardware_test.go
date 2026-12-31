package recommend

import (
	"testing"

	"github.com/adowdy/llamawatcher/internal/config"
	"github.com/adowdy/llamawatcher/internal/gpu"
	"github.com/adowdy/llamawatcher/internal/runtimes"
	"github.com/adowdy/llamawatcher/internal/sysinfo"
)

func TestBuildSystemCapabilitiesMultiGPUPicksLargestRTX5090AndRecommendsBasalt(t *testing.T) {
	hw := runtimes.HardwareProfile{
		OS:            "windows",
		Arch:          "amd64",
		PrimaryVendor: "nvidia",
		PrimaryGPU:    "NVIDIA GeForce RTX 5090",
		CUDAVersion:   "13.4",
		CUDAMajor:     13,
		HasBlackwell:  true,
	}
	gpuSnap := gpu.Snapshot{
		Available: true,
		Provider:  "nvidia",
		GPUs: []gpu.GPUInfo{
			{Index: 0, Name: "NVIDIA GeForce RTX 4070 Ti SUPER", Vendor: "nvidia", MemoryTotalMiB: 16376, MemoryUsedMiB: 2500},
			{Index: 1, Name: "NVIDIA GeForce RTX 5090", Vendor: "nvidia", MemoryTotalMiB: 32607, MemoryUsedMiB: 10},
		},
	}
	sysSnap := sysinfo.Snapshot{Available: true, CPUCount: 24, PhysicalCores: 12, MemTotalMiB: 32768}

	caps := BuildSystemCapabilities(hw, gpuSnap, sysSnap, "")
	if caps.TargetGPU == nil || caps.TargetGPU.Name != "NVIDIA GeForce RTX 5090" || caps.TargetGPU.Index != 1 {
		t.Fatalf("expected largest GPU (RTX 5090 idx 1), got %+v", caps.TargetGPU)
	}
	if !caps.MultiGPUDetected {
		t.Fatal("expected MultiGPUDetected=true")
	}
	if caps.VRAMTier != "32gb" {
		t.Fatalf("VRAMTier = %q, want 32gb", caps.VRAMTier)
	}
	if caps.RecommendedEngine != config.EngineBasalt {
		t.Fatalf("RecommendedEngine = %q, want basalt", caps.RecommendedEngine)
	}
	if caps.Headroom.VRAMReserveMiB != 2560 || caps.Headroom.UsableVRAMMiB != 32607-2560 {
		t.Fatalf("unexpected Windows desktop headroom: %+v", caps.Headroom)
	}
	if caps.RecommendedThreads != 12 {
		t.Fatalf("RecommendedThreads = %d, want 12 (physical cores)", caps.RecommendedThreads)
	}
}

func TestHighRAMLowVRAMRecommendsStrata(t *testing.T) {
	caps := BuildSystemCapabilities(
		runtimes.HardwareProfile{OS: "windows", Arch: "amd64"},
		gpu.Snapshot{
			Available: true,
			GPUs:      []gpu.GPUInfo{{Index: 0, Name: "NVIDIA GeForce RTX 4070 Ti SUPER", Vendor: "nvidia", MemoryTotalMiB: 16384}},
		},
		sysinfo.Snapshot{Available: true, CPUCount: 16, PhysicalCores: 8, MemTotalMiB: 65536},
		"",
	)
	if caps.VRAMTier != "16gb" || caps.RAMBand != "64GB" {
		t.Fatalf("unexpected tier/ram: %s / %s", caps.VRAMTier, caps.RAMBand)
	}
	if caps.RecommendedEngine != config.EngineStrata {
		t.Fatalf("expected Strata for 16GB VRAM + 64GB RAM MoE box, got %q (%s)", caps.RecommendedEngine, caps.RecommendedEngineReason)
	}
}

func TestHighUnifiedDGXSparkRecommendsStrataWithDiversePool(t *testing.T) {
	caps := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "dgx-spark-128gb"})
	if !caps.UnifiedMemory || caps.VRAMTier != "unified-128gb+" {
		t.Fatalf("expected unified-128gb+, got unified=%v tier=%q", caps.UnifiedMemory, caps.VRAMTier)
	}
	if caps.RecommendedEngine != config.EngineStrata {
		t.Fatalf("expected Strata for 128 GB unified pool, got %q", caps.RecommendedEngine)
	}
	if !caps.Simulated || caps.SimulationPreset != "dgx-spark-128gb" {
		t.Fatalf("expected Simulated=true preset=dgx-spark-128gb, got %+v", caps)
	}
}

func Test8GBFloorAndHeadlessLinuxHeadroomRecovery(t *testing.T) {
	win8 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-8gb-16ram"})
	if win8.VRAMTier != "8gb" {
		t.Fatalf("expected 8gb tier, got %q", win8.VRAMTier)
	}
	if win8.Headroom.VRAMReserveMiB != 1536 || win8.Headroom.UsableVRAMMiB != 8192-1536 {
		t.Fatalf("unexpected 8 GB Windows headroom: %+v", win8.Headroom)
	}
	if win8.RecommendedEngine != config.EngineLlamaCpp {
		t.Fatalf("expected llama.cpp on 8 GB / 16 GB RAM, got %q", win8.RecommendedEngine)
	}

	win24 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "win-24gb-32ram"})
	lin24 := ApplyOverride(SystemCapabilities{}, HardwareOverride{Preset: "linux-24gb-headless"})
	if lin24.Headroom.UsableVRAMMiB <= win24.Headroom.UsableVRAMMiB+1500 {
		t.Fatalf("expected Headless Linux to recover >=1.5 GiB usable VRAM vs Windows desktop: win=%d lin=%d",
			win24.Headroom.UsableVRAMMiB, lin24.Headroom.UsableVRAMMiB)
	}
}
