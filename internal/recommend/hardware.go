package recommend

import (
	"context"
	"fmt"
	"runtime"
	"sort"
	"strings"

	"github.com/adowdy/llamawatcher/internal/config"
	"github.com/adowdy/llamawatcher/internal/gpu"
	"github.com/adowdy/llamawatcher/internal/runtimes"
	"github.com/adowdy/llamawatcher/internal/sysinfo"
)

const (
	OSProfileWindowsDesktop = "windows_desktop"
	OSProfileHeadlessLinux  = "headless_linux"
	OSProfileLinuxDesktop   = "linux_desktop"
	OSProfileMacOSDesktop   = "macos_desktop"
)

// GPUCapability describes a single GPU adapter enriched with sizing metadata.
type GPUCapability struct {
	Index          int    `json:"index"`
	Name           string `json:"name"`
	Vendor         string `json:"vendor"` // nvidia | amd | intel | apple | unknown
	Discrete       bool   `json:"discrete"`
	UnifiedMemory  bool   `json:"unified_memory"`
	Blackwell      bool   `json:"blackwell"`
	TotalVRAMMiB   int    `json:"total_vram_mib"`
	UsedVRAMMiB    int    `json:"used_vram_mib"`
	FreeVRAMMiB    int    `json:"free_vram_mib"`
	DriverVersion  string `json:"driver_version,omitempty"`
	CUDAVersion    string `json:"cuda_version,omitempty"`
}

// HeadroomBudget records the deterministic OS/desktop reserve subtracted from raw VRAM and RAM.
type HeadroomBudget struct {
	OSProfile      string `json:"os_profile"`
	VRAMReserveMiB int    `json:"vram_reserve_mib"`
	RAMReserveMiB  int    `json:"ram_reserve_mib"`
	UsableVRAMMiB  int    `json:"usable_vram_mib"`
	UsableRAMMiB   int    `json:"usable_ram_mib"`
	Rationale      string `json:"rationale"`
}

// SystemCapabilities is the unified host snapshot used by the fit solver, UI, and AI optimization context.
type SystemCapabilities struct {
	OS                      string          `json:"os"`
	Arch                    string          `json:"arch"`
	OSProfile               string          `json:"os_profile"`
	CPULogical              int             `json:"cpu_logical"`
	CPUPhysical             int             `json:"cpu_physical"`
	RecommendedThreads      int             `json:"recommended_threads"`
	RAMTotalMiB             int             `json:"ram_total_mib"`
	RAMUsedMiB              int             `json:"ram_used_mib"`
	RAMBand                 string          `json:"ram_band"` // <=16GB | 32GB | 64GB | 128GB+
	GPUs                    []GPUCapability `json:"gpus"`
	TargetGPU               *GPUCapability  `json:"target_gpu,omitempty"`
	MultiGPUDetected        bool            `json:"multi_gpu_detected"`
	TotalCombinedVRAMMiB    int             `json:"total_combined_vram_mib"`
	UnifiedMemory           bool            `json:"unified_memory"`
	UnifiedPoolMiB          int             `json:"unified_pool_mib"`
	VRAMTier                string          `json:"vram_tier"`
	VRAMTierLabel           string          `json:"vram_tier_label"`
	Headroom                HeadroomBudget  `json:"headroom"`
	RecommendedEngine       string          `json:"recommended_engine"`
	RecommendedEngineReason string          `json:"recommended_engine_reason"`
	EligibleEngines         []string        `json:"eligible_engines"`
	Simulated               bool            `json:"simulated,omitempty"`
	SimulationPreset        string          `json:"simulation_preset,omitempty"`
}

// HardwareOverride lets the UI or tests simulate any hardware tier or OS profile (e.g. headless Linux).
type HardwareOverride struct {
	Preset        string `json:"preset,omitempty"`
	VRAMGiB       int    `json:"vram_gib,omitempty"`
	RAMGiB        int    `json:"ram_gib,omitempty"`
	Vendor        string `json:"vendor,omitempty"`
	Blackwell     *bool  `json:"blackwell,omitempty"`
	UnifiedMemory *bool  `json:"unified_memory,omitempty"`
	OSProfile     string `json:"os_profile,omitempty"`
	PhysicalCores int    `json:"physical_cores,omitempty"`
}

// HardwarePreset describes a named simulation preset for the UI "What-If / Hardware Override" dropdown.
type HardwarePreset struct {
	ID            string `json:"id"`
	Label         string `json:"label"`
	Description   string `json:"description"`
	VRAMGiB       int    `json:"vram_gib"`
	RAMGiB        int    `json:"ram_gib"`
	Vendor        string `json:"vendor"`
	Blackwell     bool   `json:"blackwell"`
	UnifiedMemory bool   `json:"unified_memory"`
	OSProfile     string `json:"os_profile"`
	PhysicalCores int    `json:"physical_cores"`
	GPUName       string `json:"gpu_name"`
}

// ListHardwarePresets returns canonical PC tiers for testing and UI simulation.
func ListHardwarePresets() []HardwarePreset {
	return []HardwarePreset{
		{
			ID:            "win-8gb-16ram",
			Label:         "8 GB VRAM · 16 GB RAM (Floor / Gaming Laptop)",
			Description:   "Entry gaming PC floor (RTX 4060 / 5060 8 GB) on Windows desktop.",
			VRAMGiB:       8,
			RAMGiB:        16,
			Vendor:        "nvidia",
			OSProfile:     OSProfileWindowsDesktop,
			PhysicalCores: 6,
			GPUName:       "Simulated 8 GB GPU",
		},
		{
			ID:            "win-12gb-32ram",
			Label:         "12 GB VRAM · 32 GB RAM (Mainstream Desktop)",
			Description:   "Upper-mainstream Windows gaming PC (RTX 4070 / 5070 12 GB).",
			VRAMGiB:       12,
			RAMGiB:        32,
			Vendor:        "nvidia",
			OSProfile:     OSProfileWindowsDesktop,
			PhysicalCores: 8,
			GPUName:       "Simulated 12 GB GPU",
		},
		{
			ID:            "win-16gb-32ram",
			Label:         "16 GB VRAM · 32 GB RAM (Mid-High Desktop)",
			Description:   "Mid-high gaming PC (RTX 4070 Ti S / 4080 / RX 9070 XT 16 GB).",
			VRAMGiB:       16,
			RAMGiB:        32,
			Vendor:        "nvidia",
			OSProfile:     OSProfileWindowsDesktop,
			PhysicalCores: 8,
			GPUName:       "Simulated 16 GB GPU",
		},
		{
			ID:            "win-16gb-64ram",
			Label:         "16 GB VRAM · 64 GB RAM (High-RAM MoE Box)",
			Description:   "16 GB GPU paired with 64 GB RAM — ideal for Strata tiered MoE offloading.",
			VRAMGiB:       16,
			RAMGiB:        64,
			Vendor:        "nvidia",
			OSProfile:     OSProfileWindowsDesktop,
			PhysicalCores: 12,
			GPUName:       "Simulated 16 GB GPU + 64 GB RAM",
		},
		{
			ID:            "win-24gb-32ram",
			Label:         "24 GB VRAM · 32 GB RAM (Enthusiast 3090/4090)",
			Description:   "24 GB discrete GPU on Windows desktop (RTX 3090 / 4090 / RX 7900 XTX).",
			VRAMGiB:       24,
			RAMGiB:        32,
			Vendor:        "nvidia",
			OSProfile:     OSProfileWindowsDesktop,
			PhysicalCores: 12,
			GPUName:       "Simulated 24 GB GPU",
		},
		{
			ID:            "win-32gb-5090",
			Label:         "32 GB VRAM · 32 GB RAM (RTX 5090 Blackwell)",
			Description:   "NVIDIA RTX 5090 (Blackwell / SM 120) on Windows desktop.",
			VRAMGiB:       32,
			RAMGiB:        32,
			Vendor:        "nvidia",
			Blackwell:     true,
			OSProfile:     OSProfileWindowsDesktop,
			PhysicalCores: 12,
			GPUName:       "NVIDIA GeForce RTX 5090 (Simulated)",
		},
		{
			ID:            "linux-24gb-headless",
			Label:         "24 GB VRAM · 64 GB RAM (Headless Linux Server)",
			Description:   "Dedicated headless Linux host recovering ~1.5–2 GiB Windows desktop VRAM.",
			VRAMGiB:       24,
			RAMGiB:        64,
			Vendor:        "nvidia",
			OSProfile:     OSProfileHeadlessLinux,
			PhysicalCores: 12,
			GPUName:       "Simulated 24 GB GPU (Headless)",
		},
		{
			ID:            "dgx-spark-128gb",
			Label:         "128 GB Unified · DGX Spark / High Shared Pool",
			Description:   "NVIDIA DGX Spark (GB10) or 128 GB+ unified workstation — diverse small-fast + frontier MoE trio.",
			VRAMGiB:       128,
			RAMGiB:        128,
			Vendor:        "nvidia",
			Blackwell:     true,
			UnifiedMemory: true,
			OSProfile:     OSProfileHeadlessLinux,
			PhysicalCores: 16,
			GPUName:       "NVIDIA GB10 DGX Spark (128 GB Unified)",
		},
		{
			ID:            "mac-64gb-unified",
			Label:         "64 GB Unified · Apple Silicon Mac",
			Description:   "Apple Silicon M-series Mac with 64 GB unified memory (Metal).",
			VRAMGiB:       64,
			RAMGiB:        64,
			Vendor:        "apple",
			UnifiedMemory: true,
			OSProfile:     OSProfileMacOSDesktop,
			PhysicalCores: 12,
			GPUName:       "Apple Silicon 64 GB Unified (Metal)",
		},
	}
}

// DetectSystemCapabilities queries live GPU, runtime hardware, and host CPU/RAM telemetry and builds a unified profile.
func DetectSystemCapabilities(ctx context.Context, hw runtimes.HardwareProfile, gpuSnap gpu.Snapshot, sysSnap sysinfo.Snapshot) SystemCapabilities {
	return BuildSystemCapabilities(hw, gpuSnap, sysSnap, "")
}

// BuildSystemCapabilities constructs a classified SystemCapabilities profile from raw probes (pure & unit-testable).
func BuildSystemCapabilities(hw runtimes.HardwareProfile, gpuSnap gpu.Snapshot, sysSnap sysinfo.Snapshot, osProfileOverride string) SystemCapabilities {
	goos := strings.ToLower(strings.TrimSpace(hw.OS))
	if goos == "" {
		goos = runtime.GOOS
	}
	goarch := strings.ToLower(strings.TrimSpace(hw.Arch))
	if goarch == "" {
		goarch = runtime.GOARCH
	}

	osProfile := normalizeOSProfile(osProfileOverride, goos)

	// Fuse live GPU telemetry (which carries VRAM) with HardwareProfile metadata (driver, CUDA, discrete hints).
	metaByName := map[string]runtimes.DetectedGPU{}
	for _, d := range hw.GPUs {
		key := strings.ToLower(strings.TrimSpace(d.Name))
		if key != "" {
			metaByName[key] = d
		}
	}

	var gpus []GPUCapability
	seenKey := map[string]bool{}
	for _, g := range gpuSnap.GPUs {
		name := strings.TrimSpace(g.Name)
		if name == "" {
			continue
		}
		key := strings.ToLower(name)
		vendor := strings.ToLower(strings.TrimSpace(g.Vendor))
		if vendor == "" {
			vendor = inferVendor(name)
		}
		discrete := isDiscreteAdapter(vendor, name, g.UnifiedMemory)
		driver := hw.DriverVersion
		if m, ok := metaByName[key]; ok {
			if m.DriverVersion != "" {
				driver = m.DriverVersion
			}
			discrete = m.Discrete
		}
		unified := g.UnifiedMemory || isUnifiedMemoryGPU(name, vendor)
		blackwell := vendor == "nvidia" && config.IsBlackwellGPUName(name)
		freeMiB := g.MemoryTotalMiB - g.MemoryUsedMiB
		if freeMiB < 0 {
			freeMiB = 0
		}
		cudaVer := ""
		if vendor == "nvidia" {
			cudaVer = hw.CUDAVersion
		}
		gpus = append(gpus, GPUCapability{
			Index:         g.Index,
			Name:          name,
			Vendor:        vendor,
			Discrete:      discrete,
			UnifiedMemory: unified,
			Blackwell:     blackwell,
			TotalVRAMMiB:  g.MemoryTotalMiB,
			UsedVRAMMiB:   g.MemoryUsedMiB,
			FreeVRAMMiB:   freeMiB,
			DriverVersion: driver,
			CUDAVersion:   cudaVer,
		})
		seenKey[key] = true
	}

	// If GPU telemetry found nothing (e.g. unsupported SMI on Linux/macOS), synthesize entries from HardwareProfile.
	if len(gpus) == 0 {
		for idx, d := range hw.GPUs {
			name := strings.TrimSpace(d.Name)
			if name == "" {
				continue
			}
			vendor := strings.ToLower(strings.TrimSpace(d.Vendor))
			unified := vendor == "apple" || isUnifiedMemoryGPU(name, vendor)
			totalMiB := 0
			if unified && sysSnap.MemTotalMiB > 0 {
				totalMiB = int(sysSnap.MemTotalMiB)
			}
			gpus = append(gpus, GPUCapability{
				Index:         idx,
				Name:          name,
				Vendor:        vendor,
				Discrete:      d.Discrete,
				UnifiedMemory: unified,
				Blackwell:     vendor == "nvidia" && config.IsBlackwellGPUName(name),
				TotalVRAMMiB:  totalMiB,
				DriverVersion: d.DriverVersion,
				CUDAVersion:   hw.CUDAVersion,
			})
		}
	}

	caps := SystemCapabilities{
		OS:          goos,
		Arch:        goarch,
		OSProfile:   osProfile,
		CPULogical:  sysSnap.CPUCount,
		CPUPhysical: sysSnap.PhysicalCores,
		RAMTotalMiB: int(sysSnap.MemTotalMiB),
		RAMUsedMiB:  int(sysSnap.MemUsedMiB),
		GPUs:        gpus,
	}
	return finalizeCapabilities(caps)
}

// ApplyOverride applies a preset and/or explicit field overrides on top of detected capabilities.
func ApplyOverride(base SystemCapabilities, ov HardwareOverride) SystemCapabilities {
	out := base
	hasChange := false

	presetName := strings.TrimSpace(ov.Preset)
	if presetName != "" {
		for _, p := range ListHardwarePresets() {
			if strings.EqualFold(p.ID, presetName) {
				out.OSProfile = p.OSProfile
				out.RAMTotalMiB = p.RAMGiB * 1024
				out.RAMUsedMiB = 0
				out.CPUPhysical = p.PhysicalCores
				out.CPULogical = p.PhysicalCores * 2
				out.GPUs = []GPUCapability{{
					Index:         0,
					Name:          p.GPUName,
					Vendor:        p.Vendor,
					Discrete:      !p.UnifiedMemory,
					UnifiedMemory: p.UnifiedMemory,
					Blackwell:     p.Blackwell,
					TotalVRAMMiB:  p.VRAMGiB * 1024,
					FreeVRAMMiB:   p.VRAMGiB * 1024,
				}}
				out.SimulationPreset = p.ID
				hasChange = true
				break
			}
		}
	}

	if strings.TrimSpace(ov.OSProfile) != "" {
		out.OSProfile = normalizeOSProfile(ov.OSProfile, out.OS)
		hasChange = true
	}
	if ov.RAMGiB > 0 {
		out.RAMTotalMiB = ov.RAMGiB * 1024
		out.RAMUsedMiB = 0
		hasChange = true
	}
	if ov.PhysicalCores > 0 {
		out.CPUPhysical = ov.PhysicalCores
		if out.CPULogical < ov.PhysicalCores {
			out.CPULogical = ov.PhysicalCores * 2
		}
		hasChange = true
	}

	if ov.VRAMGiB > 0 || strings.TrimSpace(ov.Vendor) != "" || ov.Blackwell != nil || ov.UnifiedMemory != nil {
		hasChange = true
		var g GPUCapability
		if len(out.GPUs) > 0 {
			if out.TargetGPU != nil {
				g = *out.TargetGPU
			} else {
				g = out.GPUs[0]
			}
		} else {
			g = GPUCapability{Index: 0, Vendor: "nvidia", Discrete: true}
		}
		if ov.VRAMGiB > 0 {
			g.TotalVRAMMiB = ov.VRAMGiB * 1024
			g.UsedVRAMMiB = 0
			g.FreeVRAMMiB = g.TotalVRAMMiB
		}
		if v := strings.ToLower(strings.TrimSpace(ov.Vendor)); v != "" {
			g.Vendor = v
			if v == "cpu" {
				out.GPUs = nil
				out.Simulated = true
				return finalizeCapabilities(out)
			}
			if v == "apple" {
				g.UnifiedMemory = true
			}
		}
		if ov.Blackwell != nil {
			g.Blackwell = *ov.Blackwell
		}
		if ov.UnifiedMemory != nil {
			g.UnifiedMemory = *ov.UnifiedMemory
			g.Discrete = !*ov.UnifiedMemory
		}
		if g.UnifiedMemory && ov.RAMGiB == 0 && ov.VRAMGiB > 0 {
			out.RAMTotalMiB = g.TotalVRAMMiB
		}
		if g.Name == "" || presetName == "" {
			g.Name = fmt.Sprintf("Custom %d GB %s GPU", g.TotalVRAMMiB/1024, strings.ToUpper(g.Vendor))
		}
		out.GPUs = []GPUCapability{g}
	}

	if hasChange {
		out.Simulated = true
	}
	return finalizeCapabilities(out)
}

func finalizeCapabilities(caps SystemCapabilities) SystemCapabilities {
	if caps.CPULogical <= 0 {
		caps.CPULogical = runtime.NumCPU()
	}
	if caps.CPUPhysical <= 0 {
		if caps.CPULogical >= 4 && caps.CPULogical%2 == 0 {
			caps.CPUPhysical = caps.CPULogical / 2
		} else {
			caps.CPUPhysical = caps.CPULogical
		}
	}
	caps.RecommendedThreads = recommendedThreadCount(caps.CPUPhysical)

	// Select the single largest available GPU by VRAM capacity.
	// Multi-GPU setups still target the largest card by default; users can extrapolate multi-GPU examples if desired.
	var discreteCount int
	var combinedVRAM int
	for _, g := range caps.GPUs {
		if g.TotalVRAMMiB > 0 {
			combinedVRAM += g.TotalVRAMMiB
		}
		if g.Discrete || g.TotalVRAMMiB >= 2048 {
			discreteCount++
		}
	}
	caps.TotalCombinedVRAMMiB = combinedVRAM
	caps.MultiGPUDetected = discreteCount > 1

	if len(caps.GPUs) > 0 {
		candidates := make([]GPUCapability, len(caps.GPUs))
		copy(candidates, caps.GPUs)
		sort.SliceStable(candidates, func(i, j int) bool {
			// Primary criterion: largest VRAM capacity wins.
			if candidates[i].TotalVRAMMiB != candidates[j].TotalVRAMMiB {
				return candidates[i].TotalVRAMMiB > candidates[j].TotalVRAMMiB
			}
			// Tie-breakers: discrete > integrated, Blackwell > NVIDIA > Apple > AMD > Intel.
			if candidates[i].Discrete != candidates[j].Discrete {
				return candidates[i].Discrete
			}
			if candidates[i].Blackwell != candidates[j].Blackwell {
				return candidates[i].Blackwell
			}
			return vendorRank(candidates[i].Vendor) > vendorRank(candidates[j].Vendor)
		})
		best := candidates[0]
		caps.TargetGPU = &best
		if best.UnifiedMemory {
			caps.UnifiedMemory = true
			if best.TotalVRAMMiB > 0 {
				caps.UnifiedPoolMiB = best.TotalVRAMMiB
			} else {
				caps.UnifiedPoolMiB = caps.RAMTotalMiB
			}
		}
	}

	caps.RAMBand = classifyRAMBand(caps.RAMTotalMiB)
	caps.Headroom = computeHeadroom(caps)
	caps.VRAMTier, caps.VRAMTierLabel = classifyVRAMTier(caps)
	caps.EligibleEngines, caps.RecommendedEngine, caps.RecommendedEngineReason = recommendEngine(caps)
	return caps
}

func recommendedThreadCount(physicalCores int) int {
	if physicalCores <= 2 {
		return 2
	}
	if physicalCores <= 8 {
		return physicalCores
	}
	if physicalCores <= 16 {
		return physicalCores
	}
	return 16
}

func computeHeadroom(caps SystemCapabilities) HeadroomBudget {
	profile := normalizeOSProfile(caps.OSProfile, caps.OS)
	hb := HeadroomBudget{OSProfile: profile}

	// System RAM reserve: assume Windows 10/11 + desktop + browser dashboard by default.
	switch profile {
	case OSProfileHeadlessLinux:
		hb.RAMReserveMiB = 2048
	default:
		switch {
		case caps.RAMTotalMiB >= 48*1024:
			hb.RAMReserveMiB = 8192
		case caps.RAMTotalMiB >= 24*1024:
			hb.RAMReserveMiB = 6144
		default:
			hb.RAMReserveMiB = 4096
		}
	}

	if caps.RAMTotalMiB > hb.RAMReserveMiB {
		hb.UsableRAMMiB = caps.RAMTotalMiB - hb.RAMReserveMiB
	}

	if caps.TargetGPU == nil || caps.TargetGPU.TotalVRAMMiB <= 0 {
		hb.Rationale = "No GPU VRAM detected; sizing against system RAM after OS reserve."
		return hb
	}

	totalVRAM := caps.TargetGPU.TotalVRAMMiB
	if caps.UnifiedMemory {
		// Unified memory shares one pool with the OS, desktop, and browser.
		switch {
		case profile == OSProfileHeadlessLinux:
			hb.VRAMReserveMiB = 4096
		case totalVRAM >= 96*1024:
			hb.VRAMReserveMiB = 12288
		case totalVRAM >= 48*1024:
			hb.VRAMReserveMiB = 8192
		case totalVRAM >= 24*1024:
			hb.VRAMReserveMiB = 6144
		default:
			hb.VRAMReserveMiB = 4096
		}
	} else {
		switch profile {
		case OSProfileHeadlessLinux:
			hb.VRAMReserveMiB = 512
		default:
			// Windows 10/11 + DWM + browser dashboard default desktop reserve.
			switch {
			case totalVRAM <= 9*1024:
				// 8 GB floor: preserve 1.5 GiB for Windows desktop + browser so 8 GB remains viable.
				hb.VRAMReserveMiB = 1536
			case totalVRAM <= 18*1024:
				hb.VRAMReserveMiB = 2048
			default:
				hb.VRAMReserveMiB = 2560
			}
		}
	}

	if totalVRAM > hb.VRAMReserveMiB {
		hb.UsableVRAMMiB = totalVRAM - hb.VRAMReserveMiB
	}

	if profile == OSProfileHeadlessLinux {
		hb.Rationale = fmt.Sprintf("Headless Linux reserve: %d MiB VRAM / %d MiB RAM kept free for CUDA/driver overhead (recovering ~1.5–2 GiB vs. Windows desktop).", hb.VRAMReserveMiB, hb.RAMReserveMiB)
	} else if caps.UnifiedMemory {
		hb.Rationale = fmt.Sprintf("Unified memory pool: reserving %.1f GiB for OS, desktop, and browser so the shared memory pool does not swap.", float64(hb.VRAMReserveMiB)/1024.0)
	} else {
		hb.Rationale = fmt.Sprintf("Windows/desktop default reserve: %.1f GiB VRAM + %.1f GiB RAM kept free for Windows 10/11, monitor compositor, and browser dashboard. Switch to Headless Linux or a dedicated GPU to reclaim this headroom.", float64(hb.VRAMReserveMiB)/1024.0, float64(hb.RAMReserveMiB)/1024.0)
	}
	return hb
}

func classifyRAMBand(ramMiB int) string {
	gb := float64(ramMiB) / 1024.0
	switch {
	case gb >= 112:
		return "128GB+"
	case gb >= 56:
		return "64GB"
	case gb >= 28:
		return "32GB"
	default:
		return "<=16GB"
	}
}

func classifyVRAMTier(caps SystemCapabilities) (tier, label string) {
	if caps.TargetGPU == nil || caps.TargetGPU.TotalVRAMMiB < 6*1024 {
		return "cpu", "CPU / <8 GB VRAM (Below Floor)"
	}
	gb := float64(caps.TargetGPU.TotalVRAMMiB) / 1024.0
	if caps.UnifiedMemory {
		switch {
		case gb >= 112:
			return "unified-128gb+", "128 GB+ Unified (DGX Spark / Workstation)"
		case gb >= 56:
			return "unified-64gb", "64 GB Unified Memory"
		case gb >= 28:
			return "unified-32gb", "32 GB Unified Memory"
		case gb >= 20:
			return "unified-24gb", "24 GB Unified Memory"
		default:
			return "unified-16gb", "16 GB Unified Memory"
		}
	}
	switch {
	case gb >= 44:
		return "48gb+", "48 GB+ VRAM (Workstation)"
	case gb >= 28:
		return "32gb", "32 GB VRAM (Flagship / RTX 5090)"
	case gb >= 20:
		return "24gb", "24 GB VRAM (Enthusiast)"
	case gb >= 14:
		return "16gb", "16 GB VRAM (Mid-High Gaming PC)"
	case gb >= 10.5:
		return "12gb", "12 GB VRAM (Mainstream Gaming PC)"
	default:
		return "8gb", "8 GB VRAM (Practical Floor)"
	}
}

func recommendEngine(caps SystemCapabilities) (eligible []string, recommended, reason string) {
	eligible = []string{config.EngineLlamaCpp}

	hasGPU := caps.TargetGPU != nil && caps.TargetGPU.TotalVRAMMiB >= 6*1024
	if hasGPU && (caps.TargetGPU.Vendor == "nvidia" || caps.TargetGPU.Vendor == "amd" || caps.TargetGPU.Vendor == "intel" || caps.TargetGPU.Vendor == "apple") {
		eligible = append(eligible, config.EngineStrata)
	}
	if caps.TargetGPU != nil && caps.TargetGPU.Blackwell && !caps.UnifiedMemory {
		eligible = append(eligible, config.EngineBasalt)
	} else if caps.TargetGPU != nil && caps.TargetGPU.Blackwell && caps.UnifiedMemory {
		// DGX Spark (GB10) is Blackwell SM 121; Basalt may be eligible on Linux ARM64 alongside Strata/llama.cpp.
		eligible = append(eligible, config.EngineBasalt)
	}

	if !hasGPU {
		return eligible, config.EngineLlamaCpp, "No discrete GPU (>=6 GB VRAM) detected — llama.cpp offers the broadest CPU/GGUF compatibility."
	}

	target := caps.TargetGPU
	vramGiB := float64(target.TotalVRAMMiB) / 1024.0
	ramGiB := float64(caps.RAMTotalMiB) / 1024.0

	// 1. High unified shared-memory pool (e.g. DGX Spark 128 GB+ / Mac Studio 128 GB+ / Strix Halo 128 GB):
	// Strata + llama.cpp shine with a diverse trio spanning small-fast to frontier DeepSeek/MoE variants.
	if caps.UnifiedMemory && vramGiB >= 96 {
		return eligible, config.EngineStrata, fmt.Sprintf("Large unified memory pool (%.0f GiB) detected — Strata unlocks tiered frontier MoE models (DeepSeek-V4.1-Flash / Qwen Flash-Next) alongside fast Qwen4 daily drivers; llama.cpp is also a strong universal choice.", vramGiB)
	}

	// 2. NVIDIA RTX 50-series / Blackwell discrete GPU (16 GB+ where official .basalt packs fit) -> Basalt!
	if target.Blackwell && !caps.UnifiedMemory && vramGiB >= 14 {
		return eligible, config.EngineBasalt, fmt.Sprintf("NVIDIA Blackwell GPU (%s, %.0f GiB) detected — Basalt delivers native NVFP4/FP8 kernels for top real-world speed and large context windows.", target.Name, vramGiB)
	}

	// 3. Discrete GPU (16-24 GB VRAM) paired with High System RAM (>=48 GB) -> Strata shines on MoE while llama.cpp runs full-VRAM dense models!
	if !caps.UnifiedMemory && vramGiB >= 14 && vramGiB <= 25 && ramGiB >= 48 {
		return eligible, config.EngineStrata, fmt.Sprintf("High system RAM (%.0f GiB) paired with %.0f GiB VRAM — Strata accelerates MoE models via hot-expert VRAM pooling + RAM streaming, while llama.cpp handles full-VRAM dense models (each slot picks its best engine automatically).", ramGiB, vramGiB)
	}

	// 4. Default universal recommendation -> llama.cpp (with Strata competing automatically on MoE slots).
	return eligible, config.EngineLlamaCpp, fmt.Sprintf("Universal GGUF support for %s (%.0f GiB VRAM / %.0f GiB RAM) with predictable Q4_K_XL / IQ4_XS sweet-spot quants; Strata competes automatically where MoE pooling wins.", target.Name, vramGiB, ramGiB)
}

func normalizeOSProfile(raw, goos string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case OSProfileWindowsDesktop, "windows", "desktop":
		return OSProfileWindowsDesktop
	case OSProfileHeadlessLinux, "headless", "linux_headless":
		return OSProfileHeadlessLinux
	case OSProfileLinuxDesktop:
		return OSProfileLinuxDesktop
	case OSProfileMacOSDesktop, "macos", "darwin":
		return OSProfileMacOSDesktop
	default:
		switch goos {
		case "windows":
			return OSProfileWindowsDesktop
		case "darwin":
			return OSProfileMacOSDesktop
		case "linux":
			return OSProfileLinuxDesktop
		default:
			return OSProfileWindowsDesktop
		}
	}
}

func inferVendor(name string) string {
	low := strings.ToLower(name)
	switch {
	case strings.Contains(low, "nvidia") || strings.Contains(low, "geforce") || strings.Contains(low, "rtx ") || strings.Contains(low, "quadro") || strings.Contains(low, "tesla") || strings.Contains(low, "gb10"):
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

func isUnifiedMemoryGPU(name, vendor string) bool {
	if vendor == "apple" {
		return true
	}
	low := strings.ToLower(name)
	for _, marker := range []string{"gb10", "dgx spark", "strix halo", "ryzen ai max", "radeon 8060s", "radeon 8050s"} {
		if strings.Contains(low, marker) {
			return true
		}
	}
	return false
}

func isDiscreteAdapter(vendor, name string, unified bool) bool {
	if unified {
		return false
	}
	low := strings.ToLower(name)
	switch vendor {
	case "nvidia":
		return true
	case "amd":
		if low == "amd radeon(tm) graphics" || low == "amd radeon graphics" {
			return false
		}
		return strings.Contains(low, "rx ") || strings.Contains(low, "radeon pro") || strings.Contains(low, "instinct") || strings.Contains(low, "r9700")
	case "intel":
		return strings.Contains(low, "arc ")
	default:
		return false
	}
}

func vendorRank(vendor string) int {
	switch vendor {
	case "nvidia":
		return 4
	case "apple":
		return 3
	case "amd":
		return 2
	case "intel":
		return 1
	default:
		return 0
	}
}
