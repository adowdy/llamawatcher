package runtimes

import (
	"bytes"
	"context"
	"os/exec"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
)

var cudaVersionRe = regexp.MustCompile(`CUDA(?:\s+UMD)?\s+Version:\s*(\d+)(?:\.(\d+))?`)

// ParseCUDAVersion extracts major.minor CUDA version strings from nvidia-smi header output.
func ParseCUDAVersion(text string) (string, int, int) {
	m := cudaVersionRe.FindStringSubmatch(text)
	if len(m) < 2 {
		return "", 0, 0
	}
	maj, err := strconv.Atoi(m[1])
	if err != nil {
		return "", 0, 0
	}
	min := 0
	if len(m) >= 3 && m[2] != "" {
		min, _ = strconv.Atoi(m[2])
		return fmtVersion(maj, min), maj, min
	}
	return strconv.Itoa(maj), maj, 0
}

func fmtVersion(maj, min int) string {
	return strconv.Itoa(maj) + "." + strconv.Itoa(min)
}

// DetectHardware probes the host OS, architecture, GPUs, and NVIDIA driver/CUDA version.
func DetectHardware(ctx context.Context) HardwareProfile {
	nvidiaGPUs, cudaVer := probeNvidiaSMI(ctx)
	osGPUs := probePlatformGPUs(ctx)
	return ClassifyHardware(runtime.GOOS, runtime.GOARCH, nvidiaGPUs, cudaVer, osGPUs)
}

func probeNvidiaSMI(ctx context.Context) ([]DetectedGPU, string) {
	qCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()

	cmd := exec.CommandContext(
		qCtx,
		"nvidia-smi",
		"--query-gpu=name,driver_version",
		"--format=csv,noheader",
	)
	hideWindow(cmd)
	var out bytes.Buffer
	cmd.Stdout = &out
	if err := cmd.Run(); err != nil {
		return nil, ""
	}

	var gpus []DetectedGPU
	for _, rawLine := range strings.Split(strings.ReplaceAll(out.String(), "\r\n", "\n"), "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}
		parts := strings.Split(line, ",")
		name := strings.TrimSpace(parts[0])
		if name == "" {
			continue
		}
		driver := ""
		if len(parts) > 1 {
			driver = strings.TrimSpace(parts[1])
		}
		gpus = append(gpus, DetectedGPU{
			Name:          name,
			Vendor:        "nvidia",
			Discrete:      true,
			DriverVersion: driver,
		})
	}

	// Capture CUDA Version / CUDA UMD Version from default nvidia-smi banner.
	bCtx, bCancel := context.WithTimeout(ctx, 2*time.Second)
	defer bCancel()
	bannerCmd := exec.CommandContext(bCtx, "nvidia-smi")
	hideWindow(bannerCmd)
	var bannerOut bytes.Buffer
	bannerCmd.Stdout = &bannerOut
	cudaVer := ""
	if bannerCmd.Run() == nil {
		cudaVer, _, _ = ParseCUDAVersion(bannerOut.String())
	}
	return gpus, cudaVer
}

// ClassifyHardware fuses nvidia-smi and OS GPU probes into a prioritized HardwareProfile.
func ClassifyHardware(goos, goarch string, nvidiaGPUs []DetectedGPU, cudaVer string, osGPUs []DetectedGPU) HardwareProfile {
	hw := HardwareProfile{
		OS:            goos,
		Arch:          goarch,
		PrimaryVendor: "cpu",
		PrimaryGPU:    "CPU only",
	}

	seen := map[string]bool{}
	addGPU := func(g DetectedGPU) {
		key := strings.ToLower(strings.TrimSpace(g.Name))
		if key == "" || seen[key] {
			return
		}
		seen[key] = true
		if g.Vendor == "" {
			g.Vendor = detectVendorFromStrings(g.Name, "")
		}
		hw.GPUs = append(hw.GPUs, g)
	}

	// Prefer nvidia-smi ordering first since it accurately lists discrete NVIDIA adapters.
	for _, g := range nvidiaGPUs {
		if g.DriverVersion != "" && hw.DriverVersion == "" {
			hw.DriverVersion = g.DriverVersion
		}
		if config.IsBlackwellGPUName(g.Name) {
			hw.HasBlackwell = true
		}
		addGPU(g)
	}
	for _, g := range osGPUs {
		if g.Vendor == "nvidia" && config.IsBlackwellGPUName(g.Name) {
			hw.HasBlackwell = true
		}
		addGPU(g)
	}

	if cudaVer != "" {
		verStr, maj, min := ParseCUDAVersion("CUDA Version: " + cudaVer)
		if verStr != "" {
			hw.CUDAVersion = verStr
			hw.CUDAMajor = maj
			hw.CUDAMinor = min
		}
	}

	// Select primary GPU prioritizing discrete NVIDIA > Apple Silicon > discrete AMD > discrete Intel > integrated.
	for _, g := range hw.GPUs {
		if g.Vendor == "nvidia" && g.Discrete {
			hw.PrimaryVendor = "nvidia"
			hw.PrimaryGPU = g.Name
			if hw.DriverVersion == "" {
				hw.DriverVersion = g.DriverVersion
			}
			return hw
		}
	}
	for _, g := range hw.GPUs {
		if g.Vendor == "nvidia" {
			hw.PrimaryVendor = "nvidia"
			hw.PrimaryGPU = g.Name
			return hw
		}
	}
	if goos == "darwin" && goarch == "arm64" {
		hw.PrimaryVendor = "apple"
		hw.PrimaryGPU = "Apple Silicon (Metal)"
		return hw
	}
	for _, g := range hw.GPUs {
		if g.Vendor == "amd" && g.Discrete {
			hw.PrimaryVendor = "amd"
			hw.PrimaryGPU = g.Name
			return hw
		}
	}
	for _, g := range hw.GPUs {
		if g.Vendor == "intel" && g.Discrete {
			hw.PrimaryVendor = "intel"
			hw.PrimaryGPU = g.Name
			return hw
		}
	}
	for _, g := range hw.GPUs {
		if g.Vendor == "amd" || g.Vendor == "intel" {
			hw.PrimaryVendor = g.Vendor
			hw.PrimaryGPU = g.Name
			return hw
		}
	}
	return hw
}

func detectVendorFromStrings(name, compat string) string {
	low := strings.ToLower(name + " " + compat)
	switch {
	case strings.Contains(low, "nvidia") || strings.Contains(low, "geforce") || strings.Contains(low, "quadro") || strings.Contains(low, "tesla"):
		return "nvidia"
	case strings.Contains(low, "amd") || strings.Contains(low, "radeon") || strings.Contains(low, "advanced micro devices"):
		return "amd"
	case strings.Contains(low, "intel") || strings.Contains(low, "arc ") || strings.Contains(low, "uhd graphics") || strings.Contains(low, "iris"):
		return "intel"
	case strings.Contains(low, "apple"):
		return "apple"
	default:
		return "unknown"
	}
}

func isDiscreteGPU(vendor, name string) bool {
	low := strings.ToLower(name)
	switch vendor {
	case "nvidia":
		return true
	case "amd":
		// Integrated Ryzen APUs usually report simply "AMD Radeon(TM) Graphics" or "Radeon Vega ... Graphics".
		if low == "amd radeon(tm) graphics" || low == "amd radeon graphics" {
			return false
		}
		return strings.Contains(low, "rx ") || strings.Contains(low, "radeon pro") || strings.Contains(low, "instinct") || strings.Contains(low, "firepro") || strings.Contains(low, "radeon vii")
	case "intel":
		return strings.Contains(low, "arc ")
	case "apple":
		return true
	default:
		return false
	}
}
