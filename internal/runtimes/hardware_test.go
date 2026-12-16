package runtimes

import "testing"

func TestParseCUDAVersion(t *testing.T) {
	cases := []struct {
		in      string
		wantStr string
		wantMaj int
		wantMin int
	}{
		{"| NVIDIA-SMI 617.14   KMD Version: 617.14   CUDA UMD Version: 13.4 |", "13.4", 13, 4},
		{"| NVIDIA-SMI 560.94   Driver Version: 560.94   CUDA Version: 12.6 |", "12.6", 12, 6},
		{"CUDA Version: 13", "13", 13, 0},
		{"no cuda here", "", 0, 0},
	}
	for _, tc := range cases {
		gotStr, gotMaj, gotMin := ParseCUDAVersion(tc.in)
		if gotStr != tc.wantStr || gotMaj != tc.wantMaj || gotMin != tc.wantMin {
			t.Errorf("ParseCUDAVersion(%q) = (%q, %d, %d), want (%q, %d, %d)",
				tc.in, gotStr, gotMaj, gotMin, tc.wantStr, tc.wantMaj, tc.wantMin)
		}
	}
}

func TestClassifyHardwarePrioritizesDiscreteNvidiaOverIntegratedAMD(t *testing.T) {
	nvidia := []DetectedGPU{
		{Name: "NVIDIA GeForce RTX 5090", Vendor: "nvidia", Discrete: true, DriverVersion: "617.14"},
		{Name: "NVIDIA GeForce RTX 4070 Ti SUPER", Vendor: "nvidia", Discrete: true, DriverVersion: "617.14"},
	}
	osGPUs := []DetectedGPU{
		{Name: "AMD Radeon(TM) Graphics", Vendor: "amd", Discrete: false, DriverVersion: "32.0.21030.2001"},
		{Name: "NVIDIA GeForce RTX 5090", Vendor: "nvidia", Discrete: true, DriverVersion: "32.0.16.1714"},
	}

	hw := ClassifyHardware("windows", "amd64", nvidia, "13.4", osGPUs)
	if hw.PrimaryVendor != "nvidia" {
		t.Fatalf("expected PrimaryVendor=nvidia, got %q", hw.PrimaryVendor)
	}
	if hw.PrimaryGPU != "NVIDIA GeForce RTX 5090" {
		t.Fatalf("expected PrimaryGPU=RTX 5090, got %q", hw.PrimaryGPU)
	}
	if !hw.HasBlackwell {
		t.Fatal("expected HasBlackwell=true for RTX 5090")
	}
	if hw.CUDAVersion != "13.4" || hw.CUDAMajor != 13 || hw.CUDAMinor != 4 {
		t.Fatalf("unexpected CUDA version fields: %+v", hw)
	}
	if len(hw.GPUs) != 3 {
		t.Fatalf("expected deduplicated 3 GPUs, got %d (%+v)", len(hw.GPUs), hw.GPUs)
	}
}

func TestClassifyHardwareAppleAMDIntelCPU(t *testing.T) {
	mac := ClassifyHardware("darwin", "arm64", nil, "", nil)
	if mac.PrimaryVendor != "apple" {
		t.Fatalf("expected apple on darwin/arm64, got %+v", mac)
	}

	amd := ClassifyHardware("linux", "amd64", nil, "", []DetectedGPU{
		{Name: "AMD Radeon RX 7900 XTX", Vendor: "amd", Discrete: true},
	})
	if amd.PrimaryVendor != "amd" {
		t.Fatalf("expected amd, got %+v", amd)
	}

	intel := ClassifyHardware("windows", "amd64", nil, "", []DetectedGPU{
		{Name: "Intel(R) Arc(TM) A770 Graphics", Vendor: "intel", Discrete: true},
	})
	if intel.PrimaryVendor != "intel" {
		t.Fatalf("expected intel, got %+v", intel)
	}

	cpuOnly := ClassifyHardware("linux", "amd64", nil, "", nil)
	if cpuOnly.PrimaryVendor != "cpu" {
		t.Fatalf("expected cpu fallback, got %+v", cpuOnly)
	}
}
