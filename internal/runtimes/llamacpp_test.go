package runtimes

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func sampleB13355Assets() []ReleaseAsset {
	names := []struct {
		name string
		size int64
	}{
		{"cudart-llama-bin-win-cuda-12.4-x64.zip", 50_000_000},
		{"cudart-llama-bin-win-cuda-13.5-x64.zip", 55_000_000},
		{"cudart-llama-bin-win-cuda-13.5-arm64.zip", 52_000_000},
		{"llama-b13355-bin-win-cpu-x64.zip", 25_000_000},
		{"llama-b13355-bin-win-cuda-12.4-x64.zip", 140_000_000},
		{"llama-b13355-bin-win-cuda-13.5-x64.zip", 150_000_000},
		{"llama-b13355-bin-win-vulkan-x64.zip", 60_000_000},
		{"llama-b13355-bin-win-rocm-10.0-x64.zip", 70_000_000},
		{"llama-b13355-bin-win-sycl-x64.zip", 65_000_000},
		{"llama-b13355-bin-win-openvino-2026.5.1-x64.zip", 66_000_000},
		{"cudart-llama-b13355-bin-ubuntu-cuda-12.8-x64.tar.gz", 40_000_000},
		{"cudart-llama-b13355-bin-ubuntu-cuda-13.5-x64.tar.gz", 45_000_000},
		{"llama-b13355-bin-ubuntu-cuda-12.8-x64.tar.gz", 120_000_000},
		{"llama-b13355-bin-ubuntu-cuda-13.5-x64.tar.gz", 130_000_000},
		{"llama-b13355-bin-ubuntu-vulkan-x64.tar.gz", 55_000_000},
		{"llama-b13355-bin-ubuntu-x64.tar.gz", 22_000_000},
		{"llama-b13355-bin-macos-arm64.tar.gz", 30_000_000},
		{"llama-b13355-ui.tar.gz", 5_000_000},
		{"llama-b13355-xcframework.zip", 90_000_000},
	}
	assets := make([]ReleaseAsset, 0, len(names))
	for _, n := range names {
		assets = append(assets, ReleaseAsset{
			Name: n.name,
			URL:  "https://example.invalid/" + n.name,
			Size: n.size,
		})
	}
	return assets
}

func TestBuildLlamaCppVariantsWindowsNvidiaCUDA134Selects124WithCudart(t *testing.T) {
	hw := HardwareProfile{
		OS:            "windows",
		Arch:          "amd64",
		PrimaryVendor: "nvidia",
		PrimaryGPU:    "NVIDIA GeForce RTX 5090",
		CUDAVersion:   "13.4",
		CUDAMajor:     13,
		CUDAMinor:     4,
	}

	variants, recID := BuildLlamaCppVariants("b13355", sampleB13355Assets(), hw)
	if recID != "win-cuda-12.4-x64" {
		t.Fatalf("expected recommended win-cuda-12.4-x64 for driver CUDA 13.4 (skipping 13.5), got %q", recID)
	}

	var rec *RuntimeVariant
	var cuda135 *RuntimeVariant
	for i := range variants {
		if variants[i].ID == recID {
			rec = &variants[i]
		}
		if variants[i].ID == "win-cuda-13.5-x64" {
			cuda135 = &variants[i]
		}
	}
	if rec == nil || !rec.Recommended {
		t.Fatalf("missing recommended variant in %+v", variants)
	}
	if len(rec.CompanionAssets) != 1 || rec.CompanionAssets[0].Name != "cudart-llama-bin-win-cuda-12.4-x64.zip" {
		t.Fatalf("expected cudart-llama-bin-win-cuda-12.4-x64.zip companion, got %+v", rec.CompanionAssets)
	}
	if rec.TotalSize != 190_000_000 {
		t.Fatalf("expected combined size 190000000, got %d", rec.TotalSize)
	}
	if cuda135 == nil || !strings.Contains(cuda135.RecommendReason, "Requires CUDA 13.5 driver") {
		t.Fatalf("expected warning note on cuda 13.5 variant, got %+v", cuda135)
	}
}

func TestBuildLlamaCppVariantsLinuxAndMacOSAndAMD(t *testing.T) {
	linuxAMD := HardwareProfile{OS: "linux", Arch: "amd64", PrimaryVendor: "amd", PrimaryGPU: "AMD Radeon RX 7900 XTX"}
	_, recLinux := BuildLlamaCppVariants("b13355", sampleB13355Assets(), linuxAMD)
	if recLinux != "ubuntu-vulkan-x64" {
		t.Fatalf("expected ubuntu-vulkan-x64 for Linux AMD, got %q", recLinux)
	}

	mac := HardwareProfile{OS: "darwin", Arch: "arm64", PrimaryVendor: "apple", PrimaryGPU: "Apple Silicon (Metal)"}
	_, recMac := BuildLlamaCppVariants("b13355", sampleB13355Assets(), mac)
	if recMac != "macos-arm64" {
		t.Fatalf("expected macos-arm64, got %q", recMac)
	}

	winCPU := HardwareProfile{OS: "windows", Arch: "amd64", PrimaryVendor: "cpu", PrimaryGPU: "CPU only"}
	_, recCPU := BuildLlamaCppVariants("b13355", sampleB13355Assets(), winCPU)
	if recCPU != "win-cpu-x64" {
		t.Fatalf("expected win-cpu-x64, got %q", recCPU)
	}
}

func TestLlamaCppProviderSkipsMetaTagReleaseAndPicksBinaryRelease(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/repos/ggml-org/llama.cpp/releases" {
			http.NotFound(w, r)
			return
		}
		_ = json.NewEncoder(w).Encode([]map[string]any{
			{
				"tag_name": "v1.1.1",
				"draft":    false,
				"assets": []map[string]any{
					{"name": "nightly-tag.txt", "browser_download_url": "https://example.invalid/nightly.txt", "size": 7},
				},
			},
			{
				"tag_name":   "b13355",
				"prerelease": true,
				"draft":      false,
				"assets": []map[string]any{
					{"name": "llama-b13355-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example.invalid/llama.zip", "size": 100},
					{"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example.invalid/cudart.zip", "size": 50},
				},
			},
		})
	}))
	defer srv.Close()

	prov := &LlamaCppProvider{APIBaseURL: srv.URL}
	cat, err := prov.FetchCatalog(context.Background(), srv.Client(), HardwareProfile{
		OS: "windows", Arch: "amd64", PrimaryVendor: "nvidia", PrimaryGPU: "RTX 5090", CUDAMajor: 13, CUDAMinor: 4, CUDAVersion: "13.4",
	})
	if err != nil {
		t.Fatalf("FetchCatalog: %v", err)
	}
	if cat.Tag != "b13355" || cat.RecommendedID != "win-cuda-12.4-x64" {
		t.Fatalf("unexpected catalog: %+v", cat)
	}
}
