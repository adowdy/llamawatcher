package runtimes

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/adowdy/llamawatcher/internal/config"
)

func TestBuildStrataVariantsWindowsCUDA(t *testing.T) {
	assets := []ReleaseAsset{
		{Name: "strata-control-0.1.97-windows-x86_64.zip", URL: "https://example.test/win.zip", Size: 65000000},
		{Name: "strata-control-0.1.97-linux-x86_64.tar.gz", URL: "https://example.test/lin.tar.gz", Size: 97000000},
		{Name: "strata-control-0.1.97-macos-arm64.tar.gz", URL: "https://example.test/mac.tar.gz", Size: 44000000},
		{Name: "strata-engine-0.1.97-windows-x86_64-cuda-cuda13.tar.gz", URL: "https://example.test/eng.tar.gz", Size: 680000000},
	}
	hw := HardwareProfile{
		OS:            "windows",
		Arch:          "amd64",
		PrimaryVendor: "nvidia",
		PrimaryGPU:    "NVIDIA GeForce RTX 5090",
		CUDAVersion:   "13.0",
		CUDAMajor:     13,
		HasBlackwell:  true,
	}
	variants, recID := BuildStrataVariants("v0.2.45", assets, hw)
	if len(variants) != 1 {
		t.Fatalf("got %d variants, want 1", len(variants))
	}
	if recID != "windows-x86_64" || !variants[0].Recommended {
		t.Fatalf("unexpected recommended variant: recID=%q v=%+v", recID, variants[0])
	}
	if variants[0].Engine != config.EngineStrata || variants[0].Backend != "cuda" || variants[0].Label != "Control + CUDA 13 Auto-Engine (Windows x64)" {
		t.Fatalf("unexpected variant metadata: %+v", variants[0])
	}
}

func TestStrataProviderFetchCatalog(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/repos/Niko1221/Strata/releases" {
			http.NotFound(w, r)
			return
		}
		_ = json.NewEncoder(w).Encode([]map[string]any{
			{
				"tag_name":     "v0.2.48",
				"published_at": "2026-12-30T20:15:00Z",
				"html_url":     "https://github.com/Niko1221/Strata/releases/tag/v0.2.48",
				"assets": []map[string]any{
					{
						"name":                 "strata-control-0.1.100-linux-x86_64.tar.gz",
						"browser_download_url": "https://example.test/strata-control-0.1.100-linux-x86_64.tar.gz",
						"size":                 97380995,
					},
				},
			},
			{
				"tag_name":     "v0.2.47",
				"published_at": "2026-12-29T20:15:00Z",
				"html_url":     "https://github.com/Niko1221/Strata/releases/tag/v0.2.47",
				"assets": []map[string]any{
					{
						"name":                 "strata-control-0.1.99-linux-x86_64.tar.gz",
						"browser_download_url": "https://example.test/strata-control-0.1.99-linux-x86_64.tar.gz",
						"size":                 97380000,
					},
				},
			},
			{
				"tag_name":     "v0.2.46",
				"published_at": "2026-12-28T20:15:00Z",
				"html_url":     "https://github.com/Niko1221/Strata/releases/tag/v0.2.46",
				"assets": []map[string]any{
					{
						"name":                 "strata-control-0.1.98-windows-x86_64.zip",
						"browser_download_url": "https://example.test/strata-control-0.1.98-windows-x86_64.zip",
						"size":                 65731370,
					},
					{
						"name":                 "strata-control-0.1.98-linux-x86_64.tar.gz",
						"browser_download_url": "https://example.test/strata-control-0.1.98-linux-x86_64.tar.gz",
						"size":                 97380995,
					},
				},
			},
		})
	}))
	defer srv.Close()

	p := &StrataProvider{APIBaseURL: srv.URL}
	cat, err := p.FetchCatalog(context.Background(), srv.Client(), HardwareProfile{
		OS:            "linux",
		Arch:          "amd64",
		PrimaryVendor: "amd",
		PrimaryGPU:    "AMD Radeon RX 7900 XTX",
	})
	if err != nil {
		t.Fatalf("FetchCatalog: %v", err)
	}
	if cat.Tag != "v0.2.48" || len(cat.Variants) != 3 || cat.RecommendedID != "v0.2.48-linux-x86_64" {
		t.Fatalf("unexpected multi-release catalog: %+v", cat)
	}
	if !cat.Variants[0].Recommended || cat.Variants[1].Recommended || cat.Variants[2].Recommended {
		t.Fatalf("expected only newest variant recommended, got %+v", cat.Variants)
	}
	if cat.Variants[0].Backend != "hip" || cat.Variants[1].ID != "v0.2.47-linux-x86_64" || cat.Variants[2].ID != "v0.2.46-linux-x86_64" {
		t.Fatalf("unexpected variant IDs/backends: %+v", cat.Variants)
	}
}
