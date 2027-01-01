package runtimes

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/adowdy/llamawatcher/internal/config"
)

func sampleBasaltAssets() []ReleaseAsset {
	items := []struct {
		name string
		size int64
	}{
		{"basalt-v0.8.0-windows-x64.zip", 91_500_000},
		{"basalt-v0.8.0-windows-arm64.zip", 90_900_000},
		{"basalt-v0.8.0-linux-x64.tar.gz", 95_800_000},
		{"basalt-v0.8.0-linux-arm64.tar.gz", 93_400_000},
		{"release.json", 4096},
		{"release.json.minisig", 256},
	}
	out := make([]ReleaseAsset, 0, len(items))
	for _, it := range items {
		out = append(out, ReleaseAsset{
			Name: it.name,
			URL:  "https://example.invalid/" + it.name,
			Size: it.size,
		})
	}
	return out
}

func TestBuildBasaltVariantsPlatformAndBlackwell(t *testing.T) {
	winBlackwell := HardwareProfile{
		OS:            "windows",
		Arch:          "amd64",
		PrimaryVendor: "nvidia",
		PrimaryGPU:    "NVIDIA GeForce RTX 5090",
		HasBlackwell:  true,
	}
	variants, recID := BuildBasaltVariants("v0.8.0", sampleBasaltAssets(), winBlackwell)
	if recID != "windows-x64" || len(variants) != 1 {
		t.Fatalf("expected 1 variant (windows-x64), got recID=%q variants=%+v", recID, variants)
	}
	if variants[0].Engine != config.EngineBasalt || variants[0].Backend != "blackwell" {
		t.Fatalf("unexpected variant metadata: %+v", variants[0])
	}
	if variants[0].InstallDirName != "basalt-v0.8.0-windows-x64" {
		t.Fatalf("unexpected InstallDirName: %q", variants[0].InstallDirName)
	}
	if !strings.Contains(variants[0].RecommendReason, "Matched NVIDIA Blackwell GPU") {
		t.Fatalf("expected Blackwell match message, got %q", variants[0].RecommendReason)
	}

	linuxNonBlackwell := HardwareProfile{
		OS:            "linux",
		Arch:          "amd64",
		PrimaryVendor: "nvidia",
		PrimaryGPU:    "NVIDIA GeForce RTX 4090",
		HasBlackwell:  false,
	}
	variantsLinux, recLinux := BuildBasaltVariants("v0.8.0", sampleBasaltAssets(), linuxNonBlackwell)
	if recLinux != "linux-x64" || len(variantsLinux) != 1 {
		t.Fatalf("expected linux-x64, got rec=%q variants=%+v", recLinux, variantsLinux)
	}
	if !strings.Contains(variantsLinux[0].RecommendReason, "requires an NVIDIA Blackwell") {
		t.Fatalf("expected Blackwell requirement warning, got %q", variantsLinux[0].RecommendReason)
	}

	macVars, recMac := BuildBasaltVariants("v0.8.0", sampleBasaltAssets(), HardwareProfile{OS: "darwin", Arch: "arm64"})
	if recMac != "" || len(macVars) != 0 {
		t.Fatalf("expected no macOS Basalt variants, got %+v", macVars)
	}
}

func TestBasaltProviderFetchCatalog(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/repos/jesdga95/basalt/releases" {
			http.NotFound(w, r)
			return
		}
		_ = json.NewEncoder(w).Encode([]map[string]any{
			{
				"tag_name": "v0.9.0-draft",
				"draft":    true,
				"assets":   []map[string]any{},
			},
			{
				"tag_name":     "v0.12.0",
				"draft":        false,
				"published_at": "2026-12-20T17:17:53Z",
				"html_url":     "https://github.com/jesdga95/basalt/releases/tag/v0.12.0",
				"assets": []map[string]any{
					{"name": "basalt-v0.12.0-windows-x64.zip", "browser_download_url": "https://example.invalid/win12.zip", "size": 91_500_000},
				},
			},
			{
				"tag_name":     "v0.8.0",
				"draft":        false,
				"published_at": "2026-12-15T17:17:53Z",
				"html_url":     "https://github.com/jesdga95/basalt/releases/tag/v0.8.0",
				"assets": []map[string]any{
					{"name": "basalt-v0.8.0-windows-x64.zip", "browser_download_url": "https://example.invalid/win.zip", "size": 91_500_000},
					{"name": "basalt-v0.8.0-linux-x64.tar.gz", "browser_download_url": "https://example.invalid/linux.tar.gz", "size": 95_800_000},
				},
			},
		})
	}))
	defer srv.Close()

	prov := &BasaltProvider{APIBaseURL: srv.URL}
	cat, err := prov.FetchCatalog(context.Background(), srv.Client(), HardwareProfile{
		OS:           "windows",
		Arch:         "amd64",
		PrimaryGPU:   "NVIDIA GeForce RTX 5090",
		HasBlackwell: true,
	})
	if err != nil {
		t.Fatalf("FetchCatalog: %v", err)
	}
	if cat.Engine != config.EngineBasalt || cat.Repo != basaltRepo || cat.Tag != "v0.12.0" || cat.RecommendedID != "v0.12.0-windows-x64" || len(cat.Variants) != 2 {
		t.Fatalf("unexpected catalog: %+v", cat)
	}
	if !cat.Variants[0].Recommended || cat.Variants[1].Recommended || cat.Variants[1].ID != "v0.8.0-windows-x64" {
		t.Fatalf("expected newest variant recommended and older variant present, got %+v", cat.Variants)
	}
}
