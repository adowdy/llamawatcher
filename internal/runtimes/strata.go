package runtimes

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
)

const strataRepo = "Niko1221/Strata"

// StrataProvider queries Niko1221/Strata GitHub releases and selects host-matched strata-control bundles.
// Native per-architecture GPU shape engines (CUDA 12/13, HIP, SYCL, Metal) are fetched/verified by Strata's
// signed feed on first launch for each model family.
type StrataProvider struct {
	APIBaseURL string
}

func NewStrataProvider() *StrataProvider {
	return &StrataProvider{APIBaseURL: defaultGitHubAPIBase}
}

func (p *StrataProvider) EngineID() string {
	return config.EngineStrata
}

func (p *StrataProvider) FetchCatalog(ctx context.Context, client *http.Client, hw HardwareProfile) (*ReleaseCatalog, error) {
	base := strings.TrimRight(strings.TrimSpace(p.APIBaseURL), "/")
	if base == "" {
		base = defaultGitHubAPIBase
	}
	url := base + "/repos/" + strataRepo + "/releases?per_page=10"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "LlamaWatcher")
	req.Header.Set("Accept", "application/vnd.github+json")
	if tok := firstEnv("GITHUB_TOKEN", "GH_TOKEN"); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}

	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("fetch strata releases: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("github strata releases API returned HTTP %d", resp.StatusCode)
	}

	var releases []githubRelease
	if err := json.NewDecoder(resp.Body).Decode(&releases); err != nil {
		return nil, fmt.Errorf("decode github strata releases: %w", err)
	}

	var chosen *githubRelease
	for i := range releases {
		rel := &releases[i]
		if rel.Draft || len(rel.Assets) == 0 {
			continue
		}
		hasControl := false
		for _, a := range rel.Assets {
			low := strings.ToLower(a.Name)
			if strings.HasPrefix(low, "strata-control-") && (strings.HasSuffix(low, ".zip") || strings.HasSuffix(low, ".tar.gz")) {
				hasControl = true
				break
			}
		}
		if hasControl {
			chosen = rel
			break
		}
	}
	if chosen == nil {
		return nil, fmt.Errorf("no Strata control release found in latest %d releases", len(releases))
	}

	assets := make([]ReleaseAsset, 0, len(chosen.Assets))
	for _, a := range chosen.Assets {
		assets = append(assets, ReleaseAsset{
			Name: a.Name,
			URL:  a.BrowserDownloadURL,
			Size: a.Size,
		})
	}

	variants, recID := BuildStrataVariants(chosen.TagName, assets, hw)
	return &ReleaseCatalog{
		Engine:        config.EngineStrata,
		Repo:          strataRepo,
		Tag:           chosen.TagName,
		PublishedAt:   chosen.PublishedAt,
		ReleaseURL:    chosen.HTMLURL,
		Hardware:      hw,
		Variants:      variants,
		RecommendedID: recID,
		FetchedAt:     time.Now(),
	}, nil
}

func strataPlatformToken(goos, goarch string) (platformTok, ext string) {
	switch goos {
	case "windows":
		if goarch == "amd64" {
			return "windows-x86_64", ".zip"
		}
	case "linux":
		switch goarch {
		case "amd64":
			return "linux-x86_64", ".tar.gz"
		case "arm64":
			return "linux-aarch64", ".tar.gz"
		}
	case "darwin":
		if goarch == "arm64" {
			return "macos-arm64", ".tar.gz"
		}
	}
	return "", ""
}

func strataBackendLabel(hw HardwareProfile) (backend, note string) {
	switch hw.PrimaryVendor {
	case "nvidia":
		if hw.CUDAMajor >= 13 {
			return "cuda", fmt.Sprintf("Matched NVIDIA %s (CUDA %s); auto-fetches signed CUDA 13 MoE shape engines on first model launch", hw.PrimaryGPU, hw.CUDAVersion)
		}
		return "cuda", fmt.Sprintf("Matched NVIDIA %s; auto-fetches signed CUDA MoE shape engines on first model launch", hw.PrimaryGPU)
	case "amd":
		return "hip", fmt.Sprintf("Matched AMD %s; auto-fetches signed HIP/ROCm MoE shape engines on first model launch", hw.PrimaryGPU)
	case "intel":
		return "sycl", fmt.Sprintf("Matched Intel %s; auto-fetches signed SYCL MoE shape engines on first model launch", hw.PrimaryGPU)
	case "apple":
		return "metal", "Matched Apple Silicon; auto-fetches signed Metal MoE shape engines on first model launch"
	default:
		return "auto", "Official Strata Control bundle (bundles private Python + CLI; fetches hardware-matched GPU shape engine on first launch)"
	}
}

// BuildStrataVariants filters strata-control archives matching the host OS/arch.
func BuildStrataVariants(tag string, assets []ReleaseAsset, hw HardwareProfile) ([]RuntimeVariant, string) {
	platformTok, ext := strataPlatformToken(hw.OS, hw.Arch)
	if platformTok == "" {
		return nil, ""
	}
	wantSuffix := "-" + platformTok + ext
	backend, reason := strataBackendLabel(hw)

	var variants []RuntimeVariant
	for _, a := range assets {
		low := strings.ToLower(a.Name)
		if !strings.HasPrefix(low, "strata-control-") || !strings.HasSuffix(low, wantSuffix) {
			continue
		}
		core := strings.TrimSuffix(a.Name, ext)
		label := fmt.Sprintf("Strata Control (%s · %s)", platformTok, strings.ToUpper(backend))
		installDir := sanitizeInstallDirName("strata-" + tag + "-" + platformTok)
		variants = append(variants, RuntimeVariant{
			ID:              platformTok,
			Engine:          config.EngineStrata,
			Tag:             tag,
			Label:           label,
			Backend:         backend,
			CUDAVersion:     hw.CUDAVersion,
			Recommended:     true,
			RecommendReason: reason,
			InstallDirName:  installDir,
			PrimaryAsset:    a,
			TotalSize:       a.Size,
		})
		_ = core
	}

	sort.SliceStable(variants, func(i, j int) bool {
		return variants[i].ID < variants[j].ID
	})
	recID := ""
	if len(variants) > 0 {
		recID = variants[0].ID
		for i := 1; i < len(variants); i++ {
			variants[i].Recommended = false
		}
	}
	return variants, recID
}
