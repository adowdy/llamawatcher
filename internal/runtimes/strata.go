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

	var newest *githubRelease
	var variants []RuntimeVariant
	const maxReleases = 3
	matchedReleases := 0

	for i := range releases {
		rel := &releases[i]
		if rel.Draft || len(rel.Assets) == 0 {
			continue
		}
		assets := make([]ReleaseAsset, 0, len(rel.Assets))
		hasControl := false
		for _, a := range rel.Assets {
			low := strings.ToLower(a.Name)
			if strings.HasPrefix(low, "strata-control-") && (strings.HasSuffix(low, ".zip") || strings.HasSuffix(low, ".tar.gz")) {
				hasControl = true
			}
			assets = append(assets, ReleaseAsset{
				Name: a.Name,
				URL:  a.BrowserDownloadURL,
				Size: a.Size,
			})
		}
		if !hasControl {
			continue
		}
		relVars, _ := BuildStrataVariants(rel.TagName, assets, hw)
		if len(relVars) == 0 {
			continue
		}
		if newest == nil {
			newest = rel
		}
		for _, v := range relVars {
			v.ID = rel.TagName + "-" + v.ID
			v.Recommended = matchedReleases == 0 && v.Recommended
			variants = append(variants, v)
		}
		matchedReleases++
		if matchedReleases >= maxReleases {
			break
		}
	}
	if newest == nil {
		return nil, fmt.Errorf("no Strata control release found in latest %d releases", len(releases))
	}

	recID := ""
	if len(variants) > 0 {
		recID = variants[0].ID
	}
	return &ReleaseCatalog{
		Engine:        config.EngineStrata,
		Repo:          strataRepo,
		Tag:           newest.TagName,
		PublishedAt:   newest.PublishedAt,
		ReleaseURL:    newest.HTMLURL,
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
		backendLabel := strings.ToUpper(backend)
		cudaVer := ""
		if hw.PrimaryVendor == "nvidia" {
			cudaVer = hw.CUDAVersion
			if hw.CUDAMajor > 0 {
				backendLabel = fmt.Sprintf("CUDA %d", hw.CUDAMajor)
			}
		}
		platformPretty := strataPlatformPretty(platformTok)
		label := fmt.Sprintf("Control + %s Auto-Engine (%s)", backendLabel, platformPretty)
		installDir := sanitizeInstallDirName("strata-" + tag + "-" + platformTok)
		variants = append(variants, RuntimeVariant{
			ID:              platformTok,
			Engine:          config.EngineStrata,
			Tag:             tag,
			Label:           label,
			Backend:         backend,
			CUDAVersion:     cudaVer,
			Recommended:     true,
			RecommendReason: reason,
			InstallDirName:  installDir,
			PrimaryAsset:    a,
			TotalSize:       a.Size,
		})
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

func strataPlatformPretty(platformTok string) string {
	switch platformTok {
	case "windows-x86_64":
		return "Windows x64"
	case "linux-x86_64":
		return "Linux x64"
	case "linux-aarch64":
		return "Linux ARM64"
	case "macos-arm64":
		return "macOS ARM64"
	default:
		return platformTok
	}
}
