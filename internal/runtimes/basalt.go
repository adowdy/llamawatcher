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

const basaltRepo = "jesdga95/basalt"

// BasaltProvider queries jesdga95/basalt GitHub releases and selects host-matched prebuilt runtimes.
type BasaltProvider struct {
	APIBaseURL string
}

func NewBasaltProvider() *BasaltProvider {
	return &BasaltProvider{APIBaseURL: defaultGitHubAPIBase}
}

func (p *BasaltProvider) EngineID() string {
	return config.EngineBasalt
}

func (p *BasaltProvider) FetchCatalog(ctx context.Context, client *http.Client, hw HardwareProfile) (*ReleaseCatalog, error) {
	base := strings.TrimRight(strings.TrimSpace(p.APIBaseURL), "/")
	if base == "" {
		base = defaultGitHubAPIBase
	}
	url := base + "/repos/" + basaltRepo + "/releases?per_page=10"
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
		return nil, fmt.Errorf("fetch basalt releases: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("github basalt releases API returned HTTP %d", resp.StatusCode)
	}

	var releases []githubRelease
	if err := json.NewDecoder(resp.Body).Decode(&releases); err != nil {
		return nil, fmt.Errorf("decode github basalt releases: %w", err)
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
		hasBin := false
		for _, a := range rel.Assets {
			low := strings.ToLower(a.Name)
			if strings.HasPrefix(low, "basalt-") && (strings.HasSuffix(low, ".zip") || strings.HasSuffix(low, ".tar.gz")) {
				hasBin = true
			}
			assets = append(assets, ReleaseAsset{
				Name: a.Name,
				URL:  a.BrowserDownloadURL,
				Size: a.Size,
			})
		}
		if !hasBin {
			continue
		}
		relVars, _ := BuildBasaltVariants(rel.TagName, assets, hw)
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
		return nil, fmt.Errorf("no Basalt binary release found in latest %d releases", len(releases))
	}

	recID := ""
	if len(variants) > 0 {
		recID = variants[0].ID
	}
	return &ReleaseCatalog{
		Engine:        config.EngineBasalt,
		Repo:          basaltRepo,
		Tag:           newest.TagName,
		PublishedAt:   newest.PublishedAt,
		ReleaseURL:    newest.HTMLURL,
		Hardware:      hw,
		Variants:      variants,
		RecommendedID: recID,
		FetchedAt:     time.Now(),
	}, nil
}

func basaltPlatformTokens(goos, goarch string) (osTok, archTok, ext string) {
	switch goos {
	case "windows":
		osTok = "windows"
		ext = ".zip"
	case "linux":
		osTok = "linux"
		ext = ".tar.gz"
	default:
		return "", "", ""
	}
	switch goarch {
	case "amd64":
		archTok = "x64"
	case "arm64":
		archTok = "arm64"
	default:
		return "", "", ""
	}
	return osTok, archTok, ext
}

// BuildBasaltVariants filters Basalt release archives for the host OS/arch and annotates Blackwell readiness.
func BuildBasaltVariants(tag string, assets []ReleaseAsset, hw HardwareProfile) ([]RuntimeVariant, string) {
	osTok, archTok, ext := basaltPlatformTokens(hw.OS, hw.Arch)
	if osTok == "" || archTok == "" {
		return nil, ""
	}

	wantSuffix := "-" + osTok + "-" + archTok + ext
	tagPrefix := strings.ToLower("basalt-" + tag + "-")

	var variants []RuntimeVariant
	for _, a := range assets {
		low := strings.ToLower(a.Name)
		if !strings.HasPrefix(low, "basalt-") || !strings.HasSuffix(low, wantSuffix) {
			continue
		}
		core := strings.TrimSuffix(a.Name, ext)
		if strings.HasPrefix(strings.ToLower(core), tagPrefix) {
			core = core[len(tagPrefix):]
		} else {
			core = osTok + "-" + archTok
		}

		osPretty := strings.ToUpper(osTok[:1]) + osTok[1:]
		cudaVer := ""
		if hw.CUDAMajor >= 13 {
			cudaVer = hw.CUDAVersion
		} else if osTok == "windows" && hw.HasBlackwell {
			cudaVer = "13"
		}
		label := fmt.Sprintf("Blackwell (%s %s)", osPretty, archTok)
		if cudaVer != "" {
			label = fmt.Sprintf("Blackwell CUDA %s (%s %s)", cudaVer, osPretty, archTok)
		}
		reason := "Official Basalt prebuilt runtime (requires an NVIDIA Blackwell / RTX 50-series GPU to run)"
		if hw.HasBlackwell {
			reason = fmt.Sprintf("Matched NVIDIA Blackwell GPU (%s); official prebuilt Basalt runtime", hw.PrimaryGPU)
		}

		installDir := sanitizeInstallDirName("basalt-" + tag + "-" + core)
		variants = append(variants, RuntimeVariant{
			ID:              core,
			Engine:          config.EngineBasalt,
			Tag:             tag,
			Label:           label,
			Backend:         "blackwell",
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
