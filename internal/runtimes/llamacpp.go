package runtimes

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
)

const defaultGitHubAPIBase = "https://api.github.com"

var cudaTokenRe = regexp.MustCompile(`cuda-(\d+)\.(\d+)`)

// LlamaCppProvider queries ggml-org/llama.cpp GitHub releases and selects host-matched builds + CUDA runtime companions.
type LlamaCppProvider struct {
	APIBaseURL string
}

func NewLlamaCppProvider() *LlamaCppProvider {
	return &LlamaCppProvider{APIBaseURL: defaultGitHubAPIBase}
}

func (p *LlamaCppProvider) EngineID() string {
	return config.EngineLlamaCpp
}

type githubRelease struct {
	TagName     string `json:"tag_name"`
	Name        string `json:"name"`
	Draft       bool   `json:"draft"`
	Prerelease  bool   `json:"prerelease"`
	PublishedAt string `json:"published_at"`
	HTMLURL     string `json:"html_url"`
	Assets      []struct {
		Name               string `json:"name"`
		BrowserDownloadURL string `json:"browser_download_url"`
		Size               int64  `json:"size"`
	} `json:"assets"`
}

func (p *LlamaCppProvider) FetchCatalog(ctx context.Context, client *http.Client, hw HardwareProfile) (*ReleaseCatalog, error) {
	base := strings.TrimRight(strings.TrimSpace(p.APIBaseURL), "/")
	if base == "" {
		base = defaultGitHubAPIBase
	}
	url := base + "/repos/ggml-org/llama.cpp/releases?per_page=15"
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
		return nil, fmt.Errorf("fetch llama.cpp releases: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("github releases API returned HTTP %d", resp.StatusCode)
	}

	var releases []githubRelease
	if err := json.NewDecoder(resp.Body).Decode(&releases); err != nil {
		return nil, fmt.Errorf("decode github releases: %w", err)
	}

	var chosen *githubRelease
	for i := range releases {
		rel := &releases[i]
		if rel.Draft || len(rel.Assets) == 0 {
			continue
		}
		hasBin := false
		for _, a := range rel.Assets {
			if strings.HasPrefix(a.Name, "llama-") && strings.Contains(a.Name, "-bin-") {
				hasBin = true
				break
			}
		}
		if hasBin {
			chosen = rel
			break
		}
	}
	if chosen == nil {
		return nil, fmt.Errorf("no llama.cpp binary release found in latest %d releases", len(releases))
	}

	assets := make([]ReleaseAsset, 0, len(chosen.Assets))
	for _, a := range chosen.Assets {
		assets = append(assets, ReleaseAsset{
			Name: a.Name,
			URL:  a.BrowserDownloadURL,
			Size: a.Size,
		})
	}

	variants, recID := BuildLlamaCppVariants(chosen.TagName, assets, hw)
	return &ReleaseCatalog{
		Engine:        config.EngineLlamaCpp,
		Repo:          "ggml-org/llama.cpp",
		Tag:           chosen.TagName,
		PublishedAt:   chosen.PublishedAt,
		ReleaseURL:    chosen.HTMLURL,
		Hardware:      hw,
		Variants:      variants,
		RecommendedID: recID,
		FetchedAt:     time.Now(),
	}, nil
}

// BuildLlamaCppVariants filters release assets for the host OS/arch, pairs cudart companions, and picks the best default.
func BuildLlamaCppVariants(tag string, assets []ReleaseAsset, hw HardwareProfile) ([]RuntimeVariant, string) {
	osTok, archTok, ext := platformAssetTokens(hw.OS, hw.Arch)
	if osTok == "" || archTok == "" {
		return nil, ""
	}

	prefix := "llama-" + tag + "-bin-" + osTok + "-"
	suffix := "-" + archTok + ext
	cpuExact := "llama-" + tag + "-bin-" + osTok + "-" + archTok + ext

	// Index cudart companions by "<cudaVer>|<arch>".
	cudartByKey := map[string]ReleaseAsset{}
	for _, a := range assets {
		low := strings.ToLower(a.Name)
		if !strings.HasPrefix(low, "cudart-llama-") || !strings.Contains(low, "-bin-"+osTok+"-") || !strings.HasSuffix(low, "-"+archTok+ext) {
			continue
		}
		if m := cudaTokenRe.FindStringSubmatch(low); len(m) == 3 {
			cudartByKey[m[1]+"."+m[2]] = a
		}
	}

	var variants []RuntimeVariant
	for _, a := range assets {
		low := strings.ToLower(a.Name)
		if strings.Contains(low, "android") || strings.Contains(low, "snapdragon") ||
			strings.Contains(low, "s390x") || strings.Contains(low, "zdnn") ||
			strings.HasSuffix(low, "-ui.tar.gz") || strings.HasSuffix(low, "xcframework.zip") {
			continue
		}
		if !strings.HasPrefix(strings.ToLower(a.Name), strings.ToLower(prefix)) {
			continue
		}
		if !strings.HasSuffix(low, suffix) {
			continue
		}

		// Extract variant core between "llama-<tag>-bin-" and ext, e.g. "win-cuda-12.4-x64" or "ubuntu-x64".
		core := strings.TrimSuffix(a.Name[len("llama-"+tag+"-bin-"):], ext)
		backend, cudaVer, label := classifyLlamaAssetCore(core, osTok, a.Name == cpuExact)
		if backend == "" {
			continue
		}

		var companions []ReleaseAsset
		totalSize := a.Size
		if backend == "cuda" && cudaVer != "" {
			if comp, ok := cudartByKey[cudaVer]; ok {
				companions = append(companions, comp)
				totalSize += comp.Size
				label += " + CUDA Runtime DLLs"
			}
		}

		installDir := sanitizeInstallDirName("llama-" + tag + "-" + core)
		variants = append(variants, RuntimeVariant{
			ID:              core,
			Engine:          config.EngineLlamaCpp,
			Tag:             tag,
			Label:           label,
			Backend:         backend,
			CUDAVersion:     cudaVer,
			InstallDirName:  installDir,
			PrimaryAsset:    a,
			CompanionAssets: companions,
			TotalSize:       totalSize,
		})
	}

	recIdx := pickRecommendedLlamaVariant(variants, hw)
	recID := ""
	if recIdx >= 0 && recIdx < len(variants) {
		variants[recIdx].Recommended = true
		recID = variants[recIdx].ID
	}

	// Annotate non-recommended CUDA variants that exceed detected driver CUDA.
	for i := range variants {
		if i == recIdx || variants[i].Backend != "cuda" || variants[i].CUDAVersion == "" {
			continue
		}
		if hw.CUDAMajor > 0 && !cudaFitsDriver(variants[i].CUDAVersion, hw.CUDAMajor, hw.CUDAMinor) {
			variants[i].RecommendReason = fmt.Sprintf("Requires CUDA %s driver (detected %s)", variants[i].CUDAVersion, hw.CUDAVersion)
		}
	}

	sort.SliceStable(variants, func(i, j int) bool {
		if variants[i].Recommended != variants[j].Recommended {
			return variants[i].Recommended
		}
		ri := variantSortRank(variants[i], hw)
		rj := variantSortRank(variants[j], hw)
		if ri != rj {
			return ri < rj
		}
		if variants[i].Backend == "cuda" && variants[j].Backend == "cuda" {
			return compareCUDA(variants[i].CUDAVersion, variants[j].CUDAVersion) > 0
		}
		return variants[i].Label < variants[j].Label
	})

	return variants, recID
}

func platformAssetTokens(goos, goarch string) (osTok, archTok, ext string) {
	switch goos {
	case "windows":
		osTok = "win"
		ext = ".zip"
	case "linux":
		osTok = "ubuntu"
		ext = ".tar.gz"
	case "darwin":
		osTok = "macos"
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

func classifyLlamaAssetCore(core, osTok string, isExactCPU bool) (backend, cudaVer, label string) {
	low := strings.ToLower(core)
	if osTok == "macos" {
		return "metal", "", "macOS Apple Silicon (Metal)"
	}
	if m := cudaTokenRe.FindStringSubmatch(low); len(m) == 3 {
		ver := m[1] + "." + m[2]
		return "cuda", ver, "CUDA " + ver
	}
	if strings.Contains(low, "vulkan") {
		return "vulkan", "", "Vulkan (Cross-Vendor GPU)"
	}
	if strings.Contains(low, "rocm") {
		return "rocm", "", "ROCm (AMD GPU)"
	}
	if strings.Contains(low, "sycl") {
		if strings.Contains(low, "fp16") {
			return "sycl", "", "Intel SYCL (FP16)"
		}
		if strings.Contains(low, "fp32") {
			return "sycl", "", "Intel SYCL (FP32)"
		}
		return "sycl", "", "Intel SYCL"
	}
	if strings.Contains(low, "openvino") {
		return "openvino", "", "Intel OpenVINO"
	}
	if strings.Contains(low, "opencl") {
		return "opencl", "", "OpenCL"
	}
	if strings.Contains(low, "-cpu-") || isExactCPU {
		return "cpu", "", "CPU Only"
	}
	return "", "", ""
}

func pickRecommendedLlamaVariant(variants []RuntimeVariant, hw HardwareProfile) int {
	if len(variants) == 0 {
		return -1
	}

	switch hw.PrimaryVendor {
	case "nvidia":
		bestCompat := -1
		bestAnyCUDA := -1
		for i, v := range variants {
			if v.Backend != "cuda" {
				continue
			}
			if bestAnyCUDA < 0 || compareCUDA(v.CUDAVersion, variants[bestAnyCUDA].CUDAVersion) > 0 {
				bestAnyCUDA = i
			}
			if hw.CUDAMajor == 0 || cudaFitsDriver(v.CUDAVersion, hw.CUDAMajor, hw.CUDAMinor) {
				if bestCompat < 0 || compareCUDA(v.CUDAVersion, variants[bestCompat].CUDAVersion) > 0 {
					bestCompat = i
				}
			}
		}
		if bestCompat >= 0 {
			v := &variants[bestCompat]
			if hw.CUDAVersion != "" {
				v.RecommendReason = fmt.Sprintf("Best match for %s (driver CUDA %s); bundles CUDA %s runtime DLLs", hw.PrimaryGPU, hw.CUDAVersion, v.CUDAVersion)
			} else {
				v.RecommendReason = fmt.Sprintf("Best match for %s; bundles CUDA %s runtime DLLs", hw.PrimaryGPU, v.CUDAVersion)
			}
			return bestCompat
		}
		if vk := findBackendIndex(variants, "vulkan"); vk >= 0 {
			variants[vk].RecommendReason = fmt.Sprintf("Compatible fallback for %s (no matching CUDA build for %s/%s)", hw.PrimaryGPU, hw.OS, hw.Arch)
			return vk
		}
		if bestAnyCUDA >= 0 {
			variants[bestAnyCUDA].RecommendReason = fmt.Sprintf("CUDA build for %s (check NVIDIA driver version)", hw.PrimaryGPU)
			return bestAnyCUDA
		}
	case "apple":
		if idx := findBackendIndex(variants, "metal"); idx >= 0 {
			variants[idx].RecommendReason = "Native Metal GPU acceleration on Apple Silicon"
			return idx
		}
	case "amd":
		if vk := findBackendIndex(variants, "vulkan"); vk >= 0 {
			variants[vk].RecommendReason = fmt.Sprintf("Zero-dependency GPU acceleration for %s without separate ROCm/HIP SDK", hw.PrimaryGPU)
			return vk
		}
		if rc := findBackendIndex(variants, "rocm"); rc >= 0 {
			variants[rc].RecommendReason = fmt.Sprintf("AMD ROCm GPU acceleration for %s", hw.PrimaryGPU)
			return rc
		}
	case "intel":
		if vk := findBackendIndex(variants, "vulkan"); vk >= 0 {
			variants[vk].RecommendReason = fmt.Sprintf("Broadest zero-setup GPU acceleration for %s (Intel SYCL/OpenVINO also available)", hw.PrimaryGPU)
			return vk
		}
		if sy := findBackendIndex(variants, "sycl"); sy >= 0 {
			variants[sy].RecommendReason = fmt.Sprintf("Intel SYCL acceleration for %s", hw.PrimaryGPU)
			return sy
		}
	}

	if cpuIdx := findBackendIndex(variants, "cpu"); cpuIdx >= 0 {
		variants[cpuIdx].RecommendReason = "CPU-only build (no supported discrete GPU acceleration detected)"
		return cpuIdx
	}
	return 0
}

func findBackendIndex(variants []RuntimeVariant, backend string) int {
	for i, v := range variants {
		if v.Backend == backend {
			return i
		}
	}
	return -1
}

func variantSortRank(v RuntimeVariant, hw HardwareProfile) int {
	if v.Backend == "cuda" {
		if hw.CUDAMajor > 0 && !cudaFitsDriver(v.CUDAVersion, hw.CUDAMajor, hw.CUDAMinor) {
			return 50
		}
		return 10
	}
	switch v.Backend {
	case "metal":
		return 10
	case "vulkan":
		return 20
	case "rocm":
		return 30
	case "sycl":
		return 35
	case "openvino":
		return 40
	case "opencl":
		return 45
	case "cpu":
		return 60
	default:
		return 70
	}
}

func parseCUDAPair(ver string) (int, int) {
	parts := strings.Split(strings.TrimSpace(ver), ".")
	if len(parts) == 0 {
		return 0, 0
	}
	maj, _ := strconv.Atoi(parts[0])
	min := 0
	if len(parts) > 1 {
		min, _ = strconv.Atoi(parts[1])
	}
	return maj, min
}

func cudaFitsDriver(cudaVer string, drvMaj, drvMin int) bool {
	if drvMaj <= 0 {
		return true
	}
	maj, min := parseCUDAPair(cudaVer)
	if maj < drvMaj {
		return true
	}
	return maj == drvMaj && min <= drvMin
}

func compareCUDA(a, b string) int {
	amaj, amin := parseCUDAPair(a)
	bmaj, bmin := parseCUDAPair(b)
	if amaj != bmaj {
		if amaj > bmaj {
			return 1
		}
		return -1
	}
	if amin != bmin {
		if amin > bmin {
			return 1
		}
		return -1
	}
	return 0
}

func sanitizeInstallDirName(raw string) string {
	var b strings.Builder
	for _, r := range raw {
		isSafe := (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' || r == '.'
		if isSafe {
			b.WriteRune(r)
		} else {
			b.WriteRune('-')
		}
	}
	out := strings.Trim(b.String(), ".-_")
	if out == "" {
		return "llama-runtime"
	}
	return out
}

func firstEnv(keys ...string) string {
	for _, k := range keys {
		if v := strings.TrimSpace(os.Getenv(k)); v != "" {
			return v
		}
	}
	return ""
}
