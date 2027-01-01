package models

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"path"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
)

const (
	defaultHFAPIBase      = "https://huggingface.co"
	defaultHFDownloadBase = "https://huggingface.co"
)

var (
	splitShardRe    = regexp.MustCompile(`^(.*)-(\d{5})-of-(\d{5})(\.[^.]+)$`)
	quantRe         = regexp.MustCompile(`(?i)\b(UD-IQ\d+_[A-Z0-9_]+|UD-Q\d+_[A-Z0-9_]+|IQ\d+_[A-Z0-9_]+|Q\d+_[A-Z0-9_]+|NVFP4|FP8|BF16|F16|FP16|F32|SQ-\d+|COMPACT|BALANCED|ULTRA)\b`)
	modelExtRe      = regexp.MustCompile(`(?i)\.(gguf|basalt|strata)$`)
	shardSuffixRe   = regexp.MustCompile(`-\d{5}-of-\d{5}$`)
	moeParamsRe     = regexp.MustCompile(`(?i)(?:^|[^a-z0-9])(\d+)\s*x\s*(\d+(?:\.\d+)?)b(?:$|[^a-z0-9])`)
	totalParamsRe   = regexp.MustCompile(`(?i)(?:^|[^a-z0-9])e?(\d+(?:\.\d+)?)b(?:$|[^a-z0-9])`)
	millionParamsRe = regexp.MustCompile(`(?i)(?:^|[^a-z0-9])(\d+(?:\.\d+)?)m(?:$|[^a-z0-9])`)
)

// ParseHFInput extracts owner/repo, revision (default "main"), and optional file path from a slug or huggingface.co URL.
func ParseHFInput(raw string) (repo, revision, filePath string, err error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return "", "", "", fmt.Errorf("enter a Hugging Face repo (e.g. Qwen/Qwen2.5-0.5B-Instruct-GGUF) or URL")
	}
	revision = "main"

	if strings.Contains(s, "://") || strings.HasPrefix(strings.ToLower(s), "huggingface.co/") {
		if !strings.Contains(s, "://") {
			s = "https://" + s
		}
		u, perr := url.Parse(s)
		if perr != nil {
			return "", "", "", fmt.Errorf("invalid Hugging Face URL: %w", perr)
		}
		parts := strings.Split(strings.Trim(u.Path, "/"), "/")
		if len(parts) < 2 || parts[0] == "" || parts[1] == "" {
			return "", "", "", fmt.Errorf("URL must include owner/repo (got %q)", u.Path)
		}
		if parts[0] == "models" && len(parts) >= 3 {
			parts = parts[1:]
		}
		repo = parts[0] + "/" + parts[1]
		if len(parts) >= 4 && (parts[2] == "blob" || parts[2] == "resolve" || parts[2] == "tree") {
			if parts[3] != "" {
				revision = parts[3]
			}
			if (parts[2] == "blob" || parts[2] == "resolve") && len(parts) >= 5 {
				filePath = strings.Join(parts[4:], "/")
			}
		}
		return repo, revision, filePath, nil
	}

	s = strings.Trim(s, "/")
	parts := strings.Split(s, "/")
	if len(parts) < 2 || parts[0] == "" || parts[1] == "" {
		return "", "", "", fmt.Errorf("repo must be in owner/model format (got %q)", raw)
	}
	repo = parts[0] + "/" + parts[1]
	if len(parts) > 2 {
		filePath = strings.Join(parts[2:], "/")
	}
	return repo, revision, filePath, nil
}

type hfTreeNode struct {
	Type string `json:"type"`
	Path string `json:"path"`
	Size int64  `json:"size"`
	LFS  *struct {
		Size int64 `json:"size"`
	} `json:"lfs,omitempty"`
}

func resolveHFToken() string {
	for _, k := range []string{"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"} {
		if v := strings.TrimSpace(os.Getenv(k)); v != "" {
			return v
		}
	}
	return ""
}

// ListRepoFiles fetches recursive file metadata from the Hugging Face Hub API and groups split GGUFs & mmproj files.
func ListRepoFiles(ctx context.Context, client *http.Client, apiBase, dlBase, repo, revision, filterFile string) (*HFRepoListing, error) {
	if strings.TrimSpace(apiBase) == "" {
		apiBase = defaultHFAPIBase
	}
	if strings.TrimSpace(dlBase) == "" {
		dlBase = defaultHFDownloadBase
	}
	if strings.TrimSpace(revision) == "" {
		revision = "main"
	}
	endpoint := fmt.Sprintf("%s/api/models/%s/tree/%s?recursive=true",
		strings.TrimRight(apiBase, "/"), repo, url.PathEscape(revision))

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "LlamaWatcher")
	req.Header.Set("Accept", "application/json")
	if tok := resolveHFToken(); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}

	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("query Hugging Face repo %s: %w", repo, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("Hugging Face API returned HTTP %d for %s", resp.StatusCode, repo)
	}

	var nodes []hfTreeNode
	if err := json.NewDecoder(resp.Body).Decode(&nodes); err != nil {
		return nil, fmt.Errorf("decode Hugging Face tree: %w", err)
	}

	makeURL := func(relPath string) string {
		segs := strings.Split(relPath, "/")
		for i, seg := range segs {
			segs[i] = url.PathEscape(seg)
		}
		return fmt.Sprintf("%s/%s/resolve/%s/%s",
			strings.TrimRight(dlBase, "/"), repo, url.PathEscape(revision), strings.Join(segs, "/"))
	}

	grouped := map[string]*HFModelEntry{}
	var mmproj []HFFileSpec

	for _, n := range nodes {
		if n.Type != "file" && n.Type != "" {
			continue
		}
		p := strings.TrimSpace(n.Path)
		low := strings.ToLower(p)
		if !strings.HasSuffix(low, ".gguf") && !strings.HasSuffix(low, ".basalt") && !strings.HasSuffix(low, ".strata") {
			continue
		}
		size := n.Size
		if size <= 0 && n.LFS != nil {
			size = n.LFS.Size
		}
		base := path.Base(p)
		lowBase := strings.ToLower(base)
		if strings.Contains(lowBase, "mmproj") {
			mmproj = append(mmproj, HFFileSpec{
				Path: p,
				URL:  makeURL(p),
				Size: size,
			})
			continue
		}

		eng := config.EngineLlamaCpp
		if strings.HasSuffix(low, ".basalt") {
			eng = config.EngineBasalt
		} else if strings.HasSuffix(low, ".strata") {
			eng = config.EngineStrata
		}

		groupID := p
		displayName := base
		if m := splitShardRe.FindStringSubmatch(p); len(m) == 5 {
			groupID = m[1] + m[4]
			displayName = path.Base(m[1]) + m[4]
		}

		ent, ok := grouped[groupID]
		if !ok {
			ent = &HFModelEntry{
				ID:     groupID,
				Name:   displayName,
				Engine: eng,
				Quant:  detectQuantLabel(base),
			}
			grouped[groupID] = ent
		}
		ent.Files = append(ent.Files, HFFileSpec{
			Path: p,
			URL:  makeURL(p),
			Size: size,
		})
		ent.SizeBytes += size
		ent.ShardCount = len(ent.Files)
	}

	entries := make([]HFModelEntry, 0, len(grouped))
	for _, ent := range grouped {
		sort.Slice(ent.Files, func(i, j int) bool {
			return ent.Files[i].Path < ent.Files[j].Path
		})
		entries = append(entries, *ent)
	}
	sort.Slice(entries, func(i, j int) bool {
		if filterFile != "" {
			im := strings.Contains(entries[i].ID, filterFile) || entries[i].Name == path.Base(filterFile)
			jm := strings.Contains(entries[j].ID, filterFile) || entries[j].Name == path.Base(filterFile)
			if im != jm {
				return im
			}
		}
		return strings.ToLower(entries[i].ID) < strings.ToLower(entries[j].ID)
	})
	sort.Slice(mmproj, func(i, j int) bool {
		return strings.ToLower(mmproj[i].Path) < strings.ToLower(mmproj[j].Path)
	})

	return &HFRepoListing{
		Repo:        repo,
		Revision:    revision,
		FilterFile:  filterFile,
		Models:      entries,
		MMProjFiles: mmproj,
		FetchedAt:   time.Now(),
	}, nil
}

func detectQuantLabel(name string) string {
	low := strings.ToLower(name)
	if strings.HasSuffix(low, ".basalt") {
		if m := quantRe.FindString(name); m != "" {
			return strings.ToUpper(m)
		}
		return "BASALT"
	}
	if strings.HasSuffix(low, ".strata") {
		if m := quantRe.FindString(name); m != "" {
			return strings.ToUpper(m)
		}
		return "STRATA"
	}
	if m := quantRe.FindString(name); m != "" {
		return strings.ToUpper(m)
	}
	return ""
}

// DetectParamsB extracts the total parameter count in billions from a model filename or relative path.
// It excludes MoE active-parameter tokens (e.g. A3B, A4B) so Qwen4-35B-A3B returns 35.
func DetectParamsB(name string) float64 {
	s := strings.TrimSpace(name)
	if s == "" {
		return 0
	}
	s = modelExtRe.ReplaceAllString(s, "")
	s = shardSuffixRe.ReplaceAllString(s, "")

	// Priority 1: MoE NxYB notation (e.g. 8x7B -> 56).
	best := 0.0
	for _, m := range moeParamsRe.FindAllStringSubmatch(s, -1) {
		n, err1 := strconv.ParseFloat(m[1], 64)
		y, err2 := strconv.ParseFloat(m[2], 64)
		if err1 == nil && err2 == nil {
			val := n * y
			if val > best && val <= 2000 {
				best = val
			}
		}
	}
	if best > 0 {
		return best
	}

	// Priority 2: Total NB / ENB notation (excludes active ANB tokens like A3B, A4B).
	for _, m := range totalParamsRe.FindAllStringSubmatch(s, -1) {
		val, err := strconv.ParseFloat(m[1], 64)
		if err == nil && val > best && val <= 2000 {
			best = val
		}
	}
	if best > 0 {
		return best
	}

	// Priority 3: Million-parameter fallback (e.g. 360M -> 0.36).
	for _, m := range millionParamsRe.FindAllStringSubmatch(s, -1) {
		val, err := strconv.ParseFloat(m[1], 64)
		if err == nil {
			b := val / 1000.0
			if b > best && b <= 2000 {
				best = b
			}
		}
	}
	return best
}
