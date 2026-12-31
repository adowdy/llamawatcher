package models

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
)

// Manager handles local GGUF/Basalt inventory and resumable Hugging Face downloads.
type Manager struct {
	mu              sync.RWMutex
	modelsDirFn     func() string
	APIBaseURL      string
	DownloadBaseURL string
	metaClient      *http.Client
	dlClient        *http.Client

	activeJob    *DownloadJob
	activeCancel context.CancelFunc
}

func NewManager(modelsDirFn func() string) *Manager {
	return &Manager{
		modelsDirFn:     modelsDirFn,
		APIBaseURL:      defaultHFAPIBase,
		DownloadBaseURL: defaultHFDownloadBase,
		metaClient:      &http.Client{Timeout: 20 * time.Second},
		dlClient: &http.Client{
			Transport: &http.Transport{
				ResponseHeaderTimeout: 30 * time.Second,
			},
		},
	}
}

func (m *Manager) modelsDir() string {
	if m.modelsDirFn == nil {
		return ""
	}
	return strings.TrimSpace(m.modelsDirFn())
}

// BrowseRepo queries Hugging Face Hub files for a repo slug or URL.
func (m *Manager) BrowseRepo(ctx context.Context, rawInput string) (*HFRepoListing, error) {
	repo, rev, filterFile, err := ParseHFInput(rawInput)
	if err != nil {
		return nil, err
	}
	return ListRepoFiles(ctx, m.metaClient, m.APIBaseURL, m.DownloadBaseURL, repo, rev, filterFile)
}

// ListLocal scans settings.ModelsDir and groups split-GGUF shards into single LocalModel entries.
func (m *Manager) ListLocal() []LocalModel {
	baseDir := m.modelsDir()
	if baseDir == "" {
		return nil
	}
	cleanBase := filepath.Clean(baseDir)

	type dirInfo struct {
		mmprojs []string
	}
	mmprojByDir := map[string]dirInfo{}
	grouped := map[string]*LocalModel{}

	_ = filepath.WalkDir(cleanBase, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d == nil {
			return nil
		}
		name := d.Name()
		if d.IsDir() {
			if p != cleanBase && strings.HasPrefix(name, ".") {
				return fs.SkipDir
			}
			return nil
		}
		low := strings.ToLower(name)
		if strings.HasSuffix(low, ".part") {
			return nil
		}
		if !strings.HasSuffix(low, ".gguf") && !strings.HasSuffix(low, ".basalt") && !strings.HasSuffix(low, ".strata") {
			return nil
		}
		rel, rerr := filepath.Rel(cleanBase, p)
		if rerr != nil {
			return nil
		}
		relSlash := filepath.ToSlash(rel)
		parent := filepath.Dir(p)
		if strings.Contains(low, "mmproj") {
			di := mmprojByDir[parent]
			di.mmprojs = append(di.mmprojs, p)
			mmprojByDir[parent] = di
			return nil
		}

		info, ierr := d.Info()
		if ierr != nil {
			return nil
		}

		eng := config.EngineLlamaCpp
		if strings.HasSuffix(low, ".basalt") {
			eng = config.EngineBasalt
		} else if strings.HasSuffix(low, ".strata") {
			eng = config.EngineStrata
		}

		key := relSlash
		displayName := name
		if sm := splitShardRe.FindStringSubmatch(relSlash); len(sm) == 5 {
			key = sm[1] + sm[4]
			displayName = path.Base(sm[1]) + sm[4]
		}

		lm, ok := grouped[key]
		if !ok {
			lm = &LocalModel{
				RelPath:    relSlash,
				Path:       p,
				Name:       displayName,
				Engine:     eng,
				Quant:      detectQuantLabel(name),
				ModifiedAt: info.ModTime(),
			}
			grouped[key] = lm
		}
		lm.ShardPaths = append(lm.ShardPaths, p)
		lm.SizeBytes += info.Size()
		lm.ShardCount = len(lm.ShardPaths)
		if info.ModTime().After(lm.ModifiedAt) {
			lm.ModifiedAt = info.ModTime()
		}
		return nil
	})

	out := make([]LocalModel, 0, len(grouped))
	for _, lm := range grouped {
		sort.Strings(lm.ShardPaths)
		if len(lm.ShardPaths) > 0 {
			lm.Path = lm.ShardPaths[0]
			if rel, err := filepath.Rel(cleanBase, lm.Path); err == nil {
				lm.RelPath = filepath.ToSlash(rel)
			}
		}
		if di, ok := mmprojByDir[filepath.Dir(lm.Path)]; ok && len(di.mmprojs) > 0 {
			sort.Strings(di.mmprojs)
			lm.PairedMMProj = di.mmprojs[0]
		}
		out = append(out, *lm)
	}

	sort.Slice(out, func(i, j int) bool {
		if !out[i].ModifiedAt.Equal(out[j].ModifiedAt) {
			return out[i].ModifiedAt.After(out[j].ModifiedAt)
		}
		return strings.ToLower(out[i].RelPath) < strings.ToLower(out[j].RelPath)
	})
	return out
}

// GetJob returns a snapshot of the active or most recent download job.
func (m *Manager) GetJob() *DownloadJob {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.activeJob == nil {
		return nil
	}
	cp := *m.activeJob
	return &cp
}

// CancelDownload cancels an active Hugging Face download job while keeping .part files for resume.
func (m *Manager) CancelDownload() error {
	m.mu.Lock()
	cancel := m.activeCancel
	running := m.activeJob != nil && m.activeJob.Status == "running"
	m.mu.Unlock()
	if !running || cancel == nil {
		return errors.New("no model download is currently running")
	}
	cancel()
	return nil
}

// StartDownload begins a background resumable download of the requested Hugging Face model files.
func (m *Manager) StartDownload(req DownloadRequest) (*DownloadJob, error) {
	baseDir := m.modelsDir()
	if baseDir == "" {
		return nil, errors.New("models directory is not configured")
	}
	repo, rev, filterFile, err := ParseHFInput(req.Repo)
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(req.Revision) != "" {
		rev = strings.TrimSpace(req.Revision)
	}

	m.mu.Lock()
	if m.activeJob != nil && m.activeJob.Status == "running" {
		m.mu.Unlock()
		return nil, errors.New("a model download is already in progress")
	}
	m.mu.Unlock()

	files := make([]string, 0, len(req.Files))
	for _, f := range req.Files {
		trimmed := strings.TrimSpace(f)
		if trimmed != "" {
			files = append(files, trimmed)
		}
	}
	if len(files) == 0 && filterFile != "" {
		files = append(files, filterFile)
	}
	if len(files) == 0 {
		return nil, errors.New("select at least one model file to download")
	}

	// Best-effort lookup of expected file sizes via Hub API.
	sizeByPath := map[string]int64{}
	listCtx, listCancel := context.WithTimeout(context.Background(), 15*time.Second)
	if listing, lerr := ListRepoFiles(listCtx, m.metaClient, m.APIBaseURL, m.DownloadBaseURL, repo, rev, ""); lerr == nil && listing != nil {
		for _, ent := range listing.Models {
			for _, f := range ent.Files {
				sizeByPath[f.Path] = f.Size
			}
		}
		for _, f := range listing.MMProjFiles {
			sizeByPath[f.Path] = f.Size
		}
	}
	listCancel()

	type dlItem struct {
		relPath  string
		url      string
		size     int64
		isMMProj bool
	}

	dlBase := strings.TrimRight(m.DownloadBaseURL, "/")
	if dlBase == "" {
		dlBase = defaultHFDownloadBase
	}
	makeURL := func(rel string) string {
		segs := strings.Split(rel, "/")
		for i, seg := range segs {
			segs[i] = url.PathEscape(seg)
		}
		return fmt.Sprintf("%s/%s/resolve/%s/%s", dlBase, repo, url.PathEscape(rev), strings.Join(segs, "/"))
	}

	var queue []dlItem
	var totalBytes int64
	eng := config.EngineLlamaCpp
	for _, rel := range files {
		lowRel := strings.ToLower(rel)
		if strings.HasSuffix(lowRel, ".basalt") {
			eng = config.EngineBasalt
		} else if strings.HasSuffix(lowRel, ".strata") {
			eng = config.EngineStrata
		}
		sz := sizeByPath[rel]
		totalBytes += sz
		queue = append(queue, dlItem{relPath: rel, url: makeURL(rel), size: sz})
	}
	if mm := strings.TrimSpace(req.MMProjFile); mm != "" {
		sz := sizeByPath[mm]
		totalBytes += sz
		queue = append(queue, dlItem{relPath: mm, url: makeURL(mm), size: sz, isMMProj: true})
	}

	repoFolder := strings.ReplaceAll(repo, "/", "__")
	targetRoot := filepath.Join(filepath.Clean(baseDir), repoFolder)

	now := time.Now()
	jobCtx, jobCancel := context.WithCancel(context.Background())
	job := &DownloadJob{
		JobID:      fmt.Sprintf("mdl-%d", now.UnixMilli()),
		Repo:       repo,
		Revision:   rev,
		Engine:     eng,
		Status:     "running",
		Phase:      "Starting download...",
		FileCount:  len(queue),
		BytesTotal: totalBytes,
		StartedAt:  now,
	}

	m.mu.Lock()
	m.activeJob = job
	m.activeCancel = jobCancel
	cp := *job
	m.mu.Unlock()

	go func() {
		defer jobCancel()
		finishErr := func(err error) {
			m.updateJob(func(j *DownloadJob) {
				j.CompletedAt = time.Now()
				if errors.Is(err, context.Canceled) {
					j.Status = "cancelled"
					j.Phase = "Cancelled (.part preserved for resume)"
					j.Error = "cancelled"
				} else {
					j.Status = "failed"
					j.Phase = "Failed"
					j.Error = err.Error()
				}
			})
		}

		var completedBytes int64
		var primaryOut, mmprojOut string
		for idx, item := range queue {
			dstPath, jerr := safeSubPath(targetRoot, item.relPath)
			if jerr != nil {
				finishErr(jerr)
				return
			}
			m.updateJob(func(j *DownloadJob) {
				j.FileIndex = idx + 1
				j.CurrentFile = item.relPath
				j.Phase = fmt.Sprintf("Downloading %s (%d/%d)...", path.Base(item.relPath), idx+1, len(queue))
			})

			written, resumed, serverTotal, derr := m.downloadResumable(jobCtx, item.url, dstPath, func(curBytes int64, total int64) {
				m.updateJob(func(j *DownloadJob) {
					if total > 0 && item.size == 0 {
						item.size = total
						j.BytesTotal += total
					}
					j.BytesDownloaded = completedBytes + curBytes
					if j.BytesTotal > 0 {
						pct := int((j.BytesDownloaded * 100) / j.BytesTotal)
						if pct > 99 {
							pct = 99
						}
						j.Percent = pct
					}
				})
			})
			if derr != nil {
				finishErr(derr)
				return
			}
			if resumed {
				m.updateJob(func(j *DownloadJob) { j.Resumed = true })
			}
			if serverTotal > 0 && item.size == 0 {
				m.updateJob(func(j *DownloadJob) { j.BytesTotal += serverTotal })
			}
			completedBytes += written
			if item.isMMProj {
				if mmprojOut == "" {
					mmprojOut = dstPath
				}
			} else if primaryOut == "" {
				primaryOut = dstPath
			}
		}

		m.updateJob(func(j *DownloadJob) {
			j.Status = "completed"
			j.Phase = "Downloaded"
			j.Percent = 100
			j.BytesDownloaded = completedBytes
			if j.BytesTotal < completedBytes {
				j.BytesTotal = completedBytes
			}
			j.PrimaryPath = primaryOut
			j.MMProjPath = mmprojOut
			j.CompletedAt = time.Now()
		})
	}()

	return &cp, nil
}

func (m *Manager) updateJob(fn func(j *DownloadJob)) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.activeJob != nil {
		fn(m.activeJob)
	}
}

func (m *Manager) downloadResumable(ctx context.Context, rawURL, dstPath string, onProgress func(cur, knownTotal int64)) (finalSize int64, resumed bool, serverTotal int64, err error) {
	if err := os.MkdirAll(filepath.Dir(dstPath), 0o755); err != nil {
		return 0, false, 0, err
	}
	if info, serr := os.Stat(dstPath); serr == nil && !info.IsDir() && info.Size() > 0 {
		return info.Size(), false, info.Size(), nil
	}

	partPath := dstPath + ".part"
	var offset int64
	if info, serr := os.Stat(partPath); serr == nil && !info.IsDir() {
		offset = info.Size()
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return 0, false, 0, err
	}
	req.Header.Set("User-Agent", "LlamaWatcher")
	if tok := resolveHFToken(); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	if offset > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
	}

	resp, err := m.dlClient.Do(req)
	if err != nil {
		return 0, false, 0, fmt.Errorf("download %s: %w", filepath.Base(dstPath), err)
	}
	defer resp.Body.Close()

	flags := os.O_CREATE | os.O_WRONLY
	switch resp.StatusCode {
	case http.StatusPartialContent:
		flags |= os.O_APPEND
		resumed = offset > 0
		if resp.ContentLength > 0 {
			serverTotal = offset + resp.ContentLength
		}
	case http.StatusOK:
		offset = 0
		flags |= os.O_TRUNC
		if resp.ContentLength > 0 {
			serverTotal = resp.ContentLength
		}
	default:
		return 0, false, 0, fmt.Errorf("download %s returned HTTP %d", filepath.Base(dstPath), resp.StatusCode)
	}

	out, err := os.OpenFile(partPath, flags, 0o644)
	if err != nil {
		return 0, false, 0, err
	}
	closed := false
	defer func() {
		if !closed {
			_ = out.Close()
		}
	}()

	written := offset
	buf := make([]byte, 64*1024)
	lastReport := time.Now()
	for {
		if ctx.Err() != nil {
			return written, resumed, serverTotal, ctx.Err()
		}
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			if _, werr := out.Write(buf[:n]); werr != nil {
				return written, resumed, serverTotal, werr
			}
			written += int64(n)
			if onProgress != nil && (time.Since(lastReport) >= 120*time.Millisecond || rerr == io.EOF) {
				onProgress(written, serverTotal)
				lastReport = time.Now()
			}
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			return written, resumed, serverTotal, rerr
		}
	}

	if err := out.Close(); err != nil {
		return written, resumed, serverTotal, err
	}
	closed = true
	if err := os.Rename(partPath, dstPath); err != nil {
		return written, resumed, serverTotal, err
	}
	return written, resumed, serverTotal, nil
}

// DeleteLocal removes a local model file (and all split shards belonging to it) inside settings.ModelsDir.
func (m *Manager) DeleteLocal(relPath string) error {
	baseDir := m.modelsDir()
	if baseDir == "" {
		return errors.New("models directory is not configured")
	}
	target, err := safeSubPath(baseDir, relPath)
	if err != nil {
		return err
	}
	cleanBase := filepath.Clean(baseDir)
	for _, lm := range m.ListLocal() {
		if filepath.Clean(lm.Path) == target || lm.RelPath == filepath.ToSlash(relPath) {
			for _, shard := range lm.ShardPaths {
				cleanShard := filepath.Clean(shard)
				if strings.HasPrefix(cleanShard, cleanBase+string(filepath.Separator)) {
					if rerr := os.Remove(cleanShard); rerr != nil && !errors.Is(rerr, os.ErrNotExist) {
						return rerr
					}
				}
			}
			return nil
		}
	}
	info, err := os.Stat(target)
	if err != nil {
		return err
	}
	if info.IsDir() {
		return errors.New("refusing to delete directory")
	}
	return os.Remove(target)
}

func safeSubPath(baseDir, relSlash string) (string, error) {
	cleanBase := filepath.Clean(strings.TrimSpace(baseDir))
	trimmed := strings.TrimLeft(strings.TrimSpace(strings.ReplaceAll(relSlash, `\`, "/")), "/")
	if trimmed == "" || trimmed == "." || trimmed == ".." || strings.Contains(trimmed, "..") {
		return "", fmt.Errorf("invalid model relative path %q", relSlash)
	}
	target := filepath.Clean(filepath.Join(cleanBase, filepath.FromSlash(trimmed)))
	if target == cleanBase || !strings.HasPrefix(target, cleanBase+string(filepath.Separator)) {
		return "", fmt.Errorf("model path %q escapes models directory", relSlash)
	}
	return target, nil
}
