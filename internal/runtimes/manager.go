package runtimes

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
)

const manifestFileName = ".llamawatcher-runtime.json"

// Manager handles hardware detection, release catalog caching, runtime downloads/installs, and installed folder management.
type Manager struct {
	mu                  sync.RWMutex
	runtimesDirFn       func() string
	extraRuntimesDirsFn func() []string
	engineRuntimesDirFn func(engineID string) string
	providers           map[string]RuntimeProvider
	metaClient          *http.Client
	dlClient            *http.Client

	hwCached     HardwareProfile
	hwCachedAt   time.Time
	catalogCache map[string]*ReleaseCatalog
	activeJob    *InstallJob
	activeCancel context.CancelFunc
}

func NewManager(runtimesDirFn func() string) *Manager {
	m := &Manager{
		runtimesDirFn: runtimesDirFn,
		providers:     map[string]RuntimeProvider{},
		metaClient:    &http.Client{Timeout: 15 * time.Second},
		dlClient: &http.Client{
			Transport: &http.Transport{
				ResponseHeaderTimeout: 30 * time.Second,
			},
		},
		catalogCache: map[string]*ReleaseCatalog{},
	}
	m.RegisterProvider(NewLlamaCppProvider())
	m.RegisterProvider(NewBasaltProvider())
	m.RegisterProvider(NewStrataProvider())
	return m
}

// SetEngineRuntimesDirFunc registers an optional per-engine runtime root resolver.
func (m *Manager) SetEngineRuntimesDirFunc(fn func(engineID string) string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.engineRuntimesDirFn = fn
}

// SetExtraRuntimesDirsFunc configures additional local runtime library folders scanned
// alongside primary RuntimesDir and EngineRuntimeDirs.
func (m *Manager) SetExtraRuntimesDirsFunc(fn func() []string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.extraRuntimesDirsFn = fn
}

// AllRuntimesDirs returns the primary RuntimesDir followed by deduplicated extra runtime directories.
func (m *Manager) AllRuntimesDirs() []string {
	m.mu.RLock()
	extraFn := m.extraRuntimesDirsFn
	m.mu.RUnlock()
	var dirs []string
	seen := map[string]bool{}
	add := func(raw string) {
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" {
			return
		}
		clean := filepath.Clean(trimmed)
		key := strings.ToLower(clean)
		if seen[key] {
			return
		}
		seen[key] = true
		dirs = append(dirs, clean)
	}
	add(m.runtimesDir())
	if extraFn != nil {
		for _, extra := range extraFn() {
			add(extra)
		}
	}
	return dirs
}

// RegisterProvider registers or replaces a RuntimeProvider for an engine ID.
func (m *Manager) RegisterProvider(p RuntimeProvider) {
	if p == nil {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.providers[config.NormalizeEngine(p.EngineID())] = p
}

func (m *Manager) runtimesDir() string {
	if m.runtimesDirFn == nil {
		return ""
	}
	return strings.TrimSpace(m.runtimesDirFn())
}

func (m *Manager) baseDirForEngine(engineID string) string {
	eng := config.NormalizeEngine(engineID)
	m.mu.RLock()
	fn := m.engineRuntimesDirFn
	m.mu.RUnlock()
	if fn != nil {
		if dir := strings.TrimSpace(fn(eng)); dir != "" {
			return dir
		}
	}
	return m.runtimesDir()
}

type baseDirSpec struct {
	engine string
	dir    string
}

func (m *Manager) allBaseDirs() []baseDirSpec {
	var specs []baseDirSpec
	seen := map[string]bool{}
	add := func(engine, raw string) {
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" {
			return
		}
		clean := filepath.Clean(trimmed)
		key := strings.ToLower(clean)
		if seen[key] {
			return
		}
		seen[key] = true
		specs = append(specs, baseDirSpec{engine: engine, dir: clean})
	}
	add(config.EngineDefault, m.runtimesDir())
	for _, adapter := range config.AllEngineAdapters() {
		id := adapter.Info().ID
		add(id, m.baseDirForEngine(id))
	}
	m.mu.RLock()
	extraFn := m.extraRuntimesDirsFn
	m.mu.RUnlock()
	if extraFn != nil {
		for _, rawExtra := range extraFn() {
			extra := strings.TrimSpace(rawExtra)
			if extra == "" {
				continue
			}
			add(config.EngineDefault, extra)
			for _, adapter := range config.AllEngineAdapters() {
				id := adapter.Info().ID
				engSub := filepath.Join(extra, id)
				if info, err := os.Stat(engSub); err == nil && info.IsDir() {
					add(id, engSub)
				}
			}
		}
	}
	return specs
}

// Hardware returns the detected host hardware profile (cached for 60 seconds unless forceRefresh is true).
func (m *Manager) Hardware(ctx context.Context, forceRefresh bool) HardwareProfile {
	m.mu.RLock()
	cached := m.hwCached
	cachedAt := m.hwCachedAt
	m.mu.RUnlock()

	if !forceRefresh && !cachedAt.IsZero() && time.Since(cachedAt) < 60*time.Second {
		return cached
	}

	hw := DetectHardware(ctx)
	m.mu.Lock()
	m.hwCached = hw
	m.hwCachedAt = time.Now()
	m.mu.Unlock()
	return hw
}

// ListInstalled scans settings.RuntimesDir and configured per-engine runtime dirs for installed runtimes.
func (m *Manager) ListInstalled(engineID string) []InstalledRuntime {
	wantEng := ""
	if strings.TrimSpace(engineID) != "" {
		wantEng = config.NormalizeEngine(engineID)
	}
	baseSpecs := m.allBaseDirs()
	if len(baseSpecs) == 0 {
		return nil
	}

	seenDirs := map[string]bool{}
	seenBinaries := map[string]bool{}
	var out []InstalledRuntime
	addCandidate := func(dir, baseDir, hintEngine string) bool {
		clean := filepath.Clean(dir)
		key := strings.ToLower(clean)
		if seenDirs[key] {
			return false
		}
		seenDirs[key] = true
		rt, ok := inspectInstalledDir(clean, baseDir, hintEngine)
		if !ok {
			return false
		}
		binKey := strings.ToLower(filepath.Clean(rt.BinaryPath))
		if seenBinaries[binKey] {
			return false
		}
		seenBinaries[binKey] = true
		if wantEng != "" && rt.Engine != wantEng {
			return true
		}
		out = append(out, rt)
		return true
	}

	// Inspect each baseDir first so a direct engine build folder (e.g. basalt-v0.12.0/ with bin/basalt.exe
	// or strata-probe/control/ with strata.py + bin/strata.cmd) is never duplicated by scanning its child bin/.
	engineRoots := map[string]bool{}
	for _, spec := range baseSpecs {
		cleanBase := filepath.Clean(spec.dir)
		if addCandidate(cleanBase, cleanBase, spec.engine) {
			engineRoots[strings.ToLower(cleanBase)] = true
		}
	}

	// Scan child directories across all container base dirs (e.g. engines/llama-*, engines/basalt-*, engines/strata-*).
	for _, spec := range baseSpecs {
		if engineRoots[strings.ToLower(filepath.Clean(spec.dir))] {
			continue
		}
		entries, err := os.ReadDir(spec.dir)
		if err != nil {
			continue
		}
		for _, e := range entries {
			if !e.IsDir() || strings.HasPrefix(e.Name(), ".") {
				continue
			}
			cand := filepath.Join(spec.dir, e.Name())
			hint := spec.engine
			// Avoid mis-IDing a child folder if it is also registered as another engine's base dir.
			for _, other := range baseSpecs {
				if strings.EqualFold(filepath.Clean(cand), other.dir) {
					hint = other.engine
					break
				}
			}
			addCandidate(cand, spec.dir, hint)
		}
	}

	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Managed != out[j].Managed {
			return out[i].Managed
		}
		if !out[i].InstalledAt.Equal(out[j].InstalledAt) {
			return out[i].InstalledAt.After(out[j].InstalledAt)
		}
		return strings.ToLower(out[i].ID) < strings.ToLower(out[j].ID)
	})
	return out
}

// FindInstalledByID returns a currently discovered runtime matching id.
func (m *Manager) FindInstalledByID(id string) (InstalledRuntime, bool) {
	want := strings.TrimSpace(id)
	if want == "" {
		return InstalledRuntime{}, false
	}
	for _, rt := range m.ListInstalled("") {
		if rt.ID == want {
			return rt, true
		}
	}
	return InstalledRuntime{}, false
}

func inspectInstalledDir(dir, baseDir, hintEngine string) (InstalledRuntime, bool) {
	manifestPath := filepath.Join(dir, manifestFileName)
	var man RuntimeManifest
	hasManifest := false
	if data, err := os.ReadFile(manifestPath); err == nil {
		if json.Unmarshal(data, &man) == nil && man.Engine != "" {
			hasManifest = true
		}
	}

	var eng, binName, binPath string
	findBin := func(candidate string) string {
		for _, p := range []string{filepath.Join(dir, candidate), filepath.Join(dir, "bin", candidate)} {
			if info, statErr := os.Stat(p); statErr == nil && !info.IsDir() {
				return p
			}
		}
		return ""
	}
	if hasManifest {
		eng = config.NormalizeEngine(man.Engine)
		if adapter, err := config.ResolveEngine(eng); err == nil {
			binName = adapter.DefaultBinary()
			binPath = findBin(binName)
			if binPath == "" && eng == config.EngineStrata {
				if p := findBin("strata.py"); p != "" {
					binName = "strata.py"
					binPath = p
				}
			}
		}
	} else {
		for _, adapter := range config.AllEngineAdapters() {
			candBin := adapter.DefaultBinary()
			if p := findBin(candBin); p != "" {
				eng = adapter.Info().ID
				binName = candBin
				binPath = p
				break
			}
			if adapter.Info().ID == config.EngineStrata {
				if p := findBin("strata.py"); p != "" {
					eng = config.EngineStrata
					binName = "strata.py"
					binPath = p
					break
				}
			}
		}
	}
	if binPath == "" {
		return InstalledRuntime{}, false
	}

	baseName := filepath.Base(dir)
	id := baseName
	if filepath.Clean(dir) == filepath.Clean(baseDir) {
		lowBase := strings.ToLower(baseName)
		if lowBase == "engines" || lowBase == "runtimes" {
			if eng != "" && eng != config.EngineLlamaCpp {
				id = "_root_" + sanitizeInstallDirName(eng)
			} else if hintEngine != "" && hintEngine != config.EngineLlamaCpp {
				id = "_root_" + sanitizeInstallDirName(hintEngine)
			} else {
				id = "_root"
			}
		}
	}

	var sizeBytes int64
	_ = filepath.WalkDir(dir, func(_ string, d fs.DirEntry, werr error) error {
		if werr != nil || d.IsDir() {
			return nil
		}
		if info, ierr := d.Info(); ierr == nil {
			sizeBytes += info.Size()
		}
		return nil
	})

	return InstalledRuntime{
		ID:          id,
		Engine:      eng,
		Path:        dir,
		BinaryPath:  binPath,
		BinaryName:  binName,
		Tag:         man.Tag,
		VariantID:   man.VariantID,
		Label:       man.Label,
		Backend:     man.Backend,
		CUDAVersion: man.CUDAVersion,
		Companions:  man.Companions,
		InstalledAt: man.InstalledAt,
		Managed:     hasManifest,
		SizeBytes:   sizeBytes,
	}, true
}

// PreferredRuntimeDir returns the top installed runtime path for engineID, or empty string if none is installed.
func (m *Manager) PreferredRuntimeDir(engineID string) string {
	installed := m.ListInstalled(engineID)
	if len(installed) == 0 {
		return ""
	}
	return installed[0].Path
}

func (m *Manager) shouldFetchLlamaCUDA13Companion() bool {
	m.mu.RLock()
	bp, okB := m.providers[config.EngineBasalt].(*BasaltProvider)
	lp, okL := m.providers[config.EngineLlamaCpp].(*LlamaCppProvider)
	m.mu.RUnlock()
	if !okB || !okL {
		return false
	}
	bBase := strings.TrimRight(strings.TrimSpace(bp.APIBaseURL), "/")
	lBase := strings.TrimRight(strings.TrimSpace(lp.APIBaseURL), "/")
	if bBase != "" && bBase != defaultGitHubAPIBase && (lBase == "" || lBase == defaultGitHubAPIBase) {
		return false
	}
	return true
}

func (m *Manager) findLocalCUDA13SourceDir() string {
	var dirs []string
	for _, rt := range m.ListInstalled(config.EngineLlamaCpp) {
		dirs = append(dirs, rt.Path)
	}
	for _, rt := range m.ListInstalled(config.EngineBasalt) {
		dirs = append(dirs, rt.Path)
	}
	return findLocalCUDA13DLLDir(dirs)
}

// GetCatalog fetches (or returns cached) release variants for engineID, annotated with local install state.
func (m *Manager) GetCatalog(ctx context.Context, engineID string, forceRefresh bool) (*ReleaseCatalog, error) {
	eng := config.NormalizeEngine(engineID)
	m.mu.RLock()
	provider, ok := m.providers[eng]
	cached := m.catalogCache[eng]
	m.mu.RUnlock()
	if !ok {
		return nil, fmt.Errorf("runtime download is not yet supported for engine %q", eng)
	}

	hw := m.Hardware(ctx, forceRefresh)
	if !forceRefresh && cached != nil && time.Since(cached.FetchedAt) < 10*time.Minute &&
		cached.Hardware.PrimaryVendor == hw.PrimaryVendor && cached.Hardware.CUDAVersion == hw.CUDAVersion {
		return m.annotateInstalled(cached), nil
	}

	cat, err := provider.FetchCatalog(ctx, m.metaClient, hw)
	if err != nil {
		return nil, err
	}

	m.mu.Lock()
	m.catalogCache[eng] = cat
	m.mu.Unlock()
	return m.annotateInstalled(cat), nil
}

func (m *Manager) annotateInstalled(cat *ReleaseCatalog) *ReleaseCatalog {
	if cat == nil {
		return nil
	}
	cp := *cat
	cp.Variants = make([]RuntimeVariant, len(cat.Variants))
	copy(cp.Variants, cat.Variants)

	installed := m.ListInstalled(cat.Engine)
	byDir := map[string]InstalledRuntime{}
	for _, rt := range installed {
		byDir[strings.ToLower(filepath.Base(rt.Path))] = rt
	}
	for i := range cp.Variants {
		v := &cp.Variants[i]
		if rt, ok := byDir[strings.ToLower(v.InstallDirName)]; ok {
			v.AlreadyInstalled = true
			v.InstalledPath = rt.Path
		}
	}
	return &cp
}

// GetJob returns a copy of the latest/current runtime installation job, if any.
func (m *Manager) GetJob() *InstallJob {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.activeJob == nil {
		return nil
	}
	cp := *m.activeJob
	return &cp
}

// StartInstall downloads and installs the requested (or recommended) variant in the background.
func (m *Manager) StartInstall(engineID, variantID string) (*InstallJob, error) {
	eng := config.NormalizeEngine(engineID)
	baseDir := m.baseDirForEngine(eng)
	if baseDir == "" {
		return nil, errors.New("runtimes directory is not configured")
	}

	m.mu.Lock()
	if m.activeJob != nil && m.activeJob.Status == "running" {
		m.mu.Unlock()
		return nil, errors.New("a runtime installation is already in progress")
	}
	m.mu.Unlock()

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	cat, err := m.GetCatalog(ctx, eng, false)
	cancel()
	if err != nil {
		return nil, err
	}

	var chosen *RuntimeVariant
	wantID := strings.TrimSpace(variantID)
	if wantID == "" {
		wantID = cat.RecommendedID
	}
	for i := range cat.Variants {
		if cat.Variants[i].ID == wantID {
			v := cat.Variants[i]
			chosen = &v
			break
		}
	}
	if chosen == nil {
		return nil, fmt.Errorf("variant %q not found in %s release %s", wantID, eng, cat.Tag)
	}

	adapter, err := config.ResolveEngine(eng)
	if err != nil {
		return nil, err
	}
	expectedBin := adapter.DefaultBinary()

	if eng == config.EngineBasalt && isWindowsZipAsset(chosen.PrimaryAsset.Name) && len(chosen.CompanionAssets) == 0 && m.shouldFetchLlamaCUDA13Companion() {
		if m.findLocalCUDA13SourceDir() == "" {
			lctx, lcancel := context.WithTimeout(context.Background(), 10*time.Second)
			llamaCat, lerr := m.GetCatalog(lctx, config.EngineLlamaCpp, false)
			lcancel()
			if lerr == nil {
				if comp, cudaVer, ok := findCUDA13CompanionFromCatalog(llamaCat); ok {
					chosen.CompanionAssets = append(chosen.CompanionAssets, comp)
					chosen.TotalSize += comp.Size
					chosen.CUDAVersion = cudaVer
					chosen.Label += " + CUDA 13 DLLs"
				}
			}
		}
	}

	totalFiles := 1 + len(chosen.CompanionAssets)
	now := time.Now()
	jobCtx, jobCancel := context.WithCancel(context.Background())
	job := &InstallJob{
		JobID:      fmt.Sprintf("rt-%d", now.UnixMilli()),
		Engine:     eng,
		Tag:        chosen.Tag,
		VariantID:  chosen.ID,
		Label:      chosen.Label,
		Status:     "running",
		Phase:      "Preparing download...",
		FileCount:  totalFiles,
		BytesTotal: chosen.TotalSize,
		StartedAt:  now,
	}

	m.mu.Lock()
	m.activeJob = job
	m.activeCancel = jobCancel
	cp := *job
	m.mu.Unlock()

	go m.runInstall(jobCtx, jobCancel, job, baseDir, expectedBin, *chosen)
	return &cp, nil
}

// CancelInstall aborts an in-flight runtime download/install job.
func (m *Manager) CancelInstall() error {
	m.mu.Lock()
	cancel := m.activeCancel
	running := m.activeJob != nil && m.activeJob.Status == "running"
	m.mu.Unlock()
	if !running || cancel == nil {
		return errors.New("no runtime installation is currently running")
	}
	cancel()
	return nil
}

func (m *Manager) updateJob(fn func(j *InstallJob)) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.activeJob != nil {
		fn(m.activeJob)
	}
}

func (m *Manager) runInstall(ctx context.Context, cancel context.CancelFunc, _ *InstallJob, baseDir, expectedBin string, variant RuntimeVariant) {
	defer cancel()

	finishErr := func(err error) {
		m.updateJob(func(j *InstallJob) {
			j.CompletedAt = time.Now()
			if errors.Is(err, context.Canceled) {
				j.Status = "cancelled"
				j.Phase = "Cancelled"
				j.Error = "cancelled"
			} else {
				j.Status = "failed"
				j.Phase = "Failed"
				j.Error = err.Error()
			}
		})
	}

	if err := os.MkdirAll(baseDir, 0o755); err != nil {
		finishErr(fmt.Errorf("create runtimes dir %s: %w", baseDir, err))
		return
	}

	tmpWork, err := os.MkdirTemp(baseDir, ".staging-rt-*")
	if err != nil {
		finishErr(fmt.Errorf("create staging dir: %w", err))
		return
	}
	defer func() { _ = os.RemoveAll(tmpWork) }()

	stageExtract := filepath.Join(tmpWork, "extract")
	if err := os.MkdirAll(stageExtract, 0o755); err != nil {
		finishErr(err)
		return
	}

	allAssets := append([]ReleaseAsset{variant.PrimaryAsset}, variant.CompanionAssets...)
	downloadedPaths := make([]string, 0, len(allAssets))
	var completedBytes int64

	for idx, asset := range allAssets {
		m.updateJob(func(j *InstallJob) {
			j.Phase = fmt.Sprintf("Downloading %s (%d/%d)...", asset.Name, idx+1, len(allAssets))
			j.CurrentFile = asset.Name
			j.FileIndex = idx + 1
		})
		dstFile := filepath.Join(tmpWork, filepath.Base(asset.Name))
		n, dlErr := m.downloadFile(ctx, asset.URL, dstFile, func(fileBytes int64) {
			m.updateJob(func(j *InstallJob) {
				j.BytesDownloaded = completedBytes + fileBytes
				if j.BytesTotal > 0 {
					pct := int((j.BytesDownloaded * 100) / j.BytesTotal)
					if pct > 99 {
						pct = 99
					}
					j.Percent = pct
				}
			})
		})
		if dlErr != nil {
			finishErr(dlErr)
			return
		}
		completedBytes += n
		downloadedPaths = append(downloadedPaths, dstFile)
	}

	if len(downloadedPaths) == 0 {
		finishErr(errors.New("no runtime archives downloaded"))
		return
	}

	m.updateJob(func(j *InstallJob) {
		j.Phase = fmt.Sprintf("Extracting %s (1/%d)...", filepath.Base(downloadedPaths[0]), len(downloadedPaths))
		j.CurrentFile = filepath.Base(downloadedPaths[0])
	})
	if err := extractArchive(downloadedPaths[0], stageExtract, expectedBin, false); err != nil {
		finishErr(err)
		return
	}

	binDir := ""
	for _, candDir := range []string{stageExtract, filepath.Join(stageExtract, "bin")} {
		if info, statErr := os.Stat(filepath.Join(candDir, expectedBin)); statErr == nil && !info.IsDir() {
			binDir = candDir
			break
		}
	}
	if binDir == "" {
		finishErr(fmt.Errorf("extracted archive did not contain %s", expectedBin))
		return
	}

	for idx, archivePath := range downloadedPaths[1:] {
		if ctx.Err() != nil {
			finishErr(ctx.Err())
			return
		}
		m.updateJob(func(j *InstallJob) {
			j.Phase = fmt.Sprintf("Extracting %s (%d/%d)...", filepath.Base(archivePath), idx+2, len(downloadedPaths))
			j.CurrentFile = filepath.Base(archivePath)
		})
		if err := extractArchive(archivePath, binDir, expectedBin, true); err != nil {
			finishErr(err)
			return
		}
	}

	companions := make([]string, 0, len(variant.CompanionAssets)+1)
	for _, c := range variant.CompanionAssets {
		companions = append(companions, c.Name)
	}
	cudaVer := variant.CUDAVersion
	if variant.Engine == config.EngineBasalt && isWindowsZipAsset(variant.PrimaryAsset.Name) && !hasAllCUDA13DLLs(binDir) {
		if srcDir := m.findLocalCUDA13SourceDir(); srcDir != "" {
			m.updateJob(func(j *InstallJob) {
				j.Phase = "Bundling local CUDA 13 DLLs..."
			})
			if copied, cerr := copyCUDA13DLLs(srcDir, binDir); cerr == nil && len(copied) > 0 {
				companions = append(companions, "local-cuda-13-dlls")
				if cudaVer == "" {
					cudaVer = "13"
				}
			}
		}
	}

	if variant.Engine == config.EngineStrata {
		bridgePath := filepath.Join(stageExtract, config.StrataForegroundBridgeFile)
		if err := os.WriteFile(bridgePath, []byte(config.StrataForegroundBridgeScript), 0o644); err != nil {
			finishErr(fmt.Errorf("write strata foreground launcher: %w", err))
			return
		}
	}

	label := strings.TrimSpace(variant.Label)
	if variant.Engine == config.EngineBasalt && cudaVer != "" && label != "" && !strings.Contains(strings.ToUpper(label), "CUDA") {
		label = label + " · CUDA " + cudaVer
	}
	manifest := RuntimeManifest{
		Engine:       variant.Engine,
		Tag:          variant.Tag,
		VariantID:    variant.ID,
		Label:        label,
		Backend:      variant.Backend,
		CUDAVersion:  cudaVer,
		PrimaryAsset: variant.PrimaryAsset.Name,
		Companions:   companions,
		InstalledAt:  time.Now(),
	}
	if b, err := json.MarshalIndent(manifest, "", "  "); err == nil {
		_ = os.WriteFile(filepath.Join(stageExtract, manifestFileName), b, 0o644)
	}

	destDir := filepath.Join(baseDir, variant.InstallDirName)
	backupDir := ""
	if _, err := os.Stat(destDir); err == nil {
		backupDir = filepath.Join(tmpWork, "old-backup")
		if err := os.Rename(destDir, backupDir); err != nil {
			finishErr(fmt.Errorf("cannot replace existing runtime at %s (is it running?): %w", destDir, err))
			return
		}
	}
	if err := os.Rename(stageExtract, destDir); err != nil {
		if backupDir != "" {
			_ = os.Rename(backupDir, destDir)
		}
		finishErr(fmt.Errorf("finalize runtime at %s: %w", destDir, err))
		return
	}

	if fileExistsNonDir(filepath.Join(destDir, "uv.lock")) {
		if uvBin := findUVExecutable(); uvBin != "" {
			m.updateJob(func(j *InstallJob) {
				j.Phase = "Syncing Python environment (uv sync)..."
			})
			uvCmd := exec.CommandContext(ctx, uvBin, "sync", "--frozen")
			uvCmd.Dir = destDir
			hideWindow(uvCmd)
			if out, uerr := uvCmd.CombinedOutput(); uerr != nil {
				// Fallback to unlocked uv sync if frozen fails; keep binary install successful either way.
				uvCmd2 := exec.CommandContext(ctx, uvBin, "sync")
				uvCmd2.Dir = destDir
				hideWindow(uvCmd2)
				if out2, uerr2 := uvCmd2.CombinedOutput(); uerr2 != nil {
					_ = out
					_ = out2
				}
			}
		}
	}

	m.updateJob(func(j *InstallJob) {
		j.Status = "completed"
		j.Phase = "Installed"
		j.Percent = 100
		j.BytesDownloaded = j.BytesTotal
		j.InstalledPath = destDir
		j.CompletedAt = time.Now()
	})
}

func (m *Manager) downloadFile(ctx context.Context, url, dstPath string, onProgress func(int64)) (int64, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return 0, err
	}
	req.Header.Set("User-Agent", "LlamaWatcher")
	if tok := firstEnv("GITHUB_TOKEN", "GH_TOKEN"); tok != "" && strings.Contains(url, "github.com") {
		req.Header.Set("Authorization", "Bearer "+tok)
	}

	resp, err := m.dlClient.Do(req)
	if err != nil {
		return 0, fmt.Errorf("download %s: %w", filepath.Base(dstPath), err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return 0, fmt.Errorf("download %s returned HTTP %d", filepath.Base(dstPath), resp.StatusCode)
	}

	out, err := os.Create(dstPath)
	if err != nil {
		return 0, err
	}
	defer out.Close()

	buf := make([]byte, 64*1024)
	var written int64
	lastReport := time.Now()
	for {
		if ctx.Err() != nil {
			return written, ctx.Err()
		}
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			if _, werr := out.Write(buf[:n]); werr != nil {
				return written, werr
			}
			written += int64(n)
			if onProgress != nil && (time.Since(lastReport) >= 120*time.Millisecond || rerr == io.EOF) {
				onProgress(written)
				lastReport = time.Now()
			}
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			return written, rerr
		}
	}
	return written, nil
}

// DeleteInstalled removes a managed runtime folder inside configured runtimes directories unless it is currently active.
func (m *Manager) DeleteInstalled(id, activeWorkingDir string) error {
	cleanID := strings.TrimSpace(id)
	if cleanID == "" || cleanID == "." || cleanID == ".." || strings.HasPrefix(cleanID, "_root") || strings.ContainsAny(cleanID, `/\`) {
		return fmt.Errorf("invalid runtime id %q", id)
	}
	baseSpecs := m.allBaseDirs()
	if len(baseSpecs) == 0 {
		return errors.New("runtimes directory is not configured")
	}

	var target string
	if rt, ok := m.FindInstalledByID(cleanID); ok {
		target = filepath.Clean(rt.Path)
	} else {
		baseDir := m.runtimesDir()
		if baseDir != "" {
			target = filepath.Clean(filepath.Join(filepath.Clean(baseDir), cleanID))
		}
	}
	if target == "" {
		return fmt.Errorf("runtime %q not found", id)
	}

	insideBase := false
	for _, spec := range baseSpecs {
		cleanBase := filepath.Clean(spec.dir)
		if target != cleanBase && strings.HasPrefix(target, cleanBase+string(filepath.Separator)) {
			insideBase = true
			break
		}
	}
	if !insideBase {
		return fmt.Errorf("runtime path escapes runtimes directory")
	}
	if activeWorkingDir != "" && filepath.Clean(activeWorkingDir) == target {
		return errors.New("cannot delete the runtime currently in use by the active server")
	}
	info, err := os.Stat(target)
	if err != nil {
		return err
	}
	if !info.IsDir() {
		return fmt.Errorf("%s is not a directory", target)
	}
	return os.RemoveAll(target)
}
