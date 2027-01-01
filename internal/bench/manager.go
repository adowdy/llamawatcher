package bench

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
	"github.com/adowdy/llamawatcher/internal/gpu"
	"github.com/adowdy/llamawatcher/internal/runner"
)

// Manager orchestrates pluggable benchmark suites and persists comparison history.
type Manager struct {
	mu          sync.RWMutex
	builtins    []Suite
	suites      []Suite
	suiteByID   map[string]Suite
	warnings    []SuiteWarning
	client      *Client
	historyPath     string
	suitesDir       string
	extraSuitesDirs []string
	activeRun       *RunRecord
	activeCanc     context.CancelFunc
	history        []RunRecord
	apiKeyResolver func(rc config.RunConfig) string
}

// SetAPIKeyResolver registers an optional callback that supplies a Bearer API key for benchmark targets
// (e.g. resolving managed ${secret:engine_api_key} references).
func (m *Manager) SetAPIKeyResolver(fn func(rc config.RunConfig) string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.apiKeyResolver = fn
}

func NewManager(historyPath, suitesDir string) *Manager {
	builtins := []Suite{
		&SmokeSuite{},
		&RigorSuite{},
		&FrontierSuite{},
		&DeepContextSuite{},
		&ConcurrentDualSuite{},
		&LlamaBenchySuite{},
		&SACBSuite{},
		&ToolerySuite{},
	}
	m := &Manager{
		builtins:    builtins,
		suiteByID:   make(map[string]Suite),
		client:      NewClient(),
		historyPath: historyPath,
		suitesDir:   suitesDir,
	}
	_ = SeedSampleSuiteIfEmpty(suitesDir)
	_ = m.ReloadSuites()
	_ = m.loadHistory()
	return m
}

// ReloadSuites resets to built-in suites and loads valid *.yaml/*.yml files from all configured suites dirs.
func (m *Manager) ReloadSuites() error {
	dirs := m.AllSuitesDirs()
	custom, warnings, err := LoadCustomSuitesFromDirs(dirs)

	m.mu.Lock()
	defer m.mu.Unlock()
	m.suites = nil
	m.suiteByID = make(map[string]Suite)
	m.warnings = warnings
	for _, s := range m.builtins {
		m.registerLocked(s)
	}
	for _, s := range custom {
		m.registerLocked(s)
	}
	return err
}

// SuitesDir returns the primary configured custom YAML suites directory.
func (m *Manager) SuitesDir() string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.suitesDir
}

// AllSuitesDirs returns the primary suitesDir followed by deduplicated extra suites directories.
func (m *Manager) AllSuitesDirs() []string {
	m.mu.RLock()
	defer m.mu.RUnlock()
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
	add(m.suitesDir)
	for _, extra := range m.extraSuitesDirs {
		add(extra)
	}
	return dirs
}

// SetSuitesDir updates the primary custom suites directory and reloads suites from disk.
func (m *Manager) SetSuitesDir(dir string) error {
	m.mu.Lock()
	m.suitesDir = strings.TrimSpace(dir)
	m.mu.Unlock()
	return m.ReloadSuites()
}

// SetExtraSuitesDirs updates additional custom suites directories and reloads suites from disk.
func (m *Manager) SetExtraSuitesDirs(dirs []string) error {
	m.mu.Lock()
	m.extraSuitesDirs = append([]string(nil), dirs...)
	m.mu.Unlock()
	return m.ReloadSuites()
}

// SetAllSuitesDirs atomically updates primary and extra custom suites directories and reloads once.
func (m *Manager) SetAllSuitesDirs(primary string, extras []string) error {
	m.mu.Lock()
	if strings.TrimSpace(primary) != "" {
		m.suitesDir = strings.TrimSpace(primary)
	}
	m.extraSuitesDirs = append([]string(nil), extras...)
	m.mu.Unlock()
	return m.ReloadSuites()
}

// SuiteWarnings returns per-file parse/validation warnings from the most recent ReloadSuites call.
func (m *Manager) SuiteWarnings() []SuiteWarning {
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make([]SuiteWarning, len(m.warnings))
	copy(out, m.warnings)
	return out
}

// Register adds a benchmark suite (built-in or external wrapper) to the registry.
func (m *Manager) Register(s Suite) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.registerLocked(s)
}

func (m *Manager) registerLocked(s Suite) {
	info := s.Info()
	if _, exists := m.suiteByID[info.ID]; exists {
		return
	}
	m.suites = append(m.suites, s)
	m.suiteByID[info.ID] = s
}

func (m *Manager) ListSuites() []SuiteInfo {
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make([]SuiteInfo, 0, len(m.suites))
	for _, s := range m.suites {
		out = append(out, s.Info())
	}
	return out
}

func (m *Manager) GetState() (active *RunRecord, history []RunRecord) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.activeRun != nil {
		cp := *m.activeRun
		cp.Tasks = slices.Clone(m.activeRun.Tasks)
		active = &cp
	}
	hist := make([]RunRecord, len(m.history))
	copy(hist, m.history)
	return active, hist
}

func (m *Manager) Cancel() error {
	m.mu.Lock()
	cancel := m.activeCanc
	m.mu.Unlock()
	if cancel == nil {
		return errors.New("no benchmark run is currently active")
	}
	cancel()
	return nil
}

func (m *Manager) ClearHistory() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.history = nil
	if m.historyPath == "" {
		return nil
	}
	if err := os.Remove(m.historyPath); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return nil
}

// Start launches either a named suite ID or "all" (sequentially running every registered suite).
func (m *Manager) Start(suiteID string, st runner.Status, rc config.RunConfig, appCfg config.AppConfig) (*RunRecord, error) {
	if st.State != runner.StateHealthy || st.EndpointURL == "" {
		return nil, errors.New("inference server must be healthy before running benchmarks")
	}

	m.mu.Lock()
	if m.activeRun != nil && m.activeRun.Status == "running" {
		m.mu.Unlock()
		return nil, errors.New("a benchmark run is already in progress")
	}

	var toRun []Suite
	var suiteName string
	var suiteCategory string
	var totalTasks int
	if suiteID == "all" {
		for _, s := range m.suites {
			info := s.Info()
			if info.Kind == "external" && info.Available != nil && !*info.Available {
				continue
			}
			if info.Category == "concurrency" {
				continue
			}
			toRun = append(toRun, s)
			totalTasks += info.TaskCount
		}
		suiteName = "Full Benchmark Suite"
		suiteCategory = "rigor"
	} else {
		s, ok := m.suiteByID[suiteID]
		if !ok {
			m.mu.Unlock()
			return nil, fmt.Errorf("unknown benchmark suite %q", suiteID)
		}
		toRun = []Suite{s}
		info := s.Info()
		suiteName = info.Name
		suiteCategory = info.Category
		totalTasks = info.TaskCount
	}

	target := buildTarget(st, rc, appCfg)
	if m.apiKeyResolver != nil {
		if resolved := strings.TrimSpace(m.apiKeyResolver(rc)); resolved != "" {
			target.APIKey = resolved
		}
	}
	runCtx, cancel := context.WithCancel(context.Background())

	now := time.Now()
	run := &RunRecord{
		RunID:         fmt.Sprintf("run-%d", now.UnixMilli()),
		StartedAt:     now,
		Status:        "running",
		SuiteID:       suiteID,
		SuiteName:     suiteName,
		SuiteCategory: suiteCategory,
		Engine:        target.Engine,
		ConfigID:      target.ConfigID,
		ConfigName:    target.ConfigName,
		ConfigHash:    target.ConfigHash,
		RuntimeDir:    target.RuntimeDir,
		EndpointURL:   target.EndpointURL,
		ContextSize:   target.ContextSize,
		ProgressTotal: totalTasks,
		CurrentTask:   "Initializing...",
	}
	m.activeRun = run
	m.activeCanc = cancel
	cp := *run
	m.mu.Unlock()

	go m.execute(runCtx, cancel, run, toRun, target)
	return &cp, nil
}

func (m *Manager) execute(ctx context.Context, cancel context.CancelFunc, run *RunRecord, suites []Suite, target Target) {
	defer cancel()

	// Capture GPU snapshot & advertised model ID without blocking Start().
	snapCtx, snapCancel := context.WithTimeout(ctx, 4*time.Second)
	gpuSnap := gpu.Query(snapCtx)
	if modelID, err := m.client.FetchModelID(snapCtx, target.EndpointURL, target.APIKey); err == nil && modelID != "" {
		target.ModelName = modelID
	}
	snapCancel()

	m.mu.Lock()
	if gpuSnap.Available {
		run.GPUSnapshot = gpuSnap.GPUs
	}
	run.ModelReported = target.ModelName
	m.mu.Unlock()

	var (
		allTasks      []TaskResult
		completedBase int
		runErr        error
	)

	for _, s := range suites {
		if ctx.Err() != nil {
			runErr = ctx.Err()
			break
		}
		info := s.Info()
		tasks, err := s.Run(ctx, m.client, target, func(done, _ int, currentTask string, completed *TaskResult) {
			m.mu.Lock()
			run.ProgressDone = completedBase + done
			run.CurrentTask = fmt.Sprintf("[%s] %s", info.Name, currentTask)
			if completed != nil {
				run.Tasks = append(run.Tasks, *completed)
				run.Summary = ComputeSummary(run.Tasks)
			}
			m.mu.Unlock()
		})
		// In case a suite returned tasks without reporting each via callback:
		m.mu.Lock()
		if len(run.Tasks) < len(allTasks)+len(tasks) {
			run.Tasks = append(allTasks, tasks...)
			run.Summary = ComputeSummary(run.Tasks)
		}
		allTasks = slices.Clone(run.Tasks)
		completedBase += info.TaskCount
		m.mu.Unlock()

		if err != nil {
			runErr = err
			break
		}
	}

	m.mu.Lock()
	run.CompletedAt = time.Now()
	run.CurrentTask = ""
	run.Summary = ComputeSummary(run.Tasks)
	if errors.Is(runErr, context.Canceled) {
		run.Status = "cancelled"
	} else if runErr != nil {
		run.Status = "failed"
		run.Error = runErr.Error()
	} else {
		run.Status = "completed"
	}
	finalCopy := *run
	finalCopy.Tasks = slices.Clone(run.Tasks)
	m.history = append([]RunRecord{finalCopy}, m.history...)
	if len(m.history) > 200 {
		m.history = m.history[:200]
	}
	m.activeCanc = nil
	m.mu.Unlock()

	_ = m.appendHistory(finalCopy)
}

func (m *Manager) loadHistory() error {
	if m.historyPath == "" {
		return nil
	}
	f, err := os.Open(m.historyPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	defer f.Close()

	var loaded []RunRecord
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var rec RunRecord
		if json.Unmarshal([]byte(line), &rec) == nil {
			if rec.Engine == "" {
				rec.Engine = config.EngineLlamaCpp
			}
			if rec.Summary.SpeedTier != nil || rec.Summary.AvgGenTPS > 0 {
				rec.Summary.SpeedTier = NormalizeSpeedTier(rec.Summary.SpeedTier, rec.Summary.AvgGenTPS)
			}
			loaded = append(loaded, rec)
		}
	}
	// Show newest first.
	slices.Reverse(loaded)
	if len(loaded) > 200 {
		loaded = loaded[:200]
	}
	m.history = loaded
	return scanner.Err()
}

func (m *Manager) appendHistory(rec RunRecord) error {
	if m.historyPath == "" {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(m.historyPath), 0o755); err != nil {
		return err
	}
	f, err := os.OpenFile(m.historyPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	b, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	_, err = f.Write(append(b, '\n'))
	return err
}

func buildTarget(st runner.Status, rc config.RunConfig, appCfg config.AppConfig) Target {
	eng := config.NormalizeEngine(rc.Engine)
	adapter, err := config.ResolveEngine(eng)

	runtimeDir := strings.TrimSpace(rc.RuntimeDir)
	if err == nil {
		runtimeDir = adapter.ResolveRuntimeDir(appCfg, rc)
	} else if runtimeDir == "" {
		runtimeDir = strings.TrimSpace(appCfg.Defaults.RuntimeDir)
	}
	sum := sha256.Sum256([]byte(rc.RawYAML))
	hash := hex.EncodeToString(sum[:])[:10]

	ctxSize := 32768
	if err == nil {
		ctxSize = adapter.ExtractContextSize(rc)
	} else {
		for _, key := range []string{"ctx-size", "--ctx-size", "c", "-c"} {
			if v, ok := rc.Args[key]; ok {
				if n, convErr := strconv.Atoi(fmt.Sprint(v)); convErr == nil && n > 0 {
					ctxSize = n
					break
				}
			}
		}
	}

	apiKey := ""
	for _, key := range []string{"api-key", "--api-key"} {
		if v, ok := rc.Args[key]; ok {
			apiKey = strings.TrimSpace(fmt.Sprint(v))
		}
	}
	if apiKey == "" {
		for _, key := range []string{"api-key-file", "--api-key-file"} {
			if v, ok := rc.Args[key]; ok {
				p := strings.TrimSpace(fmt.Sprint(v))
				if p != "" {
					if data, readErr := os.ReadFile(p); readErr == nil {
						lines := strings.Split(strings.TrimSpace(string(data)), "\n")
						if len(lines) > 0 {
							apiKey = strings.TrimSpace(lines[0])
						}
					}
				}
			}
		}
	}

	return Target{
		EndpointURL: st.EndpointURL,
		APIKey:      apiKey,
		Engine:      eng,
		ConfigID:    st.ActiveConfigID,
		ConfigName:  st.ActiveConfigName,
		ConfigHash:  hash,
		RuntimeDir:  runtimeDir,
		ContextSize: ctxSize,
		Args:        rc.Args,
	}
}
