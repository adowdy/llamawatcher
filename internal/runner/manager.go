package runner

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"sync"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
	"github.com/adowdy/llamawatcher/internal/secrets"
)

type State string

const (
	StateStopped  State = "stopped"
	StateStarting State = "starting"
	StateHealthy  State = "healthy"
	StateStopping State = "stopping"
	StateCrashed  State = "crashed"
)

type LogEntry struct {
	Seq       uint64    `json:"seq"`
	Timestamp time.Time `json:"timestamp"`
	Stream    string    `json:"stream"` // stdout | stderr | watcher
	Message   string    `json:"message"`
}

type Status struct {
	State            State     `json:"state"`
	Engine           string    `json:"engine,omitempty"`
	ActiveConfigID   string    `json:"active_config_id,omitempty"`
	ActiveConfigName string    `json:"active_config_name,omitempty"`
	PID              int       `json:"pid,omitempty"`
	StartedAt        time.Time `json:"started_at,omitempty"`
	UptimeSeconds    int64     `json:"uptime_seconds"`
	CommandLine      string    `json:"command_line,omitempty"`
	BindHost         string    `json:"bind_host,omitempty"`
	Port             int       `json:"port,omitempty"`
	EndpointURL      string    `json:"endpoint_url,omitempty"`
	HealthURL        string    `json:"health_url,omitempty"`
	HealthDetail     string    `json:"health_detail,omitempty"`
	LastError        string    `json:"last_error,omitempty"`
	ExitCode         *int      `json:"exit_code,omitempty"`
	RestartCount     int       `json:"restart_count"`
	IsPair           bool      `json:"is_pair,omitempty"`
	PairAliases      []string  `json:"pair_aliases,omitempty"`
	CompanionEngine  string    `json:"companion_engine,omitempty"`
	CompanionPID     int       `json:"companion_pid,omitempty"`
}

type StreamEvent struct {
	Type   string    `json:"type"` // log | status
	Log    *LogEntry `json:"log,omitempty"`
	Status *Status   `json:"status,omitempty"`
}

type activeProc struct {
	cmd                *exec.Cmd
	osHandle           *osProcessHandle
	companionCmd       *exec.Cmd
	companionOSHandle  *osProcessHandle
	isSharedPair       bool
	companionStarted   bool
	companionDone      chan error
	pairMux            *pairMuxServer
	plannerHealthURL   string
	companionHealthURL string
	cancel             context.CancelFunc
	done               chan struct{}
	stopReq            bool
	cfg                config.RunConfig
	preview            config.CommandPreview
	tempFiles          []string
	startedAt          time.Time
}

type Manager struct {
	mu           sync.RWMutex
	appCfg       config.AppConfig
	status       Status
	proc         *activeProc
	logs         []LogEntry
	maxLogs      int
	nextSeq      uint64
	subscribers  map[chan StreamEvent]struct{}
	onStatusHook func(Status)
	onStartHook  func(configID string)
	onStopHook   func()
	onCrashHook  func(CrashEventInfo)
	secretStore  *secrets.Store
	secretRunDir string
	shuttingDown bool
	crashTimes   []time.Time
	httpClient   *http.Client
}

// SetSecretStore configures named secret resolution (${secret:...} / ${secret_file:...}) on process launch.
func (m *Manager) SetSecretStore(store *secrets.Store, runDir string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.secretStore = store
	m.secretRunDir = runDir
}

// CrashEventInfo carries structured details for crash, circuit-breaker, and auto-recovery callbacks.
type CrashEventInfo struct {
	EventType      string // crash | circuit_breaker | recovered
	ConfigID       string
	ConfigName     string
	Engine         string
	ExitCode       int
	RestartAttempt int
	RecentLogLines []string
}

// SetCrashHook registers an optional callback invoked on unexpected exit, circuit breaker trip, or auto-recovery.
func (m *Manager) SetCrashHook(fn func(CrashEventInfo)) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.onCrashHook = fn
}

// SetLifecycleHooks registers optional callbacks for explicit user Start/Stop (not app Shutdown).
func (m *Manager) SetLifecycleHooks(onStart func(configID string), onExplicitStop func()) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.onStartHook = onStart
	m.onStopHook = onExplicitStop
}

func NewManager(appCfg config.AppConfig, onStatus func(Status)) *Manager {
	maxLogs := appCfg.Defaults.LogLines
	if maxLogs <= 0 {
		maxLogs = 1000
	}
	return &Manager{
		appCfg:       appCfg,
		status:       Status{State: StateStopped},
		maxLogs:      maxLogs,
		subscribers:  make(map[chan StreamEvent]struct{}),
		onStatusHook: onStatus,
		httpClient:   &http.Client{Timeout: 2 * time.Second},
	}
}

func (m *Manager) UpdateAppConfig(appCfg config.AppConfig) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.appCfg = appCfg
	if appCfg.Defaults.LogLines > 0 {
		m.maxLogs = appCfg.Defaults.LogLines
	}
}

func (m *Manager) GetStatus() Status {
	m.mu.RLock()
	defer m.mu.RUnlock()
	st := m.status
	if !st.StartedAt.IsZero() && (st.State == StateStarting || st.State == StateHealthy || st.State == StateStopping) {
		st.UptimeSeconds = int64(time.Since(st.StartedAt).Seconds())
	}
	return st
}

func (m *Manager) GetLogs() []LogEntry {
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make([]LogEntry, len(m.logs))
	copy(out, m.logs)
	return out
}

func (m *Manager) ClearLogs() {
	m.mu.Lock()
	m.logs = nil
	m.mu.Unlock()
	m.appendLog("watcher", "Logs cleared")
}

func (m *Manager) Subscribe() (chan StreamEvent, func()) {
	ch := make(chan StreamEvent, 128)
	m.mu.Lock()
	m.subscribers[ch] = struct{}{}
	m.mu.Unlock()

	cancel := func() {
		m.mu.Lock()
		if _, ok := m.subscribers[ch]; ok {
			delete(m.subscribers, ch)
			close(ch)
		}
		m.mu.Unlock()
	}
	return ch, cancel
}

func (m *Manager) Start(rc config.RunConfig) error {
	// Stop any active instance first outside the write lock.
	if m.IsRunning() {
		if err := m.Stop(); err != nil {
			return fmt.Errorf("stop existing process: %w", err)
		}
	}

	m.mu.Lock()
	appCfg := m.appCfg
	m.crashTimes = nil
	m.status.RestartCount = 0
	onStart := m.onStartHook
	m.mu.Unlock()

	err := m.startInternal(appCfg, rc, 0)
	if err == nil && onStart != nil {
		onStart(rc.ID)
	}
	return err
}

func (m *Manager) IsRunning() bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.proc != nil
}

func (m *Manager) startInternal(appCfg config.AppConfig, rc config.RunConfig, restartCount int) error {
	if rc.UsesPairMux() {
		return m.startPairInternal(appCfg, rc, restartCount)
	}
	preview := config.BuildCommand(appCfg, rc)
	if len(preview.LaunchErrors) > 0 {
		msg := preview.LaunchErrors[0]
		m.mu.Lock()
		m.status.State = StateStopped
		m.status.LastError = msg
		st := m.status
		m.mu.Unlock()
		m.appendLog("watcher", "Launch blocked: "+msg)
		m.notifyStatus(st)
		return errors.New(msg)
	}

	for _, w := range preview.Warnings {
		m.appendLog("watcher", "Warning: "+w)
	}

	m.mu.RLock()
	secStore := m.secretStore
	secRunDir := m.secretRunDir
	m.mu.RUnlock()

	execArgs := make([]string, len(preview.Args))
	copy(execArgs, preview.Args)
	var tempFiles []string
	failSecret := func(err error) error {
		secrets.CleanupFiles(tempFiles)
		msg := err.Error()
		m.mu.Lock()
		m.status.State = StateStopped
		m.status.LastError = msg
		st := m.status
		m.mu.Unlock()
		m.appendLog("watcher", "Launch blocked: "+msg)
		m.notifyStatus(st)
		return err
	}
	for i, arg := range execArgs {
		resolved, created, err := secrets.ResolveString(arg, secStore, secRunDir)
		if err != nil {
			return failSecret(err)
		}
		execArgs[i] = resolved
		tempFiles = append(tempFiles, created...)
	}

	var execEnv map[string]string
	if len(preview.Env) > 0 {
		execEnv = make(map[string]string, len(preview.Env))
		for k, v := range preview.Env {
			resolved, created, err := secrets.ResolveString(v, secStore, secRunDir)
			if err != nil {
				return failSecret(err)
			}
			execEnv[k] = resolved
			tempFiles = append(tempFiles, created...)
		}
	}

	ctx, cancel := context.WithCancel(context.Background())
	cmd := exec.Command(preview.ExePath, execArgs...)
	if preview.WorkingDir != "" {
		cmd.Dir = preview.WorkingDir
	}
	configureCmd(cmd)

	if len(execEnv) > 0 {
		env := os.Environ()
		for k, v := range execEnv {
			env = append(env, fmt.Sprintf("%s=%s", k, v))
		}
		cmd.Env = env
	}

	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		cancel()
		secrets.CleanupFiles(tempFiles)
		return fmt.Errorf("stdout pipe: %w", err)
	}
	stderrPipe, err := cmd.StderrPipe()
	if err != nil {
		cancel()
		secrets.CleanupFiles(tempFiles)
		return fmt.Errorf("stderr pipe: %w", err)
	}

	m.appendLog("watcher", fmt.Sprintf("Starting [%s] (%s): %s", rc.ID, preview.Engine, secrets.RedactCommandLine(preview.CommandLine)))
	if err := cmd.Start(); err != nil {
		cancel()
		secrets.CleanupFiles(tempFiles)
		m.mu.Lock()
		m.status.State = StateCrashed
		m.status.LastError = err.Error()
		st := m.status
		m.mu.Unlock()
		m.appendLog("watcher", "Failed to start process: "+err.Error())
		m.notifyStatus(st)
		return fmt.Errorf("start %s: %w", preview.ExePath, err)
	}

	osHandle, _ := attachStartedProcess(cmd, rc.Priority)
	now := time.Now()
	proc := &activeProc{
		cmd:       cmd,
		osHandle:  osHandle,
		cancel:    cancel,
		done:      make(chan struct{}),
		cfg:       rc,
		preview:   preview,
		tempFiles: tempFiles,
		startedAt: now,
	}

	m.mu.Lock()
	m.proc = proc
	m.status = Status{
		State:            StateStarting,
		Engine:           preview.Engine,
		ActiveConfigID:   rc.ID,
		ActiveConfigName: rc.Name,
		PID:              cmd.Process.Pid,
		StartedAt:        now,
		CommandLine:      preview.CommandLine,
		BindHost:         rc.Host,
		Port:             rc.Port,
		EndpointURL:      preview.EndpointURL,
		HealthURL:        preview.HealthURL,
		HealthDetail:     "Waiting for /health",
		RestartCount:     restartCount,
	}
	st := m.status
	m.mu.Unlock()
	m.notifyStatus(st)

	var pipeWG sync.WaitGroup
	pipeWG.Add(2)
	go func() {
		defer pipeWG.Done()
		m.readStream("stdout", stdoutPipe)
	}()
	go func() {
		defer pipeWG.Done()
		m.readStream("stderr", stderrPipe)
	}()

	go m.pollHealth(ctx, proc, appCfg)
	go m.waitProcess(proc, &pipeWG)
	return nil
}

func (m *Manager) Stop() error {
	m.mu.Lock()
	proc := m.proc
	shuttingDown := m.shuttingDown
	onStop := m.onStopHook
	if proc == nil {
		m.mu.Unlock()
		if !shuttingDown && onStop != nil {
			onStop()
		}
		return nil
	}
	proc.stopReq = true
	m.status.State = StateStopping
	m.status.HealthDetail = "Stopping process"
	st := m.status
	m.mu.Unlock()

	if !shuttingDown && onStop != nil {
		onStop()
	}

	m.notifyStatus(st)
	if proc.pairMux != nil {
		m.mu.RLock()
		cCmd := proc.companionCmd
		m.mu.RUnlock()
		if cCmd != nil && cCmd.Process != nil {
			m.appendLog("watcher", fmt.Sprintf("Stopping pair [%s] (planner PID %d, subagent PID %d)...", proc.cfg.ID, proc.cmd.Process.Pid, cCmd.Process.Pid))
		} else {
			m.appendLog("watcher", fmt.Sprintf("Stopping shared-weights pair [%s] (PID %d)...", proc.cfg.ID, proc.cmd.Process.Pid))
		}
		proc.pairMux.Close()
	} else {
		m.appendLog("watcher", fmt.Sprintf("Stopping [%s] (PID %d)...", proc.cfg.ID, proc.cmd.Process.Pid))
	}

	proc.cancel()
	proc.osHandle.terminateGracefully()
	m.mu.RLock()
	cHandle := proc.companionOSHandle
	m.mu.RUnlock()
	if cHandle != nil {
		cHandle.terminateGracefully()
	}

	select {
	case <-proc.done:
		return nil
	case <-time.After(5 * time.Second):
		m.appendLog("watcher", "Graceful stop timed out; forcing termination")
		proc.osHandle.forceKill()
		m.mu.RLock()
		cHandle = proc.companionOSHandle
		m.mu.RUnlock()
		if cHandle != nil {
			cHandle.forceKill()
		}
		select {
		case <-proc.done:
			return nil
		case <-time.After(3 * time.Second):
			return errors.New("timed out waiting for process exit")
		}
	}
}

func (m *Manager) Shutdown() {
	m.mu.Lock()
	m.shuttingDown = true
	m.mu.Unlock()
	_ = m.Stop()
}

func (m *Manager) readStream(stream string, r io.Reader) {
	m.readStreamWithPrefix(stream, "", r)
}

func (m *Manager) readStreamWithPrefix(stream, prefix string, r io.Reader) {
	scanner := bufio.NewScanner(r)
	buf := make([]byte, 0, 64*1024)
	scanner.Buffer(buf, 1024*1024)
	for scanner.Scan() {
		if prefix != "" {
			m.appendLog(stream, prefix+scanner.Text())
		} else {
			m.appendLog(stream, scanner.Text())
		}
	}
}

func (m *Manager) pollHealth(ctx context.Context, proc *activeProc, appCfg config.AppConfig) {
	interval := time.Duration(appCfg.Defaults.HealthIntervalMs) * time.Millisecond
	if interval < 500*time.Millisecond {
		interval = 2 * time.Second
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	checkOnce := func() {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, proc.preview.HealthURL, nil)
		if err != nil {
			return
		}
		resp, err := m.httpClient.Do(req)
		if err != nil {
			return
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()

		m.mu.Lock()
		if m.proc != proc || proc.stopReq {
			m.mu.Unlock()
			return
		}
		changed := false
		switch resp.StatusCode {
		case http.StatusOK:
			var recoveredEv *CrashEventInfo
			if m.status.State != StateHealthy {
				m.status.State = StateHealthy
				m.status.HealthDetail = "Ready (HTTP 200)"
				changed = true
				if m.status.RestartCount > 0 && m.onCrashHook != nil {
					recoveredEv = &CrashEventInfo{
						EventType:      "recovered",
						ConfigID:       proc.cfg.ID,
						ConfigName:     proc.cfg.Name,
						Engine:         proc.preview.Engine,
						RestartAttempt: m.status.RestartCount,
					}
				}
			}
			_ = recoveredEv
		case http.StatusServiceUnavailable:
			if m.status.HealthDetail != "Loading model (HTTP 503)" {
				m.status.State = StateStarting
				m.status.HealthDetail = "Loading model (HTTP 503)"
				changed = true
			}
		default:
			detail := fmt.Sprintf("Health HTTP %d", resp.StatusCode)
			if m.status.HealthDetail != detail {
				m.status.HealthDetail = detail
				changed = true
			}
		}
		st := m.status
		m.mu.Unlock()

		if changed {
			if st.State == StateHealthy {
				m.appendLog("watcher", fmt.Sprintf("Server healthy at %s", proc.preview.EndpointURL))
				if st.RestartCount > 0 {
					m.mu.RLock()
					chook := m.onCrashHook
					m.mu.RUnlock()
					if chook != nil {
						go chook(CrashEventInfo{
							EventType:      "recovered",
							ConfigID:       proc.cfg.ID,
							ConfigName:     proc.cfg.Name,
							Engine:         proc.preview.Engine,
							RestartAttempt: st.RestartCount,
						})
					}
				}
			}
			m.notifyStatus(st)
		}
	}

	checkOnce()
	for {
		select {
		case <-ctx.Done():
			return
		case <-proc.done:
			return
		case <-ticker.C:
			checkOnce()
		}
	}
}

func (m *Manager) waitProcess(proc *activeProc, pipeWG *sync.WaitGroup) {
	pipeWG.Wait()
	err := proc.cmd.Wait()
	proc.cancel()
	proc.osHandle.close()
	secrets.CleanupFiles(proc.tempFiles)

	exitCode := 0
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			exitCode = exitErr.ExitCode()
		} else {
			exitCode = -1
		}
	}

	m.mu.Lock()
	wasStopped := proc.stopReq
	cfg := proc.cfg
	appCfg := m.appCfg
	restartCount := m.status.RestartCount
	m.proc = nil

	if wasStopped {
		m.status.State = StateStopped
		m.status.PID = 0
		m.status.ExitCode = &exitCode
		m.status.HealthDetail = "Stopped by user"
		m.status.LastError = ""
	} else {
		m.status.State = StateCrashed
		m.status.PID = 0
		m.status.ExitCode = &exitCode
		m.status.HealthDetail = fmt.Sprintf("Exited unexpectedly (code %d)", exitCode)
		if err != nil {
			m.status.LastError = err.Error()
		} else {
			m.status.LastError = fmt.Sprintf("process exited with code %d", exitCode)
		}
	}
	st := m.status
	m.mu.Unlock()

	close(proc.done)
	m.notifyStatus(st)

	if wasStopped {
		m.appendLog("watcher", fmt.Sprintf("Process exited cleanly (code %d)", exitCode))
		return
	}

	m.appendLog("watcher", fmt.Sprintf("Process exited unexpectedly (code %d)", exitCode))

	m.mu.RLock()
	chook := m.onCrashHook
	recentLogs := make([]string, 0, 30)
	startIdx := 0
	if len(m.logs) > 30 {
		startIdx = len(m.logs) - 30
	}
	for _, entry := range m.logs[startIdx:] {
		recentLogs = append(recentLogs, entry.Message)
	}
	m.mu.RUnlock()

	if !cfg.AutoRestart {
		if chook != nil {
			go chook(CrashEventInfo{
				EventType:      "crash",
				ConfigID:       cfg.ID,
				ConfigName:     cfg.Name,
				Engine:         proc.preview.Engine,
				ExitCode:       exitCode,
				RestartAttempt: restartCount,
				RecentLogLines: recentLogs,
			})
		}
		return
	}

	// Circuit breaker: allow at most 3 auto-restarts in a 2-minute window.
	now := time.Now()
	m.mu.Lock()
	recent := m.crashTimes[:0]
	for _, t := range m.crashTimes {
		if now.Sub(t) <= 2*time.Minute {
			recent = append(recent, t)
		}
	}
	recent = append(recent, now)
	m.crashTimes = recent
	tripped := len(recent) > 3
	m.mu.Unlock()

	if chook != nil {
		evType := "crash"
		if tripped {
			evType = "circuit_breaker"
		}
		go chook(CrashEventInfo{
			EventType:      evType,
			ConfigID:       cfg.ID,
			ConfigName:     cfg.Name,
			Engine:         proc.preview.Engine,
			ExitCode:       exitCode,
			RestartAttempt: restartCount,
			RecentLogLines: recentLogs,
		})
	}

	if tripped {
		m.appendLog("watcher", "Auto-restart circuit breaker tripped (>3 crashes in 2m)")
		return
	}

	delay := time.Duration(2*(restartCount+1)) * time.Second
	if delay > 15*time.Second {
		delay = 15 * time.Second
	}
	m.appendLog("watcher", fmt.Sprintf("Auto-restarting in %s (attempt %d)...", delay, restartCount+1))
	time.Sleep(delay)

	// Abort auto-restart if user started something else in the meantime.
	if m.IsRunning() {
		return
	}
	_ = m.startInternal(appCfg, cfg, restartCount+1)
}

func (m *Manager) appendLog(stream, msg string) {
	m.mu.Lock()
	m.nextSeq++
	entry := LogEntry{
		Seq:       m.nextSeq,
		Timestamp: time.Now(),
		Stream:    stream,
		Message:   msg,
	}
	m.logs = append(m.logs, entry)
	if len(m.logs) > m.maxLogs {
		m.logs = m.logs[len(m.logs)-m.maxLogs:]
	}
	subs := make([]chan StreamEvent, 0, len(m.subscribers))
	for ch := range m.subscribers {
		subs = append(subs, ch)
	}
	m.mu.Unlock()

	ev := StreamEvent{Type: "log", Log: &entry}
	for _, ch := range subs {
		select {
		case ch <- ev:
		default:
		}
	}
}

func (m *Manager) notifyStatus(st Status) {
	if m.onStatusHook != nil {
		m.onStatusHook(st)
	}
	m.mu.RLock()
	subs := make([]chan StreamEvent, 0, len(m.subscribers))
	for ch := range m.subscribers {
		subs = append(subs, ch)
	}
	m.mu.RUnlock()

	ev := StreamEvent{Type: "status", Status: &st}
	for _, ch := range subs {
		select {
		case ch <- ev:
		default:
		}
	}
}
