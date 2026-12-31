package runner

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"sync"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
	"github.com/adowdy/llamawatcher/internal/secrets"
)

func (m *Manager) startPairInternal(appCfg config.AppConfig, rc config.RunConfig, restartCount int) error {
	isShared := rc.IsSharedPair()
	plannerPort, err := pickFreeLoopbackPort(18082, rc.Port)
	if err != nil {
		return fmt.Errorf("allocate internal planner port: %w", err)
	}

	var subPort int
	var plannerPrev, compPrev config.CommandPreview
	if isShared {
		subPort = plannerPort
		plannerPrev = config.BuildCommand(appCfg, rc.PlannerInternalRunConfig(plannerPort))
		compPrev = plannerPrev
	} else {
		prefSubPort := 18083
		if rc.Companion != nil && rc.Companion.Port > 0 {
			prefSubPort = rc.Companion.Port
		}
		subPort, err = pickFreeLoopbackPort(prefSubPort, plannerPort)
		if err != nil {
			return fmt.Errorf("allocate internal subagent port: %w", err)
		}
		if subPort == rc.Port {
			subPort, err = pickFreeLoopbackPort(0, plannerPort)
			if err != nil {
				return fmt.Errorf("allocate non-conflicting internal subagent port: %w", err)
			}
		}
		plannerPrev, compPrev = config.BuildPairPreviews(appCfg, rc, plannerPort, subPort)
	}

	pubPreview := config.BuildCommand(appCfg, rc)
	var launchErrs []string
	launchErrs = append(launchErrs, plannerPrev.LaunchErrors...)
	if !isShared {
		for _, e := range compPrev.LaunchErrors {
			launchErrs = append(launchErrs, fmt.Sprintf("[%s] %s", rc.CompanionAlias(), e))
		}
	}
	if len(launchErrs) > 0 {
		msg := launchErrs[0]
		m.mu.Lock()
		m.status.State = StateStopped
		m.status.LastError = msg
		st := m.status
		m.mu.Unlock()
		m.appendLog("watcher", "Pair launch blocked: "+msg)
		m.notifyStatus(st)
		return errors.New(msg)
	}

	for _, w := range plannerPrev.Warnings {
		m.appendLog("watcher", fmt.Sprintf("[%s] Warning: %s", rc.PlannerAlias(), w))
	}
	if !isShared {
		for _, w := range compPrev.Warnings {
			m.appendLog("watcher", fmt.Sprintf("[%s] Warning: %s", rc.CompanionAlias(), w))
		}
	}

	m.mu.RLock()
	secStore := m.secretStore
	secRunDir := m.secretRunDir
	m.mu.RUnlock()

	var tempFiles []string
	failLaunch := func(err error) error {
		secrets.CleanupFiles(tempFiles)
		msg := err.Error()
		m.mu.Lock()
		m.status.State = StateStopped
		m.status.LastError = msg
		st := m.status
		m.mu.Unlock()
		m.appendLog("watcher", "Pair launch blocked: "+msg)
		m.notifyStatus(st)
		return err
	}

	expectedAPIKey, keyTempFiles, err := resolvePairAPIKey(rc, secStore, secRunDir)
	tempFiles = append(tempFiles, keyTempFiles...)
	if err != nil {
		return failLaunch(err)
	}

	resolvePreview := func(prev config.CommandPreview) ([]string, map[string]string, error) {
		execArgs := make([]string, len(prev.Args))
		copy(execArgs, prev.Args)
		for i, a := range execArgs {
			res, created, rerr := secrets.ResolveString(a, secStore, secRunDir)
			tempFiles = append(tempFiles, created...)
			if rerr != nil {
				return nil, nil, rerr
			}
			execArgs[i] = res
		}
		var execEnv map[string]string
		if len(prev.Env) > 0 {
			execEnv = make(map[string]string, len(prev.Env))
			for k, v := range prev.Env {
				res, created, rerr := secrets.ResolveString(v, secStore, secRunDir)
				tempFiles = append(tempFiles, created...)
				if rerr != nil {
					return nil, nil, rerr
				}
				execEnv[k] = res
			}
		}
		return execArgs, execEnv, nil
	}

	plannerArgs, plannerEnv, err := resolvePreview(plannerPrev)
	if err != nil {
		return failLaunch(err)
	}
	var compArgs []string
	var compEnv map[string]string
	if !isShared {
		compArgs, compEnv, err = resolvePreview(compPrev)
		if err != nil {
			return failLaunch(err)
		}
	}

	plannerBackend := pairBackendConfig{
		Alias:     rc.PlannerAlias(),
		Engine:    plannerPrev.Engine,
		BaseURL:   plannerPrev.EndpointURL,
		HealthURL: plannerPrev.HealthURL,
		ModelHint: rc.Model,
	}
	subagentBackend := pairBackendConfig{
		Alias:     rc.CompanionAlias(),
		Engine:    compPrev.Engine,
		BaseURL:   compPrev.EndpointURL,
		HealthURL: compPrev.HealthURL,
	}
	if isShared && rc.SubagentProfile != nil {
		plannerBackend.ReasoningEffort = strings.TrimSpace(rc.SubagentProfile.PlannerEffort)
		subagentBackend.ModelHint = rc.Model
		subagentBackend.ReasoningEffort = strings.TrimSpace(rc.SubagentProfile.ReasoningEffort)
		subagentBackend.ReasoningBudgetTokens = rc.SubagentProfile.ReasoningBudgetTokens
	} else if rc.Companion != nil {
		subagentBackend.ModelHint = rc.Companion.Model
	}

	// Start the unified Pair Mux proxy FIRST so port conflicts on :8082 fail cleanly before loading VRAM.
	mux, err := startPairMux(rc.Host, rc.Port, expectedAPIKey, plannerBackend, subagentBackend)
	if err != nil {
		return failLaunch(err)
	}

	buildCmd := func(prev config.CommandPreview, execArgs []string, execEnv map[string]string) (*exec.Cmd, io.ReadCloser, io.ReadCloser, error) {
		cmd := exec.Command(prev.ExePath, execArgs...)
		if prev.WorkingDir != "" {
			cmd.Dir = prev.WorkingDir
		}
		configureCmd(cmd)
		if len(execEnv) > 0 {
			env := os.Environ()
			for k, v := range execEnv {
				env = append(env, fmt.Sprintf("%s=%s", k, v))
			}
			cmd.Env = env
		}
		outP, err := cmd.StdoutPipe()
		if err != nil {
			return nil, nil, nil, err
		}
		errP, err := cmd.StderrPipe()
		if err != nil {
			return nil, nil, nil, err
		}
		return cmd, outP, errP, nil
	}

	plannerCmd, pOut, pErr, err := buildCmd(plannerPrev, plannerArgs, plannerEnv)
	if err != nil {
		mux.Close()
		return failLaunch(fmt.Errorf("planner pipes: %w", err))
	}

	authDesc := "open"
	if expectedAPIKey != "" {
		authDesc = "API-key protected"
	}
	if isShared {
		m.appendLog("watcher", fmt.Sprintf("Shared-Weights Pair Mux listening on %s (%s; aliases: %s + %s [reasoning_effort=%s])",
			mux.Addr(), authDesc, rc.PlannerAlias(), rc.CompanionAlias(), subagentBackend.ReasoningEffort))
	} else {
		m.appendLog("watcher", fmt.Sprintf("Pair Mux listening on %s (%s; aliases: %s + %s)",
			mux.Addr(), authDesc, rc.PlannerAlias(), rc.CompanionAlias()))
	}
	m.appendLog("watcher", fmt.Sprintf("Starting [%s] (%s): %s", rc.PlannerAlias(), plannerPrev.Engine, secrets.RedactCommandLine(plannerPrev.CommandLine)))
	if err := plannerCmd.Start(); err != nil {
		mux.Close()
		return failLaunch(fmt.Errorf("start planner %s: %w", plannerPrev.ExePath, err))
	}
	plannerHandle, _ := attachStartedProcess(plannerCmd, rc.Priority)

	ctx, cancel := context.WithCancel(context.Background())
	now := time.Now()
	proc := &activeProc{
		cmd:                plannerCmd,
		osHandle:           plannerHandle,
		isSharedPair:       isShared,
		companionDone:      make(chan error, 1),
		pairMux:            mux,
		plannerHealthURL:   plannerPrev.HealthURL,
		companionHealthURL: compPrev.HealthURL,
		cancel:             cancel,
		done:               make(chan struct{}),
		cfg:                rc,
		preview:            pubPreview,
		tempFiles:          tempFiles,
		startedAt:          now,
	}

	var startCompanion func() error
	var pipeWG sync.WaitGroup
	if !isShared {
		compEngine := compPrev.Engine
		compAlias := rc.CompanionAlias()
		startCompanion = func() error {
			compCmd, cOut, cErr, err := buildCmd(compPrev, compArgs, compEnv)
			if err != nil {
				return fmt.Errorf("subagent pipes: %w", err)
			}
			m.mu.Lock()
			if m.proc != proc || proc.stopReq || ctx.Err() != nil {
				m.mu.Unlock()
				_ = cOut.Close()
				_ = cErr.Close()
				return context.Canceled
			}
			m.mu.Unlock()

			m.appendLog("watcher", fmt.Sprintf("Planner [%s] ready; starting [%s] (%s): %s",
				rc.PlannerAlias(), compAlias, compEngine, secrets.RedactCommandLine(compPrev.CommandLine)))
			if err := compCmd.Start(); err != nil {
				return fmt.Errorf("start subagent %s: %w", compPrev.ExePath, err)
			}
			compHandle, _ := attachStartedProcess(compCmd, rc.Priority)

			m.mu.Lock()
			if m.proc != proc || proc.stopReq || ctx.Err() != nil {
				m.mu.Unlock()
				compHandle.forceKill()
				_ = compCmd.Wait()
				compHandle.close()
				return context.Canceled
			}
			proc.companionCmd = compCmd
			proc.companionOSHandle = compHandle
			proc.companionStarted = true
			m.status.CompanionPID = compCmd.Process.Pid
			m.status.CompanionEngine = compEngine
			st := m.status
			m.mu.Unlock()
			m.notifyStatus(st)

			cTag := "[" + compAlias + "] "
			pipeWG.Add(2)
			go func() { defer pipeWG.Done(); m.readStreamWithPrefix("stdout", cTag, cOut) }()
			go func() { defer pipeWG.Done(); m.readStreamWithPrefix("stderr", cTag, cErr) }()
			go func() { proc.companionDone <- compCmd.Wait() }()
			return nil
		}
	}

	healthDetail := fmt.Sprintf("Loading pair (%s: loading, %s: waiting for %s)", rc.PlannerAlias(), rc.CompanionAlias(), rc.PlannerAlias())
	if isShared {
		healthDetail = fmt.Sprintf("Loading shared-weights pair (%s + %s)", rc.PlannerAlias(), rc.CompanionAlias())
	}

	m.mu.Lock()
	m.proc = proc
	m.status = Status{
		State:            StateStarting,
		Engine:           plannerPrev.Engine,
		ActiveConfigID:   rc.ID,
		ActiveConfigName: rc.Name,
		PID:              plannerCmd.Process.Pid,
		IsPair:           true,
		PairAliases:      []string{rc.PlannerAlias(), rc.CompanionAlias()},
		StartedAt:        now,
		CommandLine:      pubPreview.CommandLine,
		BindHost:         rc.Host,
		Port:             rc.Port,
		EndpointURL:      pubPreview.EndpointURL,
		HealthURL:        pubPreview.HealthURL,
		HealthDetail:     healthDetail,
		RestartCount:     restartCount,
	}
	st := m.status
	m.mu.Unlock()
	m.notifyStatus(st)

	if isShared {
		pipeWG.Add(2)
		go func() { defer pipeWG.Done(); m.readStream("stdout", pOut) }()
		go func() { defer pipeWG.Done(); m.readStream("stderr", pErr) }()
	} else {
		pipeWG.Add(2)
		pTag := "[" + rc.PlannerAlias() + "] "
		go func() { defer pipeWG.Done(); m.readStreamWithPrefix("stdout", pTag, pOut) }()
		go func() { defer pipeWG.Done(); m.readStreamWithPrefix("stderr", pTag, pErr) }()
	}

	plannerDone := make(chan error, 1)
	go func() { plannerDone <- plannerCmd.Wait() }()
	go m.pollPairHealth(ctx, proc, appCfg, startCompanion, plannerDone)
	go m.waitPairProcesses(proc, &pipeWG, plannerDone)
	return nil
}

func resolvePairAPIKey(rc config.RunConfig, secStore *secrets.Store, secRunDir string) (string, []string, error) {
	raw, isFile := config.ExtractPairAPIKeyRaw(rc)
	if raw == "" {
		return "", nil, nil
	}
	if isFile {
		if strings.Contains(raw, "${secret_file:") {
			inMemExpr := strings.ReplaceAll(raw, "${secret_file:", "${secret:")
			val, created, err := secrets.ResolveString(inMemExpr, secStore, secRunDir)
			return strings.TrimSpace(val), created, err
		}
		val, err := readTrimmedKeyFile(raw)
		return val, nil, err
	}
	val, created, err := secrets.ResolveString(raw, secStore, secRunDir)
	return strings.TrimSpace(val), created, err
}

func (m *Manager) pollPairHealth(ctx context.Context, proc *activeProc, appCfg config.AppConfig, startCompanion func() error, plannerDone <-chan error) {
	interval := time.Duration(appCfg.Defaults.HealthIntervalMs) * time.Millisecond
	if interval < 500*time.Millisecond {
		interval = 2 * time.Second
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	probe := func(healthURL string) (ready bool, code int) {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, healthURL, nil)
		if err != nil {
			return false, 0
		}
		resp, err := m.httpClient.Do(req)
		if err != nil {
			return false, 0
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
		return resp.StatusCode == http.StatusOK, resp.StatusCode
	}

	isShared := proc.isSharedPair
	companionLaunched := isShared
	companionLaunchFailed := false

	checkOnce := func() {
		pOK, pCode := probe(proc.plannerHealthURL)
		// Stagger Dual-Model Pair startup: wait for [planner] to pass /health AND remain alive
		// briefly before launching [subagent], avoiding simultaneous host-RAM load spikes (e.g.
		// Basalt's ram-reserve-mib check racing with llama-server loading weights into RAM).
		if !isShared && !companionLaunched && !companionLaunchFailed && pOK {
			select {
			case <-ctx.Done():
				return
			case <-proc.done:
				return
			case <-time.After(200 * time.Millisecond):
			}
			// Re-verify planner is still alive and healthy before starting subagent.
			if proc.cmd.ProcessState != nil {
				return
			}
			if pOKAgain, _ := probe(proc.plannerHealthURL); !pOKAgain {
				pOK = false
			} else if startCompanion != nil {
				if err := startCompanion(); err != nil {
					if !errors.Is(err, context.Canceled) {
						companionLaunchFailed = true
						m.appendLog("watcher", fmt.Sprintf("Failed to start [%s]: %v", proc.cfg.CompanionAlias(), err))
						m.mu.Lock()
						if m.proc == proc && !proc.stopReq {
							m.status.LastError = err.Error()
							m.status.HealthDetail = fmt.Sprintf("Subagent launch failed: %v", err)
						}
						st := m.status
						m.mu.Unlock()
						m.notifyStatus(st)
						proc.osHandle.terminateGracefully()
					}
					return
				}
				companionLaunched = true
			}
		}

		cOK := false
		cCode := 0
		if isShared {
			cOK, cCode = pOK, pCode
		} else if companionLaunched {
			cOK, cCode = probe(proc.companionHealthURL)
		}
		proc.pairMux.SetHealth(pOK, cOK)
		if pOK || cOK {
			refreshCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
			proc.pairMux.RefreshModels(refreshCtx)
			cancel()
		}

		pAlias := proc.cfg.PlannerAlias()
		cAlias := proc.cfg.CompanionAlias()
		var detail string
		allReady := pOK && cOK && companionLaunched && proc.cmd.ProcessState == nil
		if allReady {
			if isShared {
				detail = fmt.Sprintf("Ready (shared-weights: %s + %s)", pAlias, cAlias)
			} else {
				detail = fmt.Sprintf("Ready (pair: %s + %s)", pAlias, cAlias)
			}
		} else if isShared {
			pState := "loading"
			if pCode > 0 && pCode != http.StatusServiceUnavailable {
				pState = fmt.Sprintf("HTTP %d", pCode)
			}
			detail = fmt.Sprintf("Loading shared-weights pair (%s)", pState)
		} else {
			pState := "loading"
			if pOK {
				pState = "ready"
			} else if pCode > 0 && pCode != http.StatusServiceUnavailable {
				pState = fmt.Sprintf("HTTP %d", pCode)
			}
			cState := "waiting for " + pAlias
			if companionLaunched {
				cState = "loading"
				if cOK {
					cState = "ready"
				} else if cCode > 0 && cCode != http.StatusServiceUnavailable {
					cState = fmt.Sprintf("HTTP %d", cCode)
				}
			}
			detail = fmt.Sprintf("Loading pair (%s: %s, %s: %s)", pAlias, pState, cAlias, cState)
		}

		m.mu.Lock()
		if m.proc != proc || proc.stopReq {
			m.mu.Unlock()
			return
		}
		changed := false
		if allReady {
			if m.status.State != StateHealthy || m.status.HealthDetail != detail {
				m.status.State = StateHealthy
				m.status.HealthDetail = detail
				changed = true
			}
		} else {
			if m.status.State != StateStarting || m.status.HealthDetail != detail {
				m.status.State = StateStarting
				m.status.HealthDetail = detail
				changed = true
			}
		}
		st := m.status
		m.mu.Unlock()

		if changed {
			if st.State == StateHealthy {
				m.appendLog("watcher", fmt.Sprintf("Pair healthy at %s (aliases: %s, %s)", proc.preview.EndpointURL, pAlias, cAlias))
			}
			m.notifyStatus(st)
		}
	}

	_ = plannerDone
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

func (m *Manager) waitPairProcesses(proc *activeProc, pipeWG *sync.WaitGroup, plannerDone <-chan error) {
	var firstErr error
	var failedRole string

	if proc.isSharedPair {
		firstErr = <-plannerDone
		failedRole = proc.cfg.PlannerAlias()
	} else {
		select {
		case err := <-plannerDone:
			firstErr = err
			failedRole = proc.cfg.PlannerAlias()
			m.mu.RLock()
			stopped := proc.stopReq
			cStarted := proc.companionStarted
			cHandle := proc.companionOSHandle
			m.mu.RUnlock()
			if !stopped {
				if cStarted {
					m.appendLog("watcher", fmt.Sprintf("Pair member [%s] exited unexpectedly; stopping [%s] and Pair Mux...", failedRole, proc.cfg.CompanionAlias()))
				} else {
					m.appendLog("watcher", fmt.Sprintf("Pair member [%s] exited before becoming healthy; aborting Pair Mux without starting [%s]", failedRole, proc.cfg.CompanionAlias()))
				}
				proc.pairMux.Close()
				proc.cancel()
				if cHandle != nil {
					cHandle.terminateGracefully()
				}
			}
			if cStarted {
				select {
				case <-proc.companionDone:
				case <-time.After(4 * time.Second):
					if cHandle != nil {
						cHandle.forceKill()
					}
					<-proc.companionDone
				}
			}
		case err := <-proc.companionDone:
			firstErr = err
			failedRole = proc.cfg.CompanionAlias()
			m.mu.RLock()
			stopped := proc.stopReq
			m.mu.RUnlock()
			if !stopped {
				m.appendLog("watcher", fmt.Sprintf("Pair member [%s] exited unexpectedly; stopping [%s] and Pair Mux...", failedRole, proc.cfg.PlannerAlias()))
				proc.pairMux.Close()
				proc.cancel()
				proc.osHandle.terminateGracefully()
			}
			select {
			case <-plannerDone:
			case <-time.After(4 * time.Second):
				proc.osHandle.forceKill()
				<-plannerDone
			}
		}
	}

	pipeWG.Wait()
	proc.pairMux.Close()
	proc.cancel()
	proc.osHandle.close()
	m.mu.RLock()
	cHandle := proc.companionOSHandle
	m.mu.RUnlock()
	if cHandle != nil {
		cHandle.close()
	}
	secrets.CleanupFiles(proc.tempFiles)

	exitCode := 0
	if firstErr != nil {
		var exitErr *exec.ExitError
		if errors.As(firstErr, &exitErr) {
			exitCode = exitErr.ExitCode()
		} else {
			exitCode = -1
		}
	}

	m.mu.Lock()
	wasStopped := proc.stopReq
	cfg := proc.cfg
	restartCount := m.status.RestartCount
	m.proc = nil

	if wasStopped {
		m.status.State = StateStopped
		m.status.PID = 0
		m.status.CompanionPID = 0
		m.status.ExitCode = &exitCode
		m.status.HealthDetail = "Stopped by user"
		m.status.LastError = ""
	} else {
		m.status.State = StateCrashed
		m.status.PID = 0
		m.status.CompanionPID = 0
		m.status.ExitCode = &exitCode
		m.status.HealthDetail = fmt.Sprintf("Pair member [%s] exited unexpectedly (code %d)", failedRole, exitCode)
		if firstErr != nil {
			m.status.LastError = fmt.Sprintf("%s: %v", failedRole, firstErr)
		} else {
			m.status.LastError = fmt.Sprintf("%s exited with code %d", failedRole, exitCode)
		}
	}
	st := m.status
	m.mu.Unlock()

	close(proc.done)
	m.notifyStatus(st)

	if wasStopped {
		m.appendLog("watcher", "Pair stopped cleanly")
		return
	}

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
}
