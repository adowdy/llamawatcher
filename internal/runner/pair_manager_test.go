package runner

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adowdy/llamawatcher/internal/config"
)

func TestPairHelperProcess(t *testing.T) {
	if os.Getenv("LW_PAIR_TEST_HELPER") != "1" {
		return
	}
	if os.Getenv("LW_PAIR_TEST_MODE") == "exit_fast" {
		time.Sleep(80 * time.Millisecond)
		os.Exit(1)
	}
	time.Sleep(10 * time.Second)
}

func startHelperCmd(t *testing.T, mode string) (*exec.Cmd, *osProcessHandle, chan error) {
	t.Helper()
	cmd := exec.Command(os.Args[0], "-test.run=^TestPairHelperProcess$")
	cmd.Env = append(os.Environ(), "LW_PAIR_TEST_HELPER=1", "LW_PAIR_TEST_MODE="+mode)
	configureCmd(cmd)
	if err := cmd.Start(); err != nil {
		t.Fatalf("start helper cmd: %v", err)
	}
	h, _ := attachStartedProcess(cmd, "normal")
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	return cmd, h, done
}

func TestStaggeredPairLaunchWaitsForPlannerAndBlocksOnEarlyExit(t *testing.T) {
	t.Run("subagent starts only after planner healthy and stays alive", func(t *testing.T) {
		var pCode atomic.Int32
		var cCode atomic.Int32
		pCode.Store(http.StatusServiceUnavailable)
		cCode.Store(http.StatusServiceUnavailable)

		plannerSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(int(pCode.Load()))
		}))
		defer plannerSrv.Close()
		subSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(int(cCode.Load()))
		}))
		defer subSrv.Close()

		appCfg := config.DefaultAppConfig()
		appCfg.Defaults.HealthIntervalMs = 500
		mgr := NewManager(appCfg, nil)

		pCmd, pHandle, pDone := startHelperCmd(t, "sleep")
		defer func() {
			pHandle.forceKill()
			<-pDone
			pHandle.close()
		}()

		mux, err := startPairMux("127.0.0.1", 0, "",
			pairBackendConfig{Alias: "planner", BaseURL: plannerSrv.URL, HealthURL: plannerSrv.URL},
			pairBackendConfig{Alias: "subagent", BaseURL: subSrv.URL, HealthURL: subSrv.URL},
		)
		if err != nil {
			t.Fatal(err)
		}
		defer mux.Close()

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		proc := &activeProc{
			cmd:                pCmd,
			osHandle:           pHandle,
			isSharedPair:       false,
			companionDone:      make(chan error, 1),
			pairMux:            mux,
			plannerHealthURL:   plannerSrv.URL,
			companionHealthURL: subSrv.URL,
			cancel:             cancel,
			done:               make(chan struct{}),
			cfg:                config.RunConfig{ID: "pair-test", Name: "Pair Test", PairAlias: "planner", Companion: &config.CompanionConfig{Alias: "subagent"}},
			preview:            config.CommandPreview{EndpointURL: "http://127.0.0.1:0"},
		}
		mgr.mu.Lock()
		mgr.proc = proc
		mgr.status.State = StateStarting
		mgr.mu.Unlock()

		var subStarts atomic.Int32
		var pipeWG sync.WaitGroup
		startComp := func() error {
			subStarts.Add(1)
			return nil
		}

		go mgr.pollPairHealth(ctx, proc, appCfg, startComp, pDone)

		// While planner is 503, subagent must NOT start.
		time.Sleep(180 * time.Millisecond)
		if subStarts.Load() != 0 {
			t.Fatalf("expected subagent NOT to start while planner is 503, got %d starts", subStarts.Load())
		}
		if got := mgr.GetStatus().State; got != StateStarting {
			t.Fatalf("expected StateStarting while planner 503, got %s", got)
		}

		// Flip planner to 200; subagent should start after settle check, but pair stays StateStarting while subagent is 503.
		pCode.Store(http.StatusOK)
		deadline := time.Now().Add(2 * time.Second)
		for time.Now().Before(deadline) && subStarts.Load() == 0 {
			time.Sleep(25 * time.Millisecond)
		}
		if subStarts.Load() != 1 {
			t.Fatalf("expected subagent to start exactly once after planner healthy, got %d", subStarts.Load())
		}
		if got := mgr.GetStatus().State; got != StateStarting {
			t.Fatalf("expected StateStarting while subagent is still 503, got %s", got)
		}

		// Flip subagent to 200; now pair becomes StateHealthy.
		cCode.Store(http.StatusOK)
		deadline = time.Now().Add(2 * time.Second)
		for time.Now().Before(deadline) && mgr.GetStatus().State != StateHealthy {
			time.Sleep(25 * time.Millisecond)
		}
		if got := mgr.GetStatus().State; got != StateHealthy {
			t.Fatalf("expected StateHealthy once both healthy, got %s (%s)", got, mgr.GetStatus().HealthDetail)
		}

		cancel()
		close(proc.done)
		pipeWG.Wait()
	})

	t.Run("planner exiting right after brief 200 never starts subagent or claims healthy", func(t *testing.T) {
		plannerSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusOK)
		}))
		defer plannerSrv.Close()

		appCfg := config.DefaultAppConfig()
		appCfg.Defaults.HealthIntervalMs = 500
		mgr := NewManager(appCfg, nil)

		pCmd, pHandle, pDone := startHelperCmd(t, "exit_fast")
		mux, err := startPairMux("127.0.0.1", 0, "",
			pairBackendConfig{Alias: "planner", BaseURL: plannerSrv.URL, HealthURL: plannerSrv.URL},
			pairBackendConfig{Alias: "subagent", BaseURL: plannerSrv.URL, HealthURL: plannerSrv.URL},
		)
		if err != nil {
			t.Fatal(err)
		}

		ctx, cancel := context.WithCancel(context.Background())
		proc := &activeProc{
			cmd:                pCmd,
			osHandle:           pHandle,
			isSharedPair:       false,
			companionDone:      make(chan error, 1),
			pairMux:            mux,
			plannerHealthURL:   plannerSrv.URL,
			companionHealthURL: plannerSrv.URL,
			cancel:             cancel,
			done:               make(chan struct{}),
			cfg:                config.RunConfig{ID: "pair-exit", Name: "Pair Exit", PairAlias: "planner", Companion: &config.CompanionConfig{Alias: "subagent"}},
			preview:            config.CommandPreview{EndpointURL: "http://127.0.0.1:0"},
		}
		mgr.mu.Lock()
		mgr.proc = proc
		mgr.status.State = StateStarting
		mgr.mu.Unlock()

		var subStarts atomic.Int32
		var pipeWG sync.WaitGroup
		startComp := func() error {
			subStarts.Add(1)
			return nil
		}

		go mgr.pollPairHealth(ctx, proc, appCfg, startComp, pDone)
		go mgr.waitPairProcesses(proc, &pipeWG, pDone)

		select {
		case <-proc.done:
		case <-time.After(3 * time.Second):
			t.Fatal("timed out waiting for waitPairProcesses to finish")
		}

		if subStarts.Load() != 0 {
			t.Fatalf("expected subagent NOT to start when planner exited fast, got %d", subStarts.Load())
		}
		st := mgr.GetStatus()
		if st.State != StateCrashed {
			t.Fatalf("expected StateCrashed on early planner exit, got %s", st.State)
		}
		logs := mgr.GetLogs()
		joined := make([]string, 0, len(logs))
		for _, l := range logs {
			joined = append(joined, l.Message)
		}
		logText := strings.Join(joined, "\n")
		if strings.Contains(logText, "Pair healthy") {
			t.Fatalf("must NOT log Pair healthy when planner exits early:\n%s", logText)
		}
		if !strings.Contains(logText, "aborting Pair Mux without starting [subagent]") {
			t.Fatalf("expected clean abort message in logs:\n%s", logText)
		}
	})
}
