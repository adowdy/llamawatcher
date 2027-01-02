package main

import (
	"context"
	"crypto/tls"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/adowdy/llamawatcher/internal/auth"
	"github.com/adowdy/llamawatcher/internal/autostart"
	"github.com/adowdy/llamawatcher/internal/bench"
	"github.com/adowdy/llamawatcher/internal/cli"
	"github.com/adowdy/llamawatcher/internal/config"
	"github.com/adowdy/llamawatcher/internal/forensics"
	"github.com/adowdy/llamawatcher/internal/instance"
	"github.com/adowdy/llamawatcher/internal/runner"
	"github.com/adowdy/llamawatcher/internal/secrets"
	"github.com/adowdy/llamawatcher/internal/settings"
	"github.com/adowdy/llamawatcher/internal/tray"
	"github.com/adowdy/llamawatcher/internal/updater"
	"github.com/adowdy/llamawatcher/internal/version"
	"github.com/adowdy/llamawatcher/internal/web"
)

func main() {
	if len(os.Args) > 1 && cli.IsSubcommand(os.Args[1]) {
		os.Exit(cli.Run(os.Args[1:], os.Stdout, os.Stderr))
	}
	homeFlag := flag.String("home", "", "Override LlamaWatcher home directory (defaults to LLAMAWATCHER_HOME or OS app data folder)")
	configsFlag := flag.String("configs", "", "Override path to active run configs directory (defaults to persisted OS config folder)")
	portFlag := flag.Int("port", 0, "Override dashboard HTTP/HTTPS port")
	hostFlag := flag.String("host", "", "Override dashboard HTTP/HTTPS host")
	tlsCertFlag := flag.String("tls-cert", "", "Path to TLS certificate PEM file to enable native HTTPS (requires --tls-key)")
	tlsKeyFlag := flag.String("tls-key", "", "Path to TLS private key PEM file to enable native HTTPS (requires --tls-cert)")
	headlessFlag := flag.Bool("headless", false, "Run without system tray icon (for servers / Linux / CLI)")
	startFlag := flag.String("start", "", "Optional config ID to launch automatically on startup")
	autostartFlag := flag.Bool("autostart", false, "Launched automatically on OS login (stay quiet in background)")
	noBrowserFlag := flag.Bool("no-browser", false, "Do not automatically open the web dashboard in the default browser on launch")
	resetPwdFlag := flag.Bool("reset-password", false, "Clear stored admin password so first-run setup can be completed on http://127.0.0.1")
	waitPidFlag := flag.Int("wait-pid", 0, "Internal: wait for this process to exit before starting (used by the self-updater relaunch)")
	updatedFromFlag := flag.String("updated-from", "", "Internal: previous executable path before self-update relocation")
	flag.Parse()

	if *waitPidFlag > 0 {
		updater.WaitForExit(*waitPidFlag, 60*time.Second)
	}

	baseDir := settings.ResolveBaseDir(*homeFlag)
	if err := os.MkdirAll(baseDir, 0o700); err != nil {
		log.Fatalf("create app data dir %s: %v", baseDir, err)
	}
	settingsStore := settings.NewStore(baseDir)
	userSettings := settingsStore.Load()

	configsDir := resolveConfigsDir(*configsFlag, userSettings.ConfigsDir, baseDir)
	if err := os.MkdirAll(configsDir, 0o755); err != nil {
		log.Fatalf("create configs dir %s: %v", configsDir, err)
	}
	dataDir := filepath.Join(baseDir, "data")
	_ = os.MkdirAll(dataDir, 0o700)

	// Log to both stderr and data/llamawatcher.log so GUI builds (-H=windowsgui) keep startup diagnostics.
	if lf, err := os.OpenFile(filepath.Join(dataDir, "llamawatcher.log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600); err == nil {
		defer lf.Close()
		log.SetOutput(io.MultiWriter(os.Stderr, lf))
	}

	authMgr, err := auth.NewManager(dataDir)
	if err != nil {
		log.Fatalf("init auth: %v", err)
	}
	if *resetPwdFlag {
		if err := authMgr.ResetPassword(); err != nil {
			log.Fatalf("reset password: %v", err)
		}
		resetURL := "http://127.0.0.1:7860"
		if resetCfg, cfgErr := config.LoadAppConfig(configsDir); cfgErr == nil {
			if *hostFlag != "" {
				resetCfg.Server.Host = *hostFlag
			}
			if *portFlag > 0 {
				resetCfg.Server.Port = *portFlag
			}
			_, _, tlsOn, tlsErr := resetCfg.Server.ResolveTLS(*tlsCertFlag, *tlsKeyFlag, configsDir)
			resetURL = buildDashboardURL(resetCfg.Server.Host, resetCfg.Server.Port, tlsErr == nil && tlsOn)
		}
		fmt.Printf("LlamaWatcher password reset. Open %s on this host to set a new admin password.\n", resetURL)
		return
	}

	if existing, live := instance.CheckExisting(context.Background(), dataDir); live {
		log.Printf("LlamaWatcher is already running at %s (pid %d)", existing.URL, existing.PID)
		if !*headlessFlag && shouldOpenBrowserOnLaunch(*autostartFlag, *noBrowserFlag) {
			tray.OpenBrowser(existing.URL)
		}
		return
	}

	appCfg, err := config.LoadAppConfig(configsDir)
	if err != nil {
		log.Fatalf("load app config: %v", err)
	}
	appCfg = config.MergeWorkspaceDirs(appCfg, userSettings.RuntimesDir, userSettings.ModelsDir, userSettings.EngineRuntimeDirs, userSettings.ExtraModelsDirs)
	appCfg = config.MergeExtraRuntimesDirs(appCfg, userSettings.ExtraRuntimesDirs)
	if *hostFlag != "" {
		appCfg.Server.Host = *hostFlag
	}
	if *portFlag > 0 {
		appCfg.Server.Port = *portFlag
	}

	tlsCertPath, tlsKeyPath, tlsEnabled, err := appCfg.Server.ResolveTLS(*tlsCertFlag, *tlsKeyFlag, configsDir)
	if err != nil {
		log.Fatalf("invalid TLS configuration: %v", err)
	}
	var serverTLSConfig *tls.Config
	if tlsEnabled {
		serverTLSConfig, err = buildServerTLSConfig(tlsCertPath, tlsKeyPath)
		if err != nil {
			log.Fatalf("load TLS certificate/key: %v", err)
		}
	}

	dashboardURL := buildDashboardURL(appCfg.Server.Host, appCfg.Server.Port, tlsEnabled)
	if authMgr.SetupRequired() {
		log.Printf("[AUTH] First-run setup required — open %s on this host to create your admin password.", dashboardURL)
	}

	stateStore := autostart.NewStateStore(dataDir)
	secretRunDir := filepath.Join(dataDir, ".run")
	secrets.SweepRuntimeDir(secretRunDir)
	secretStore, err := secrets.NewStore(dataDir)
	if err != nil {
		log.Fatalf("init secrets store: %v", err)
	}
	authMgr.SetSetupInfoFunc(func() map[string]any {
		cur := settingsStore.Load()
		cur.ConfigsDir = resolveConfigsDir(*configsFlag, cur.ConfigsDir, baseDir)
		_, hasEngineKey := secretStore.Get(secrets.EngineAPIKeyName)
		return map[string]any{
			"configs_dir":         cur.ConfigsDir,
			"runtimes_dir":        cur.RuntimesDir,
			"extra_runtimes_dirs": cur.ExtraRuntimesDirs,
			"models_dir":          cur.ModelsDir,
			"extra_models_dirs":   cur.ExtraModelsDirs,
			"has_engine_api_key":  hasEngineKey,
		}
	})
	var mgr *runner.Manager
	mgr = runner.NewManager(appCfg, func(st runner.Status) {
		if !*headlessFlag {
			tray.NotifyStatus(st)
		}
	})
	mgr.SetSecretStore(secretStore, secretRunDir)
	mgr.SetLifecycleHooks(
		func(configID string) {
			if err := stateStore.MarkStarted(configID); err != nil {
				log.Printf("save running state: %v", err)
			}
		},
		func() {
			if err := stateStore.MarkStopped(); err != nil {
				log.Printf("save stopped state: %v", err)
			}
		},
	)

	benchHistoryPath := filepath.Join(baseDir, "benchmarks", "history.jsonl")
	suitesDir := userSettings.SuitesDir
	_ = os.MkdirAll(suitesDir, 0o755)
	benchMgr := bench.NewManager(benchHistoryPath, suitesDir)
	if len(userSettings.ExtraSuitesDirs) > 0 {
		_ = benchMgr.SetExtraSuitesDirs(userSettings.ExtraSuitesDirs)
	}

	if autostart.Supported() && autostart.IsEnabled() {
		if err := autostart.SetEnabledWithHome(true, *configsFlag, *homeFlag); err != nil {
			log.Printf("refresh Start with Windows command: %v", err)
		}
	}
	if canon := updater.CanonicalExePath(); canon != "" {
		if exe, err := os.Executable(); err == nil {
			if resolved, rerr := filepath.EvalSymlinks(exe); rerr == nil {
				exe = resolved
			}
			if updater.SamePath(exe, canon) {
				if err := updater.EnsureStartMenuShortcut(exe); err != nil {
					log.Printf("refresh Start Menu shortcut: %v", err)
				}
			}
		}
	}

	webSrv := web.NewServer(configsDir, appCfg, mgr, benchMgr, settingsStore)
	webSrv.SetStateStore(stateStore)
	webSrv.SetSecretStore(secretStore)
	crashStore := forensics.NewStore(filepath.Join(dataDir, "crashes.jsonl"))
	webSrv.SetForensicsStore(crashStore)
	mgr.SetCrashHook(func(ev runner.CrashEventInfo) {
		cat := "recovered"
		summary := fmt.Sprintf("Auto-recovered %s after %d restart attempt(s)", ev.ConfigID, ev.RestartAttempt)
		var matched, excerpt []string
		if ev.EventType != "recovered" {
			cat, summary, matched, excerpt = forensics.AnalyzeCrashLogs(ev.RecentLogLines)
			if ev.EventType == "circuit_breaker" {
				summary = "Circuit breaker tripped (>3 crashes in 2m): " + summary
			}
		}
		rec, _ := crashStore.Record(forensics.CrashRecord{
			EventType:       ev.EventType,
			ConfigID:        ev.ConfigID,
			ConfigName:      ev.ConfigName,
			Engine:          ev.Engine,
			ExitCode:        ev.ExitCode,
			RestartAttempt:  ev.RestartAttempt,
			Category:        cat,
			Summary:         summary,
			MatchedPatterns: matched,
			Excerpt:         excerpt,
		})
		curSettings := settingsStore.Load()
		if !*headlessFlag && curSettings.ToastEnabled() {
			title := "LlamaWatcher Server Crash"
			if ev.EventType == "recovered" {
				title = "LlamaWatcher Server Recovered"
			} else if ev.EventType == "circuit_breaker" {
				title = "LlamaWatcher Circuit Breaker Tripped"
			}
			forensics.NotifyDesktop(title, fmt.Sprintf("%s: %s", ev.ConfigID, summary))
		}
		if curSettings.WebhookURL != "" {
			ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
			defer cancel()
			if werr := forensics.SendWebhook(ctx, nil, curSettings.WebhookURL, rec); werr != nil {
				log.Printf("crash webhook delivery failed: %v", werr)
			}
		}
	})
	webSrv.SetOnSettingsChanged(func() {
		tray.NotifyRefresh()
	})
	if rp := webSrv.Router(); rp != nil {
		authMgr.SetV1Authorizer(rp.AuthorizeRequest)
		defer rp.Close()
	}

	dashHTTP := &dashboardHTTP{
		port:       appCfg.Server.Port,
		tlsEnabled: tlsEnabled,
		tlsConfig:  serverTLSConfig,
		handler:    authMgr.Middleware(webSrv.Handler()),
		configsDir: configsDir,
		dataDir:    dataDir,
		baseDir:    baseDir,
	}
	if err := dashHTTP.Start(appCfg.Server.Host); err != nil {
		log.Fatalf("listen %s:%d: %v", appCfg.Server.Host, appCfg.Server.Port, err)
	}
	webSrv.SetOnDashboardHostChanged(dashHTTP.Rebind)

	launchConfigByID := func(id string) {
		id = strings.TrimSpace(id)
		if id == "" {
			return
		}
		latestSettings := settingsStore.Load()
		dir := resolveConfigsDir(*configsFlag, latestSettings.ConfigsDir, baseDir)
		if latestApp, appErr := config.LoadAppConfig(dir); appErr == nil {
			latestApp = config.MergeWorkspaceDirs(latestApp, latestSettings.RuntimesDir, latestSettings.ModelsDir, latestSettings.EngineRuntimeDirs, latestSettings.ExtraModelsDirs)
			latestApp = config.MergeExtraRuntimesDirs(latestApp, latestSettings.ExtraRuntimesDirs)
			mgr.UpdateAppConfig(latestApp)
		}
		configs, err := config.LoadAllRunConfigsMulti(append([]string{dir}, latestSettings.ExtraConfigsDirs...))
		if err != nil {
			log.Printf("tray start %q failed loading configs: %v", id, err)
			return
		}
		for _, rc := range configs {
			if rc.ID == id {
				if err := mgr.Start(rc); err != nil {
					log.Printf("tray start %q failed: %v", id, err)
				}
				return
			}
		}
		log.Printf("tray start %q: config not found in %s", id, dir)
	}

	targetStartID := resolveStartupConfigID(*startFlag, userSettings, stateStore.Load())
	if targetStartID != "" {
		configs, err := config.LoadAllRunConfigsMulti(append([]string{configsDir}, userSettings.ExtraConfigsDirs...))
		if err != nil {
			log.Printf("auto-start failed loading configs: %v", err)
		} else {
			for _, rc := range configs {
				if rc.ID == targetStartID {
					log.Printf("Auto-starting config on launch: %s", targetStartID)
					if err := mgr.Start(rc); err != nil {
						log.Printf("auto-start %q failed: %v", targetStartID, err)
					}
					break
				}
			}
		}
	}

	updCtx, updCancel := context.WithCancel(context.Background())
	shutdown := func() {
		updCancel()
		mgr.Shutdown()
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = dashHTTP.Shutdown(ctx)
		_ = instance.Remove(dataDir)
	}

	if version.IsRelease() {
		log.Printf("LlamaWatcher build %s", version.String())
		if updSvc := startSelfUpdater(updCtx, settingsStore, mgr, secretStore, *configsFlag, *homeFlag, *updatedFromFlag, shutdown); updSvc != nil {
			webSrv.SetUpdater(updSvc)
		}
	}

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)

	if *headlessFlag {
		<-sigCh
		log.Println("Shutting down LlamaWatcher...")
		shutdown()
		return
	}

	go func() {
		<-sigCh
		shutdown()
		os.Exit(0)
	}()

	readyCh := make(chan struct{})
	tray.Run(tray.Callbacks{
		DashboardURL:       dashboardURL,
		OpenOnReady:        shouldOpenBrowserOnLaunch(*autostartFlag, *noBrowserFlag),
		AutostartSupported: autostart.Supported(),
		AutostartEnabled:   autostart.IsEnabled(),
		ToggleAutostart: func(enabled bool) error {
			err := autostart.SetEnabledWithHome(enabled, *configsFlag, *homeFlag)
			if err != nil {
				log.Printf("toggle Start with Windows (%v): %v", enabled, err)
			} else {
				log.Printf("Start with Windows set to %v", enabled)
			}
			return err
		},
		GetStatus: mgr.GetStatus,
		HasDefaultConfig: func() bool {
			return strings.TrimSpace(settingsStore.Load().DefaultConfigID) != ""
		},
		LaunchDefault: func() {
			defID := strings.TrimSpace(settingsStore.Load().DefaultConfigID)
			if defID != "" {
				launchConfigByID(defID)
			}
		},
		RestartRunner: func() {
			targetID := strings.TrimSpace(mgr.GetStatus().ActiveConfigID)
			if targetID == "" {
				targetID = strings.TrimSpace(settingsStore.Load().DefaultConfigID)
			}
			if targetID != "" {
				launchConfigByID(targetID)
			}
		},
		StopRunner: func() {
			_ = mgr.Stop()
		},
		QuitApp: shutdown,
	}, readyCh)
}

func shouldOpenBrowserOnLaunch(autostart, noBrowser bool) bool {
	return !autostart && !noBrowser
}

type dashboardHTTP struct {
	mu         sync.Mutex
	srv        *http.Server
	host       string
	port       int
	tlsEnabled bool
	tlsConfig  *tls.Config
	handler    http.Handler
	configsDir string
	dataDir    string
	baseDir    string
}

func (d *dashboardHTTP) Start(host string) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.startLocked(host)
}

func (d *dashboardHTTP) startLocked(host string) error {
	addr := net.JoinHostPort(host, strconv.Itoa(d.port))
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return err
	}
	srv := &http.Server{
		Handler:           d.handler,
		ReadHeaderTimeout: 10 * time.Second,
		TLSConfig:         d.tlsConfig,
	}
	d.srv = srv
	d.host = host
	url := buildDashboardURL(host, d.port, d.tlsEnabled)
	if err := instance.Write(d.dataDir, instance.Info{
		PID:       os.Getpid(),
		URL:       url,
		Host:      host,
		Port:      d.port,
		TLS:       d.tlsEnabled,
		BaseDir:   d.baseDir,
		StartedAt: time.Now().UTC(),
	}); err != nil {
		log.Printf("write instance file: %v", err)
	}
	go func() {
		if d.tlsEnabled {
			log.Printf("LlamaWatcher dashboard listening on %s (bind %s:%d, HTTPS/TLS enabled, configs: %s)", url, host, d.port, d.configsDir)
			if err := srv.ServeTLS(ln, "", ""); err != nil && !errors.Is(err, http.ErrServerClosed) {
				log.Printf("https server error: %v", err)
			}
			return
		}
		log.Printf("LlamaWatcher dashboard listening on %s (bind %s:%d, configs: %s)", url, host, d.port, d.configsDir)
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Printf("http server error: %v", err)
		}
	}()
	return nil
}

func (d *dashboardHTTP) Rebind(newHost string) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if newHost == d.host {
		return nil
	}
	prevHost := d.host
	if d.srv != nil {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		_ = d.srv.Shutdown(ctx)
		cancel()
		d.srv = nil
	}
	if err := d.startLocked(newHost); err != nil {
		log.Printf("dashboard rebind %s -> %s failed: %v; restoring %s", prevHost, newHost, err, prevHost)
		if rbErr := d.startLocked(prevHost); rbErr != nil {
			log.Printf("dashboard rollback to %s failed: %v", prevHost, rbErr)
		}
		return err
	}
	log.Printf("dashboard listener rebound %s:%d -> %s:%d", prevHost, d.port, newHost, d.port)
	return nil
}

func (d *dashboardHTTP) Shutdown(ctx context.Context) error {
	d.mu.Lock()
	srv := d.srv
	d.srv = nil
	d.mu.Unlock()
	if srv == nil {
		return nil
	}
	return srv.Shutdown(ctx)
}

func buildDashboardURL(host string, port int, tlsEnabled bool) string {
	dashboardHost := strings.TrimSpace(host)
	if dashboardHost == "" || dashboardHost == "0.0.0.0" || dashboardHost == "::" {
		dashboardHost = "127.0.0.1"
	}
	scheme := "http"
	if tlsEnabled {
		scheme = "https"
	}
	if strings.Contains(dashboardHost, ":") && !strings.HasPrefix(dashboardHost, "[") {
		dashboardHost = "[" + dashboardHost + "]"
	}
	return fmt.Sprintf("%s://%s:%d", scheme, dashboardHost, port)
}

func buildServerTLSConfig(certPath, keyPath string) (*tls.Config, error) {
	pair, err := tls.LoadX509KeyPair(certPath, keyPath)
	if err != nil {
		return nil, fmt.Errorf("failed to load TLS cert %q and key %q (see docs/https-homelab.md): %w", certPath, keyPath, err)
	}
	return &tls.Config{
		MinVersion:   tls.VersionTLS12,
		Certificates: []tls.Certificate{pair},
	}, nil
}

func resolveStartupConfigID(flagStart string, st settings.Settings, prev autostart.AppState) string {
	if flagStart != "" {
		return flagStart
	}
	if st.AutoStartDefault && st.DefaultConfigID != "" {
		return st.DefaultConfigID
	}
	if prev.WasRunning && prev.LastRunningConfigID != "" {
		return prev.LastRunningConfigID
	}
	return ""
}

func resolveConfigsDir(explicit, configured, baseDir string) string {
	for _, candidate := range []string{explicit, configured} {
		if candidate == "" {
			continue
		}
		if abs, err := filepath.Abs(candidate); err == nil {
			return abs
		}
		return candidate
	}
	if strings.TrimSpace(baseDir) == "" {
		baseDir = settings.AppBaseDir()
	}
	return filepath.Join(baseDir, "configs")
}
