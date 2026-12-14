package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	"wingfoot-mono/llamawatcher/internal/auth"
	"wingfoot-mono/llamawatcher/internal/bench"
	"wingfoot-mono/llamawatcher/internal/config"
	"wingfoot-mono/llamawatcher/internal/runner"
	"wingfoot-mono/llamawatcher/internal/tray"
	"wingfoot-mono/llamawatcher/internal/web"
)

func main() {
	configsFlag := flag.String("configs", "", "Path to configs directory (default: ./configs next to executable or working dir)")
	portFlag := flag.Int("port", 0, "Override dashboard HTTP port")
	hostFlag := flag.String("host", "", "Override dashboard HTTP host")
	headlessFlag := flag.Bool("headless", false, "Run without system tray icon (for servers / Linux / CLI)")
	startFlag := flag.String("start", "", "Optional config ID to launch automatically on startup")
	resetPwdFlag := flag.Bool("reset-password", false, "Reset the admin login password to a new temporary password and exit")
	flag.Parse()

	configsDir := resolveConfigsDir(*configsFlag)
	if err := os.MkdirAll(configsDir, 0o755); err != nil {
		log.Fatalf("create configs dir %s: %v", configsDir, err)
	}
	appRoot := filepath.Dir(configsDir)
	dataDir := filepath.Join(appRoot, "data")
	authMgr, bootstrapPwd, err := auth.NewManager(dataDir)
	if err != nil {
		log.Fatalf("init auth: %v", err)
	}
	if *resetPwdFlag {
		pwd, err := authMgr.ResetPassword()
		if err != nil {
			log.Fatalf("reset password: %v", err)
		}
		fmt.Printf("LlamaWatcher admin password reset.\nUsername: admin\nTemporary password: %s\n", pwd)
		return
	}
	if bootstrapPwd != "" {
		log.Printf("[AUTH] Initial admin login created -> username: admin | temporary password: %s (change on first login)", bootstrapPwd)
	}

	appCfg, err := config.LoadAppConfig(configsDir)
	if err != nil {
		log.Fatalf("load app config: %v", err)
	}
	if *hostFlag != "" {
		appCfg.Server.Host = *hostFlag
	}
	if *portFlag > 0 {
		appCfg.Server.Port = *portFlag
	}

	var mgr *runner.Manager
	mgr = runner.NewManager(appCfg, func(st runner.Status) {
		if !*headlessFlag {
			tray.NotifyStatus(st)
		}
	})

	addr := fmt.Sprintf("%s:%d", appCfg.Server.Host, appCfg.Server.Port)
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		log.Fatalf("listen %s: %v", addr, err)
	}

	dashboardHost := appCfg.Server.Host
	if dashboardHost == "0.0.0.0" || dashboardHost == "::" {
		dashboardHost = "127.0.0.1"
	}
	dashboardURL := fmt.Sprintf("http://%s:%d", dashboardHost, appCfg.Server.Port)

	benchHistoryPath := filepath.Join(appRoot, "benchmarks", "history.jsonl")
	suitesDir := filepath.Join(appRoot, "suites")
	benchMgr := bench.NewManager(benchHistoryPath, suitesDir)

	srv := &http.Server{
		Handler:           authMgr.Middleware(web.NewServer(configsDir, appCfg, mgr, benchMgr).Handler()),
		ReadHeaderTimeout: 10 * time.Second,
	}

	go func() {
		log.Printf("LlamaWatcher dashboard listening on %s (configs: %s)", dashboardURL, configsDir)
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Printf("http server error: %v", err)
		}
	}()

	if *startFlag != "" {
		configs, err := config.LoadAllRunConfigs(configsDir)
		if err != nil {
			log.Printf("auto-start failed loading configs: %v", err)
		} else {
			for _, rc := range configs {
				if rc.ID == *startFlag {
					if err := mgr.Start(rc); err != nil {
						log.Printf("auto-start %q failed: %v", *startFlag, err)
					}
					break
				}
			}
		}
	}

	shutdown := func() {
		mgr.Shutdown()
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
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
		DashboardURL: dashboardURL,
		GetStatus:    mgr.GetStatus,
		StopRunner: func() {
			_ = mgr.Stop()
		},
		QuitApp: shutdown,
	}, readyCh)
}

func resolveConfigsDir(explicit string) string {
	if explicit != "" {
		abs, err := filepath.Abs(explicit)
		if err == nil {
			return abs
		}
		return explicit
	}
	if info, err := os.Stat("configs"); err == nil && info.IsDir() {
		abs, err := filepath.Abs("configs")
		if err == nil {
			return abs
		}
	}
	if exe, err := os.Executable(); err == nil {
		candidate := filepath.Join(filepath.Dir(exe), "configs")
		if info, err := os.Stat(candidate); err == nil && info.IsDir() {
			return candidate
		}
	}
	abs, err := filepath.Abs("configs")
	if err == nil {
		return abs
	}
	return "configs"
}
