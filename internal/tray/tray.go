package tray

import (
	"fmt"
	"os/exec"
	"runtime"

	"fyne.io/systray"
	"github.com/adowdy/llamawatcher/internal/runner"
)

type Callbacks struct {
	DashboardURL       string
	OpenOnReady        bool
	AutostartSupported bool
	AutostartEnabled   bool
	ToggleAutostart    func(enabled bool) error
	GetStatus          func() runner.Status
	HasDefaultConfig   func() bool
	LaunchDefault      func()
	RestartRunner      func()
	StopRunner         func()
	QuitApp            func()
}

type menuState struct {
	label               string
	enableLaunchDefault bool
	enableRestart       bool
	enableStop          bool
}

func computeMenuState(st runner.Status, hasDefault bool) menuState {
	label := fmt.Sprintf("Status: %s", st.State)
	if st.ActiveConfigID != "" && st.State != runner.StateStopped {
		label = fmt.Sprintf("%s: %s", st.State, st.ActiveConfigID)
	}
	active := st.State == runner.StateStarting || st.State == runner.StateHealthy || st.State == runner.StateStopping
	return menuState{
		label:               label,
		enableLaunchDefault: !active && hasDefault,
		enableRestart:       active || st.ActiveConfigID != "",
		enableStop:          active,
	}
}

// Run blocks on the OS system tray event loop until Quit is clicked or systray.Quit is called.
func Run(cb Callbacks, readyCh chan<- struct{}) {
	systray.Run(func() {
		systray.SetIcon(buildIconBytes())
		systray.SetTitle("LlamaWatcher")
		systray.SetTooltip("LlamaWatcher — llama.cpp launcher & monitor")

		statusItem := systray.AddMenuItem("Status: Stopped", "Current llama-server state")
		statusItem.Disable()

		systray.AddSeparator()
		openItem := systray.AddMenuItem("Open Dashboard", "Open web dashboard in browser")
		launchDefaultItem := systray.AddMenuItem("Launch Default Model", "Start the configured default model config")
		restartItem := systray.AddMenuItem("Restart Server", "Restart the active model config")
		stopItem := systray.AddMenuItem("Stop Server", "Stop active llama-server")

		hasDefault := cb.HasDefaultConfig != nil && cb.HasDefaultConfig()
		initialSt := runner.Status{State: runner.StateStopped}
		if cb.GetStatus != nil {
			initialSt = cb.GetStatus()
		}
		applyStatusToMenu(initialSt, hasDefault, statusItem, launchDefaultItem, restartItem, stopItem)

		var autostartItem *systray.MenuItem
		var autostartCh <-chan struct{}
		autostartOn := cb.AutostartEnabled
		if cb.AutostartSupported {
			systray.AddSeparator()
			autostartItem = systray.AddMenuItemCheckbox(
				"Start with Windows",
				"Launch LlamaWatcher in the background on Windows sign-in and restore the last running model",
				autostartOn,
			)
			autostartCh = autostartItem.ClickedCh
		}

		systray.AddSeparator()
		quitItem := systray.AddMenuItem("Quit", "Stop server and exit LlamaWatcher")

		if readyCh != nil {
			close(readyCh)
		}
		if cb.OpenOnReady && cb.DashboardURL != "" {
			openBrowser(cb.DashboardURL)
		}

		// Update menu item text and enabled states whenever requested via NotifyStatus or NotifyRefresh.
		go func() {
			for {
				select {
				case <-openItem.ClickedCh:
					openBrowser(cb.DashboardURL)
				case <-launchDefaultItem.ClickedCh:
					if cb.LaunchDefault != nil {
						go cb.LaunchDefault()
					}
				case <-restartItem.ClickedCh:
					if cb.RestartRunner != nil {
						go cb.RestartRunner()
					}
				case <-stopItem.ClickedCh:
					if cb.StopRunner != nil {
						go cb.StopRunner()
					}
				case <-autostartCh:
					if cb.ToggleAutostart != nil && autostartItem != nil {
						next := !autostartOn
						if err := cb.ToggleAutostart(next); err == nil {
							autostartOn = next
							if autostartOn {
								autostartItem.Check()
							} else {
								autostartItem.Uncheck()
							}
						}
					}
				case <-quitItem.ClickedCh:
					if cb.QuitApp != nil {
						cb.QuitApp()
					}
					systray.Quit()
					return
				case st := <-statusUpdates:
					hasDef := cb.HasDefaultConfig != nil && cb.HasDefaultConfig()
					applyStatusToMenu(st, hasDef, statusItem, launchDefaultItem, restartItem, stopItem)
				case <-refreshRequests:
					if cb.GetStatus != nil {
						hasDef := cb.HasDefaultConfig != nil && cb.HasDefaultConfig()
						applyStatusToMenu(cb.GetStatus(), hasDef, statusItem, launchDefaultItem, restartItem, stopItem)
					}
				}
			}
		}()
	}, func() {})
}

var (
	statusUpdates   = make(chan runner.Status, 16)
	refreshRequests = make(chan struct{}, 8)
)

// NotifyStatus pushes a status update to the tray menu (non-blocking).
func NotifyStatus(st runner.Status) {
	select {
	case statusUpdates <- st:
	default:
	}
}

// NotifyRefresh asks the tray loop to re-evaluate default-config availability and runner state.
func NotifyRefresh() {
	select {
	case refreshRequests <- struct{}{}:
	default:
	}
}

func applyStatusToMenu(st runner.Status, hasDefault bool, statusItem, launchDefaultItem, restartItem, stopItem *systray.MenuItem) {
	ms := computeMenuState(st, hasDefault)
	statusItem.SetTitle(ms.label)
	systray.SetTooltip("LlamaWatcher — " + ms.label)

	setItemEnabled(launchDefaultItem, ms.enableLaunchDefault)
	setItemEnabled(restartItem, ms.enableRestart)
	setItemEnabled(stopItem, ms.enableStop)
}

func setItemEnabled(item *systray.MenuItem, enabled bool) {
	if item == nil {
		return
	}
	if enabled {
		item.Enable()
	} else {
		item.Disable()
	}
}

func openBrowser(url string) {
	var cmd *exec.Cmd
	switch runtime.GOOS {
	case "windows":
		cmd = exec.Command("rundll32", "url.dll,FileProtocolHandler", url)
	case "darwin":
		cmd = exec.Command("open", url)
	default:
		cmd = exec.Command("xdg-open", url)
	}
	_ = cmd.Start()
}
