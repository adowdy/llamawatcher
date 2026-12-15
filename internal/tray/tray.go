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
	StopRunner         func()
	QuitApp            func()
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
		stopItem := systray.AddMenuItem("Stop Server", "Stop active llama-server")
		stopItem.Disable()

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

		// Update menu item text whenever requested via UpdateStatus.
		go func() {
			for {
				select {
				case <-openItem.ClickedCh:
					openBrowser(cb.DashboardURL)
				case <-stopItem.ClickedCh:
					if cb.StopRunner != nil {
						cb.StopRunner()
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
					applyStatusToMenu(st, statusItem, stopItem)
				}
			}
		}()
	}, func() {})
}

var statusUpdates = make(chan runner.Status, 16)

// NotifyStatus pushes a status update to the tray menu (non-blocking).
func NotifyStatus(st runner.Status) {
	select {
	case statusUpdates <- st:
	default:
	}
}

func applyStatusToMenu(st runner.Status, statusItem, stopItem *systray.MenuItem) {
	label := fmt.Sprintf("Status: %s", st.State)
	if st.ActiveConfigID != "" && st.State != runner.StateStopped {
		label = fmt.Sprintf("%s: %s", st.State, st.ActiveConfigID)
	}
	statusItem.SetTitle(label)
	systray.SetTooltip("LlamaWatcher — " + label)

	if st.State == runner.StateStarting || st.State == runner.StateHealthy || st.State == runner.StateStopping {
		stopItem.Enable()
	} else {
		stopItem.Disable()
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
