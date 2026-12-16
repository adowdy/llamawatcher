package tray

import (
	"fmt"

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
