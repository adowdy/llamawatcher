package tray

import (
	"testing"

	"github.com/adowdy/llamawatcher/internal/runner"
)

func TestComputeMenuState(t *testing.T) {
	cases := []struct {
		name              string
		st                runner.Status
		hasDefault        bool
		wantLabel         string
		wantLaunchDefault bool
		wantRestart       bool
		wantStop          bool
	}{
		{
			name:              "stopped without default",
			st:                runner.Status{State: runner.StateStopped},
			hasDefault:        false,
			wantLabel:         "Status: stopped",
			wantLaunchDefault: false,
			wantRestart:       false,
			wantStop:          false,
		},
		{
			name:              "stopped with default and no last active",
			st:                runner.Status{State: runner.StateStopped},
			hasDefault:        true,
			wantLabel:         "Status: stopped",
			wantLaunchDefault: true,
			wantRestart:       false,
			wantStop:          false,
		},
		{
			name:              "stopped with last active config",
			st:                runner.Status{State: runner.StateStopped, ActiveConfigID: "gemma-4-e2b"},
			hasDefault:        true,
			wantLabel:         "Status: stopped",
			wantLaunchDefault: true,
			wantRestart:       true,
			wantStop:          false,
		},
		{
			name:              "healthy active server disables launch default",
			st:                runner.Status{State: runner.StateHealthy, ActiveConfigID: "gemma-4-e2b"},
			hasDefault:        true,
			wantLabel:         "healthy: gemma-4-e2b",
			wantLaunchDefault: false,
			wantRestart:       true,
			wantStop:          true,
		},
		{
			name:              "starting server disables launch default",
			st:                runner.Status{State: runner.StateStarting, ActiveConfigID: "qwen4-35b-a3b"},
			hasDefault:        true,
			wantLabel:         "starting: qwen4-35b-a3b",
			wantLaunchDefault: false,
			wantRestart:       true,
			wantStop:          true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := computeMenuState(tc.st, tc.hasDefault)
			if got.label != tc.wantLabel {
				t.Fatalf("label = %q, want %q", got.label, tc.wantLabel)
			}
			if got.enableLaunchDefault != tc.wantLaunchDefault {
				t.Fatalf("enableLaunchDefault = %v, want %v", got.enableLaunchDefault, tc.wantLaunchDefault)
			}
			if got.enableRestart != tc.wantRestart {
				t.Fatalf("enableRestart = %v, want %v", got.enableRestart, tc.wantRestart)
			}
			if got.enableStop != tc.wantStop {
				t.Fatalf("enableStop = %v, want %v", got.enableStop, tc.wantStop)
			}
		})
	}
}
