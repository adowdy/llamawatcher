package gpu

import (
	"bytes"
	"context"
	"encoding/json"
	"os/exec"
	"time"
)

type intelProvider struct{}

func init() {
	RegisterProvider(&intelProvider{})
}

func (p *intelProvider) Name() string { return "intel" }

func (p *intelProvider) Query(ctx context.Context) (Snapshot, bool) {
	if _, err := exec.LookPath("xpu-smi"); err != nil {
		return Snapshot{UpdatedAt: time.Now()}, false
	}
	qCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()

	cmd := exec.CommandContext(qCtx, "xpu-smi", "discovery", "-j")
	hideWindow(cmd)
	var out bytes.Buffer
	cmd.Stdout = &out
	if err := cmd.Run(); err != nil {
		return Snapshot{UpdatedAt: time.Now()}, false
	}
	gpus := parseXPUSMIJSON(out.Bytes())
	if len(gpus) == 0 {
		return Snapshot{UpdatedAt: time.Now()}, false
	}
	return Snapshot{
		Available: true,
		Provider:  p.Name(),
		GPUs:      gpus,
		UpdatedAt: time.Now(),
	}, true
}

func parseXPUSMIJSON(raw []byte) []GPUInfo {
	var payload struct {
		DeviceList []struct {
			DeviceID   int    `json:"device_id"`
			DeviceName string `json:"device_name"`
			MemoryMiB  int    `json:"memory_physical_size_mib"`
			MemoryUsed int    `json:"memory_used_mib"`
			GPUUtil    int    `json:"gpu_utilization"`
			TempC      int    `json:"gpu_temperature_c"`
		} `json:"device_list"`
	}
	if err := json.Unmarshal(bytes.TrimSpace(raw), &payload); err != nil || len(payload.DeviceList) == 0 {
		return nil
	}
	out := make([]GPUInfo, 0, len(payload.DeviceList))
	for i, d := range payload.DeviceList {
		name := d.DeviceName
		if name == "" {
			name = "Intel Arc GPU"
		}
		idx := d.DeviceID
		if idx == 0 && i > 0 {
			idx = i
		}
		out = append(out, GPUInfo{
			Index:          idx,
			Name:           name,
			Vendor:         "intel",
			MemoryUsedMiB:  d.MemoryUsed,
			MemoryTotalMiB: d.MemoryMiB,
			UtilPercent:    d.GPUUtil,
			TempC:          d.TempC,
		})
	}
	return out
}
