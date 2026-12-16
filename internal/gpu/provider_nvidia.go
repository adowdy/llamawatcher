package gpu

import (
	"bytes"
	"context"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

type nvidiaProvider struct{}

func init() {
	RegisterProvider(&nvidiaProvider{})
}

func (p *nvidiaProvider) Name() string { return "nvidia" }

func (p *nvidiaProvider) Query(ctx context.Context) (Snapshot, bool) {
	qCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()

	cmd := exec.CommandContext(
		qCtx,
		"nvidia-smi",
		"--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
		"--format=csv,noheader,nounits",
	)
	hideWindow(cmd)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = err.Error()
		}
		return Snapshot{Error: msg, UpdatedAt: time.Now()}, false
	}

	gpus := parseNvidiaSMI(stdout.String())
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

func parseNvidiaSMI(stdout string) []GPUInfo {
	lines := strings.Split(strings.TrimSpace(stdout), "\n")
	gpus := make([]GPUInfo, 0, len(lines))
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		parts := strings.Split(line, ",")
		if len(parts) < 7 {
			continue
		}
		idx, _ := strconv.Atoi(strings.TrimSpace(parts[0]))
		memUsed, _ := strconv.Atoi(strings.TrimSpace(parts[2]))
		memTotal, _ := strconv.Atoi(strings.TrimSpace(parts[3]))
		utilPct, _ := strconv.Atoi(strings.TrimSpace(parts[4]))
		tempC, _ := strconv.Atoi(strings.TrimSpace(parts[5]))
		powerW, _ := strconv.ParseFloat(strings.TrimSpace(parts[6]), 64)

		gpus = append(gpus, GPUInfo{
			Index:          idx,
			Name:           strings.TrimSpace(parts[1]),
			Vendor:         "nvidia",
			MemoryUsedMiB:  memUsed,
			MemoryTotalMiB: memTotal,
			UtilPercent:    utilPct,
			TempC:          tempC,
			PowerDrawW:     powerW,
		})
	}
	return gpus
}
