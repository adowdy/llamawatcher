//go:build darwin

package gpu

import (
	"bytes"
	"context"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

type appleProvider struct{}

func init() {
	RegisterProvider(&appleProvider{})
}

func (p *appleProvider) Name() string { return "apple" }

func (p *appleProvider) Query(ctx context.Context) (Snapshot, bool) {
	qCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()

	var spBuf, memBuf, vmBuf bytes.Buffer
	spCmd := exec.CommandContext(qCtx, "system_profiler", "SPDisplaysDataType", "-json")
	spCmd.Stdout = &spBuf
	_ = spCmd.Run()

	memCmd := exec.CommandContext(qCtx, "sysctl", "-n", "hw.memsize")
	memCmd.Stdout = &memBuf
	_ = memCmd.Run()

	vmCmd := exec.CommandContext(qCtx, "vm_stat")
	vmCmd.Stdout = &vmBuf
	_ = vmCmd.Run()

	totalBytes, _ := strconv.ParseUint(strings.TrimSpace(memBuf.String()), 10, 64)
	gpus := parseAppleTelemetry(spBuf.Bytes(), totalBytes, vmBuf.String())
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
