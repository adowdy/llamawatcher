package gpu

import (
	"bytes"
	"context"
	"encoding/json"
	"os/exec"
	"sort"
	"strconv"
	"strings"
	"time"
)

type amdProvider struct{}

func init() {
	RegisterProvider(&amdProvider{})
}

func (p *amdProvider) Name() string { return "amd" }

func (p *amdProvider) Query(ctx context.Context) (Snapshot, bool) {
	if _, err := exec.LookPath("amd-smi"); err == nil {
		qCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
		cmd := exec.CommandContext(qCtx, "amd-smi", "metric", "--json")
		hideWindow(cmd)
		var out bytes.Buffer
		cmd.Stdout = &out
		err := cmd.Run()
		cancel()
		if err == nil {
			if gpus := parseAMDSMIJSON(out.Bytes()); len(gpus) > 0 {
				return Snapshot{Available: true, Provider: p.Name(), GPUs: gpus, UpdatedAt: time.Now()}, true
			}
		}
	}

	if _, err := exec.LookPath("rocm-smi"); err == nil {
		qCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
		cmd := exec.CommandContext(qCtx, "rocm-smi", "--showproductname", "--showuse", "--showtemp", "--showpower", "--showmeminfo", "vram", "--json")
		hideWindow(cmd)
		var out bytes.Buffer
		cmd.Stdout = &out
		err := cmd.Run()
		cancel()
		if err == nil {
			if gpus := parseROCmSMIJSON(out.Bytes()); len(gpus) > 0 {
				return Snapshot{Available: true, Provider: p.Name(), GPUs: gpus, UpdatedAt: time.Now()}, true
			}
		}
	}

	return Snapshot{UpdatedAt: time.Now()}, false
}

func parseAMDSMIJSON(raw []byte) []GPUInfo {
	var arr []map[string]any
	if err := json.Unmarshal(bytes.TrimSpace(raw), &arr); err != nil {
		var wrapper struct {
			GPUs []map[string]any `json:"gpu_data"`
		}
		if json.Unmarshal(bytes.TrimSpace(raw), &wrapper) != nil {
			return nil
		}
		arr = wrapper.GPUs
	}
	var out []GPUInfo
	for i, item := range arr {
		name := firstStringNested(item, "asic.market_name", "asic.name", "product_name", "name")
		if name == "" {
			name = "AMD Radeon GPU"
		}
		memUsed := firstIntNested(item, "mem_usage.used_vram.value", "vram.used_mb", "vram_used_mib")
		memTotal := firstIntNested(item, "mem_usage.total_vram.value", "vram.total_mb", "vram_total_mib")
		util := firstIntNested(item, "usage.gfx_activity.value", "gpu_use")
		temp := firstIntNested(item, "temperature.edge.value", "temperature.hotspot.value", "temp_c")
		pwr := firstFloatNested(item, "power.socket_power.value", "power_w")
		out = append(out, GPUInfo{
			Index:          i,
			Name:           name,
			Vendor:         "amd",
			MemoryUsedMiB:  memUsed,
			MemoryTotalMiB: memTotal,
			UtilPercent:    util,
			TempC:          temp,
			PowerDrawW:     pwr,
		})
	}
	return out
}

func parseROCmSMIJSON(raw []byte) []GPUInfo {
	var m map[string]map[string]any
	if err := json.Unmarshal(bytes.TrimSpace(raw), &m); err != nil {
		return nil
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		if strings.HasPrefix(strings.ToLower(k), "card") {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)

	var out []GPUInfo
	for idx, k := range keys {
		card := m[k]
		name := firstStringNested(card, "Card Series", "Card model", "Market Name")
		if name == "" {
			name = "AMD GPU (" + k + ")"
		}
		usedBytes := firstFloatNested(card, "VRAM Total Used Memory (B)")
		totalBytes := firstFloatNested(card, "VRAM Total Memory (B)")
		util := firstIntNested(card, "GPU use (%)")
		temp := firstIntNested(card, "Temperature (Sensor edge) (C)", "Temperature (Sensor junction) (C)")
		pwr := firstFloatNested(card, "Average Graphics Package Power (W)")
		out = append(out, GPUInfo{
			Index:          idx,
			Name:           name,
			Vendor:         "amd",
			MemoryUsedMiB:  int(usedBytes / (1024 * 1024)),
			MemoryTotalMiB: int(totalBytes / (1024 * 1024)),
			UtilPercent:    util,
			TempC:          temp,
			PowerDrawW:     pwr,
		})
	}
	return out
}

func lookupNested(m map[string]any, dotted string) (any, bool) {
	if val, ok := m[dotted]; ok {
		return val, true
	}
	cur := any(m)
	for _, seg := range strings.Split(dotted, ".") {
		nextMap, ok := cur.(map[string]any)
		if !ok {
			return nil, false
		}
		val, exists := nextMap[seg]
		if !exists {
			return nil, false
		}
		cur = val
	}
	return cur, true
}

func firstStringNested(m map[string]any, paths ...string) string {
	for _, p := range paths {
		if v, ok := lookupNested(m, p); ok && v != nil {
			if s := strings.TrimSpace(toString(v)); s != "" {
				return s
			}
		}
	}
	return ""
}

func firstFloatNested(m map[string]any, paths ...string) float64 {
	for _, p := range paths {
		if v, ok := lookupNested(m, p); ok && v != nil {
			if f, ok := toFloat(v); ok {
				return f
			}
		}
	}
	return 0
}

func firstIntNested(m map[string]any, paths ...string) int {
	return int(firstFloatNested(m, paths...))
}

func toString(v any) string {
	switch t := v.(type) {
	case string:
		return t
	default:
		return ""
	}
}

func toFloat(v any) (float64, bool) {
	switch t := v.(type) {
	case float64:
		return t, true
	case int:
		return float64(t), true
	case string:
		s := strings.TrimSpace(strings.TrimSuffix(t, "%"))
		f, err := strconv.ParseFloat(s, 64)
		return f, err == nil
	default:
		return 0, false
	}
}
