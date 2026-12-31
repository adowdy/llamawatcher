package forensics

import (
	"strings"
)

type patternRule struct {
	category string
	label    string
	summary  string
	substrs  []string
}

var crashRules = []patternRule{
	{
		category: "cuda_oom",
		label:    "CUDA Out of Memory",
		summary:  "GPU ran out of VRAM during model/KV allocation; lower ctx-size, cache-type, or offload more MoE experts to CPU.",
		substrs:  []string{"out of memory", "cuda_error_out_of_memory", "cudamalloc failed", "failed to allocate", "vk::outofdevicememoryerror", "insufficient vram"},
	},
	{
		category: "gpu_error",
		label:    "GPU / CUDA Runtime Error",
		summary:  "GPU backend reported a driver/kernel error; verify CUDA runtime DLLs and GPU visibility.",
		substrs:  []string{"cuda error", "ggml_cuda", "cublas", "hip error", "rocm", "sycl", "metal error", "vulkan error"},
	},
	{
		category: "port_in_use",
		label:    "Port Conflict",
		summary:  "Configured TCP port is already bound by another process.",
		substrs:  []string{"address already in use", "failed to listen", "bind() failed", "only one usage of each socket address"},
	},
	{
		category: "model_load",
		label:    "Model Load / Pack Error",
		summary:  "Model file could not be opened, parsed, or matched with the selected engine.",
		substrs:  []string{"failed to load model", "error loading model", "invalid gguf", "no such file or directory", "cannot open file", "basalt", "strata:"},
	},
	{
		category: "segfault",
		label:    "Native Crash / Abort",
		summary:  "Inference process aborted unexpectedly (signal / access violation).",
		substrs:  []string{"segmentation fault", "sigsegv", "sigabrt", "access violation", "fatal error", "panic:"},
	},
}

// AnalyzeCrashLogs scans recent server output lines for CUDA/OOM/port/load failure patterns.
func AnalyzeCrashLogs(lines []string) (category, summary string, matched, excerpt []string) {
	if len(lines) > 25 {
		excerpt = append([]string{}, lines[len(lines)-25:]...)
	} else {
		excerpt = append([]string{}, lines...)
	}

	seenLabel := map[string]bool{}
	for _, raw := range lines {
		low := strings.ToLower(raw)
		for _, rule := range crashRules {
			for _, sub := range rule.substrs {
				if strings.Contains(low, sub) {
					if category == "" {
						category = rule.category
						summary = rule.summary
					}
					if !seenLabel[rule.label] {
						seenLabel[rule.label] = true
						matched = append(matched, rule.label)
					}
					break
				}
			}
		}
	}
	if category == "" {
		category = "unknown"
		summary = "Server process exited unexpectedly; inspect log excerpt for details."
	}
	return category, summary, matched, excerpt
}
