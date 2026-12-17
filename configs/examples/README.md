# Example Configurations

Copy any of these starter files into your active LlamaWatcher Run Configs directory (or create a matching starter directly from `+ New` in the dashboard):

- `_app.yaml` — Global server defaults (`host: 127.0.0.1`, `port: 7860`, runtime paths, health intervals).
- `gemma-4-e2b.yaml` — Lightweight single-GPU `llama.cpp` config for Gemma 4 E2B.
- `qwen4-35b-a3b.yaml` — Balanced single-GPU MoE + MTP `llama.cpp` baseline for Qwen4-35B-A3B.
- `qwen4-35b-a3b-basalt.yaml` — NVIDIA RTX 50-series / Blackwell `Basalt` starter config for Qwen4-35B-A3B `.basalt` packs.
- `basalt-moe-qwen4-35b-dual128k.yaml` — Multi-client RTX 5090 / Blackwell `Basalt` config (`2` concurrent slots, `262K` locked `int8` KV pool for `2×128K` non-queueing agent + subagent/user workloads).
- `basalt-moe-gemma4-26b.yaml` — Verified RTX 5090 / Blackwell `Basalt` MoE config for Gemma 4 26B-A4B NVFP4/FP8 (`.basalt` pack).
