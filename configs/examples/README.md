# Example Configurations

Copy any of these starter files into your active LlamaWatcher Run Configs directory (or create a matching starter directly from `+ New` in the dashboard). All example run configs include a commented-out `# api-key-file: ${secret_file:engine_api_key}` line (`# api-key: ${secret:engine_api_key}` for Strata) so you can uncomment one line in the UI to enable API key auth, and all single-slot examples include a commented-out `# parallel: 2` (`# max-running: 2` for Basalt) line so you can uncomment one line to enable **Concurrent 2** sessions:

- `_app.yaml` — Global server defaults (`host: 127.0.0.1`, `port: 7860`, runtime paths, health intervals).
- `hello-world-qwen25-0.5b.yaml` — Universal **"Hello World"** starter (~491 MB, `Qwen2.5-0.5B-Instruct Q4_K_M`, 4K context) that runs on virtually any PC (CPU-only or GPU) to verify your engine and open browser chat in seconds.
- `gemma-4-e2b.yaml` — Lightweight single-GPU `llama.cpp` config for Gemma 4 E2B.
- `qwen38-27b-dense-baseline.yaml` — Single-slot **32 GB dense 27B** `llama.cpp` baseline (`Qwen3.8-27B UD-Q5_K_M`, `262K` `Q8_0` KV cache).
- `qwen4-35b-a3b.yaml` — Balanced single-GPU MoE + MTP `llama.cpp` baseline for Qwen4-35B-A3B.
- `qwen4-35b-a3b-basalt.yaml` — NVIDIA RTX 50-series / Blackwell `Basalt` starter config for Qwen4-35B-A3B `.basalt` packs.
- `basalt-qwen4-35b-max-cap-512k.yaml` — Single-slot RTX 5090 / Blackwell **Basalt Max Capability** profile (`512K` INT8 near-lossless KV pool, MTP speculative decoding, and anti-loop/tool guardrails).
- `basalt-moe-qwen4-35b-dual128k.yaml` — Multi-client RTX 5090 / Blackwell `Basalt` config (`2` concurrent slots, `262K` locked `int8` KV pool for `2×128K` non-queueing agent + subagent/user workloads).
- `basalt-moe-gemma4-26b.yaml` — Verified RTX 5090 / Blackwell `Basalt` MoE config for Gemma 4 26B-A4B NVFP4/FP8 (`.basalt` pack).
- `qwen4-35b-a3b-windows-desktop.yaml` & `qwen4-35b-a3b-headless-linux.yaml` — Contrasting **Windows Desktop vs. Headless Linux** pair showing how recovering ~1.8 GiB of desktop VRAM unlocks 262K context or a higher quant.
- `multi-gpu-tensor-split-example.yaml` — Annotated **Multi-GPU** reference config (`--device CUDA0,CUDA1`, `--tensor-split`, `--override-tensor`) to extrapolate beyond LlamaWatcher's single-largest-GPU default.
- `strata-moe-qwen4-35b-compact.yaml` — Verified **Strata** tiered VRAM+RAM MoE starter (`Qwen4-35B-A3B Compact`, `64K`, `parallel: 1`, desktop VRAM reserve).
- `muse-glimmer-1.5-30b-basalt-nvfp4.yaml` — Verified RTX 50-series **Basalt (`v0.10+`)** config for **Muse-Glimmer-1.5-30B NVFP4** + built-in DFlash-2 (`18.5 GiB` peak VRAM, `1.4 GiB` RAM, `100.0` IQ across all 4 suites at `599–673 tok/s`).
- `muse-glimmer-1.5-30b-gsq-rco-iq3xxs.yaml` — Minimal-footprint `llama.cpp` sweet spot for **Muse-Glimmer-1.5-30B GSQ-RCO `IQ3_XXS`** (`10.8 GiB` peak at 64K, `99.7%` BF16 retention, `100.0` IQ across all 4 suites).
- `muse-glimmer-1.5-30b-gsq-rco-iq3xxs-dflash.yaml` — 16 GB `llama.cpp` rocket pairing **GSQ-RCO `IQ3_XXS` + `DFlash-2 Q4_K`** drafter (`13.86 GiB` peak at `128K`, `326–374 tok/s`, `100.0` IQ across all 4 suites).
- `tier-8gb-gemma4-e4b-64k.yaml`, `tier-12gb-gemma4-12b-64k.yaml`, `tier-16gb-basalt-gemma4-12b-fp8.yaml`, `tier-16gb-qwen38-27b-32k-high-intel.yaml` — Empirically calibrated reference configs spanning the 8 GB floor, 12 GB, and 16 GB tiers (all include commented-out `# api-key-file: ${secret_file:engine_api_key}` and `# parallel: 2` / `# max-running: 2` lines ready to uncomment; change `host: 127.0.0.1` if local-only).
- `tier-24gb-64ram-strata-qwen38-flash-next.yaml` — Hypothetical (unverified) **24 GB VRAM + 64 GB RAM** Strata config for `Qwen3.8-Flash-Next` (`IQ3_XXS`, 128K) based on community high-RAM Strata guidance (requires 64 GB system RAM).
- `shared-pair-rtx5090-basalt-glimmer-nvfp4-2x128k.yaml` — Verified RTX 5090 **Concurrent 2** (`18.7 GiB` peak VRAM, `2×128K` dynamic pool): loads **Muse-Glimmer-1.5-30B NVFP4** once directly on `0.0.0.0:8082` for harness-level orchestration (e.g. Hermes `delegation.max_concurrent_children: 2` + `delegation.reasoning_effort: low`) — **2.9× faster** on 10K-planner overlap (`3.64s`) and **3.6× faster** on 2× subagent burst (`2.43s`, `635 tok/s` aggregate, `5/5` JSON) than loading two separate models.
- `shared-pair-rtx5090-basalt-qwen4-nvfp4-2x128k.yaml` — Verified RTX 5090 **Concurrent 2 MoE** (`20.8 GiB` peak VRAM, `2×128K`): loads **Qwen4-35B-A3B NVFP4** once directly on `0.0.0.0:8082` for Hermes delegation (`reasoning_effort: none`, `720–827 tok/s`, `3/3` coding JSON in `1.94s`, `2.60s` 10K overlap).
- `shared-pair-16gb-glimmer-iq3xxs-2x64k.yaml` — Verified **16 GB tier Concurrent 2** (`11.3 GiB` peak VRAM, `2×64K`): unlocks concurrent 30B `100.0 IQ` planner + subagent on 16 GB GPUs (`5.26s` 2× burst at `205 tok/s` aggregate, `5/5` JSON — faster than a 29 GiB 2-model pair).
- `pair-rtx5090-glimmer-nvfp4-glimmer-iq3xxs.yaml` — Verified RTX 5090 **Dual-Model Pair** (`28.6 GiB` peak VRAM) for side-by-side benchmarking against Shared-Weights P2 (`10.59s` overlap, `8.81s` 2× burst, `5/5` JSON).
- `pair-rtx5090-glimmer-nvfp4-gemma4-e4b.yaml` — Verified RTX 5090 **Big + Small Dual-Model Pair** (`22.1 GiB` peak VRAM: Basalt Glimmer 30B + Gemma 4 E4B 32K) for direct comparison (`7.76s` overlap, `8.12s` 2× burst, `3/5` JSON).

See also [`docs/hardware-sizing-guide.md`](../../docs/hardware-sizing-guide.md) for the full default-constraints rationale and RTX 5090 empirical calibration matrix (8 GB – 32 GB).
