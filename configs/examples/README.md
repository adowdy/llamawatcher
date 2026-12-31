# Example Configurations

Copy any of these starter files into your active LlamaWatcher Run Configs directory (or create a matching starter directly from `+ New` in the dashboard):

- `_app.yaml` — Global server defaults (`host: 127.0.0.1`, `port: 7860`, runtime paths, health intervals).
- `gemma-4-e2b.yaml` — Lightweight single-GPU `llama.cpp` config for Gemma 4 E2B.
- `qwen4-35b-a3b.yaml` — Balanced single-GPU MoE + MTP `llama.cpp` baseline for Qwen4-35B-A3B.
- `qwen4-35b-a3b-basalt.yaml` — NVIDIA RTX 50-series / Blackwell `Basalt` starter config for Qwen4-35B-A3B `.basalt` packs.
- `basalt-moe-qwen4-35b-dual128k.yaml` — Multi-client RTX 5090 / Blackwell `Basalt` config (`2` concurrent slots, `262K` locked `int8` KV pool for `2×128K` non-queueing agent + subagent/user workloads).
- `basalt-moe-gemma4-26b.yaml` — Verified RTX 5090 / Blackwell `Basalt` MoE config for Gemma 4 26B-A4B NVFP4/FP8 (`.basalt` pack).
- `qwen4-35b-a3b-windows-desktop.yaml` & `qwen4-35b-a3b-headless-linux.yaml` — Contrasting **Windows Desktop vs. Headless Linux** pair showing how recovering ~1.8 GiB of desktop VRAM unlocks 262K context or a higher quant.
- `multi-gpu-tensor-split-example.yaml` — Annotated **Multi-GPU** reference config (`--device CUDA0,CUDA1`, `--tensor-split`, `--override-tensor`) to extrapolate beyond LlamaWatcher's single-largest-GPU default.
- `strata-moe-qwen4-35b-compact.yaml` — Verified **Strata** tiered VRAM+RAM MoE starter (`Qwen4-35B-A3B Compact`, `64K`, `parallel: 1`, desktop VRAM reserve).
- `muse-glimmer-1.5-30b-basalt-nvfp4.yaml` — Verified RTX 50-series **Basalt (`v0.10+`)** config for **Muse-Glimmer-1.5-30B NVFP4** + built-in DFlash-2 (`18.5 GiB` peak VRAM, `1.4 GiB` RAM, `100.0` IQ across all 4 suites at `599–673 tok/s`).
- `muse-glimmer-1.5-30b-gsq-rco-iq3xxs.yaml` — Minimal-footprint `llama.cpp` sweet spot for **Muse-Glimmer-1.5-30B GSQ-RCO `IQ3_XXS`** (`10.8 GiB` peak at 64K, `99.7%` BF16 retention, `100.0` IQ across all 4 suites).
- `muse-glimmer-1.5-30b-gsq-rco-iq3xxs-dflash.yaml` — 16 GB `llama.cpp` rocket pairing **GSQ-RCO `IQ3_XXS` + `DFlash-2 Q4_K`** drafter (`13.86 GiB` peak at `128K`, `326–374 tok/s`, `100.0` IQ across all 4 suites).
- `tier-8gb-gemma4-e4b-64k.yaml`, `tier-12gb-gemma4-12b-64k.yaml`, `tier-16gb-basalt-gemma4-12b-fp8.yaml`, `tier-16gb-qwen38-27b-32k-high-intel.yaml` — Empirically calibrated reference configs spanning the 8 GB floor, 12 GB, and 16 GB tiers (all pre-wired for `0.0.0.0:8082` + `${secret_file:engine_api_key}`; change `host: 127.0.0.1` if local-only).
- `tier-24gb-64ram-strata-qwen38-flash-next.yaml` — Hypothetical (unverified) **24 GB VRAM + 64 GB RAM** Strata config for `Qwen3.8-Flash-Next` (`IQ3_XXS`, 128K) based on community high-RAM Strata guidance (requires 64 GB system RAM).
- `pair-rtx5090-glimmer-nvfp4-glimmer-iq3xxs.yaml` — Verified RTX 5090 **Dual 100.0-IQ Coding Pair** managing **Muse-Glimmer-1.5-30B NVFP4** (`Basalt`, 256K, alias `planner`, `361–673 tok/s`) + **Muse-Glimmer-1.5-30B GSQ-RCO IQ3_XXS** (`llama.cpp`, 32K, `reasoning-effort: low`, alias `subagent`, `112 tok/s`, `100.0 IQ`) simultaneously behind LlamaWatcher's built-in `0.0.0.0:8082` Pair Mux proxy (`28.4 / 31.8 GiB` measured combined GPU 0 VRAM; optional `parallel: 2` fits on subagent).
- `pair-rtx5090-glimmer-nvfp4-gemma4-e4b.yaml` — Lightweight RTX 5090 **Dual-Model Pair** variant managing **Muse-Glimmer-1.5-30B NVFP4** (`Basalt`, 256K, alias `planner`) + **Gemma 4 E4B** (`llama.cpp`, 32K, alias `subagent`, `232 tok/s`) in `21.9 / 31.8 GiB` VRAM when extra desktop VRAM headroom is preferred over coding-tier subagent intelligence.

See also [`docs/hardware-sizing-guide.md`](../../docs/hardware-sizing-guide.md) for the full default-constraints rationale and RTX 5090 empirical calibration matrix (8 GB – 32 GB).
