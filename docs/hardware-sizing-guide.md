# Hardware Sizing & Default Constraints Guide

LlamaWatcher's **Recommended for Your PC** engine sizes out-of-the-box local LLM configurations for real coding and agentic harnesses (`pi`, `opencode`, Claude Code-style loops, local RAG/tool chains) without guessing blindly or crashing with day-one CUDA OOMs.

This guide explains **why** every default constraint is set where it is, shares our **empirical RTX 5090 calibration results across 8 GB – 32 GB footprints**, and shows you **how to relax those defaults** when your hardware or OS permits.

---

## 1. Why the Default Constraints Exist

Every auto-sized recommendation starts from five deliberate, conservative defaults:

### 1.1 Single Largest GPU Targeting
- **Default:** LlamaWatcher inspects all detected GPUs and sizes exclusively against the **single largest GPU by VRAM capacity**, explicitly pinning the generated YAML (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=<idx>`, `--gpu 0` / `--device CUDA0`) to that card.
- **Why:** Many local AI gaming PCs have a primary high-VRAM GPU alongside a secondary display card or integrated GPU. Automatically splitting layers across mismatched cards degrades PCIe latency and causes unpredictable desktop stutter.
- **How to relax:** If you intentionally run homogeneous or asymmetric multi-GPU setups, see [`configs/examples/multi-gpu-tensor-split-example.yaml`](../configs/examples/multi-gpu-tensor-split-example.yaml) for explicit `--tensor-split` and `--override-tensor` patterns.

### 1.2 Windows Desktop + Browser Headroom Reserve
- **Default:** LlamaWatcher assumes a normal **Windows 10/11 desktop environment running a browser with the LlamaWatcher dashboard open**, reserving VRAM and system RAM before sizing weights and KV cache:

| GPU VRAM Tier | Windows Desktop Reserve (Default) | Usable VRAM (Default) | Headless Linux Reserve | Recovered Headroom |
|---|---:|---:|---:|---:|
| **8 GB Floor** | ~1.2 GiB | ~6.8 GiB | ~0.35 GiB | **+0.85 GiB** |
| **12 GB Gaming** | ~1.4 GiB | ~10.6 GiB | ~0.40 GiB | **+1.00 GiB** |
| **16 GB Gaming** | ~1.6 GiB | ~14.4 GiB | ~0.40 GiB | **+1.20 GiB** |
| **24 GB Workstation** | ~1.9 GiB | ~22.1 GiB | ~0.40 GiB | **+1.50 GiB** |
| **32 GB Flagship (RTX 5090)** | ~2.2 GiB | ~29.8 GiB | ~0.40 GiB | **+1.80 GiB** |

- **Why:** Desktop compositors (DWM), browser GPU acceleration, and display framebuffers consume 1–2.2 GiB of VRAM. Packing a model to 99% of raw VRAM looks great on paper until opening a tab triggers shared-memory paging and cuts token speed by 5×.
- **How to relax:** On a headless Linux server or a secondary GPU with no monitors attached, use the **Headless Linux** preset (or compare [`qwen4-35b-a3b-windows-desktop.yaml`](../configs/examples/qwen4-35b-a3b-windows-desktop.yaml) against [`qwen4-35b-a3b-headless-linux.yaml`](../configs/examples/qwen4-35b-a3b-headless-linux.yaml)) to recover 1.0–1.8 GiB for a higher quant or larger context window.

### 1.3 Single-Slot Baseline (`parallel: 1` / `max-running: 1`)
- **Default:** Every starter recommendation sets `parallel: 1` (`llama.cpp` / `Strata`) or `max-running: 1` (`Basalt`).
- **Why:** Multi-slot concurrency divides your KV cache budget across slots immediately at startup. Sizing for one active task chain out of the box guarantees full context headroom and zero surprise truncation.
- **How to relax:** Once your baseline passes benchmarks with comfortable free VRAM (visible in `Copy AI Context`), step up `parallel: 2` / `max-running: 2` (see [`configs/examples/basalt-moe-qwen4-35b-dual128k.yaml`](../configs/examples/basalt-moe-qwen4-35b-dual128k.yaml)).

### 1.4 64K Agentic Context Baseline vs. 32K Higher-Intelligence Alternate
- **Default:** LlamaWatcher targets **≥ 64K context** (scaling up to **128K–262K** on 24–32 GB GPUs) because real agentic coding harnesses (`pi`, `opencode`) quickly consume 35K–60K tokens across system prompts, tool schemas, file reads, and diffs.
- **8 GB Floor Exception:** On 8 GB cards (~6.8 GiB usable), LlamaWatcher allows stepping down to a **32K floor** to fit a 9B-class model while keeping a 64K-capable fast edge model (`Gemma-4-E4B`) right beside it.
- **Automatic 32K Higher-Intelligence Alternate:** Whenever shrinking context from **64K → 32K** unlocks a strictly higher intelligence tier (for example, fitting **Qwen3.8-27B `UD-IQ4_XS`** on a **16 GB** GPU!), LlamaWatcher surfaces an explicit toggle right on the recommendation card clearly noting its intent: *higher 1-shot accuracy at 32K vs. longer-running 64K task chains*.

### 1.5 Q4-Class Sweet Spots for Real-World Time-to-Task-Completion
- **Default:** Prioritizes modern 4-bit sweet-spot quantizations (`UD-Q4_K_XL`, `UD-IQ4_XS`, native Blackwell `NVFP4`, Strata `Compact`/`Balanced`/`Ultra`) rather than `Q8_0` or `BF16`.
- **Why:** Modern dynamic 4-bit quants preserve nearly full task accuracy while cutting VRAM bandwidth pressure in half — delivering the fastest real-world **time-to-task-completion** while leaving headroom for large KV caches.

---

## 2. Recommended Engine Selection Rules

LlamaWatcher curates **3 slots per engine** (`Flagship`, `Fast Daily Driver`, `Specialist`) and highlights a recommended engine based on your hardware:

| Hardware Pattern | Recommended Engine | Why |
|---|---|---|
| **NVIDIA RTX 50-series (Blackwell, SM 120) with ≥16 GB VRAM** | **Basalt** | Native NVFP4/FP8 kernels, integrated MTP speculative drafting, and minimal KV overhead deliver 350–870 tok/s on RTX 5090. |
| **Low/Mid VRAM (≤16 GB) + High System RAM (≥48 GB)** | **Strata** | Tiered VRAM/RAM Mixture-of-Experts streaming caches hot experts on GPU while streaming cold experts from host RAM cleanly. |
| **128 GB+ Unified Memory (DGX Spark, Mac Studio, Strix Halo)** | **Strata / llama.cpp** | Large shared pool lets you pair a fast daily driver (`Qwen4-35B-A3B`) with a frontier MoE specialist (`DeepSeek-V4.1-Flash-1214`). |
| **General 8–24 GB Gaming PCs (NVIDIA RTX 30/40, AMD, Intel Arc, Apple ≤64 GB)** | **llama.cpp** | Broadest GGUF quant ecosystem, rock-solid 8 GB floor coverage, and universal backend support (CUDA, Vulkan, ROCm, Metal). |

---

## 3. Empirical RTX 5090 Calibration Matrix (8 GB Floor → 32 GB Flagship)

All measurements below were captured directly on **GPU 0 (`NVIDIA GeForce RTX 5090`, 32,607 MiB)** running real LlamaWatcher benchmark suites (`smoke-fast`, `practical-rigor`, `deep-context` [48K + 112K], and `frontier-hard`). Note that raw `tok/s` scales proportionally with memory bandwidth on smaller GPUs, while **Peak VRAM, Intelligence, and Context Limits transfer directly** to cards of each target VRAM class.

| Target Tier | Engine | Model & Quant | Ctx / KV | Peak VRAM | `practical-rigor` IQ / Value | `deep-context` IQ (48K / 112K) | `frontier-hard` IQ | Measured Gen t/s (RTX 5090) |
|---|---|---|---|---:|---:|---:|---:|---:|
| **8 GB Floor** | `llama.cpp` | Gemma-4-E2B `Q4_K_M` | 32K / `q8_0` | **2.26 GiB** | 69.6 / 64.9 | **0.0** (`CONTEXT_LIMIT`) | — | 346.6 t/s |
| **8 GB Floor** | `llama.cpp` | Gemma-4-E4B `UD-Q4_K_XL` | 64K / `q8_0` | **4.52 GiB** | 54.8 / 44.9 | **40.0** (48K partial) | — | 223.3 t/s |
| **8 GB Floor** | `llama.cpp` | Qwen3.5-9B `UD-Q4_K_XL` | 32K / `q8_0` | **6.44 GiB** | 18.5 / 9.7 | **0.0** (`CONTEXT_LIMIT`) | — | 217.2 t/s |
| **12 GB** | `llama.cpp` | Gemma-4-12B `UD-Q4_K_XL` | 64K / `q8_0` | **8.44 GiB** | 46.5 / 33.2 | **50.0** (48K pass) | — | 136.4 t/s |
| **16 GB (64K)** | `llama.cpp` | Gemma-4-26B-A4B `UD-IQ4_XS` | 64K / `q8_0` | **14.49 GiB** | 18.5 / 9.7 | **50.0** (48K pass) | — | 209.7 t/s |
| **16 GB (32K Alt)** | `llama.cpp` | **Qwen3.8-27B `UD-IQ4_XS`** | 32K / `q4_0` | **14.02 GiB** | **80.0 / 60.4** | **0.0** (`CONTEXT_LIMIT`) | — | 92.3 t/s |
| **12–16 GB Sweet Spot** | `llama.cpp` | **Muse-Glimmer-1.5-30B `GSQ-RCO IQ3_XXS`** | 64K / 128K (`q8_0`) | **10.83 GiB** (64K) | **100.0 / 87.3** | **100.0** (48K + 112K!) | **100.0** | 107.1 t/s |
| **16 GB + DFlash-2** | `llama.cpp` | **Muse-Glimmer-1.5-30B `IQ3_XXS` + `DFlash-2`** | 128K / `q8_0` | **13.86 GiB** | **100.0 / 95.1** | **100.0** (48K + 112K!) | **100.0** | **326.0 t/s** |
| **16 GB Blackwell** | `basalt` | **Gemma-4-12B-it `F8`** | 64K / `fp8` | **13.93 GiB** | **67.0 / 50.4** | **50.0** (48K pass) | — | 351.9 t/s |
| **24 GB Blackwell Dense** | `basalt` | **Muse-Glimmer-1.5-30B `NVFP4`** *(DFlash-2)* | 128K / `int8` | **18.51 GiB** | **100.0 / 89.7** | **100.0** (48K + 112K!) | **100.0** | **598.7–672.7 t/s** |
| **24 GB** | `basalt` | **Gemma-4-26B-A4B `NVFP4-F8`** | 128K / `fp8` | **17.31 GiB** | **82.0 / 62.8** | **90.0** (48K + 112K!) | — | 562.6 t/s |
| **24 GB** | `llama.cpp` | **Qwen3.8-27B `UD-Q5_K_M`** | 64K / `q8_0` | **20.63 GiB** | **80.0 / 55.1** | **50.0** (48K pass) | — | 71.1 t/s |
| **16–32 GB MoE** | `strata` | **Qwen4-35B-A3B `Compact`** | 64K / auto | **17.6–22.8 GiB*** | **100.0 / 97.5** | **50.0** (48K pass) | — | 495.9 t/s |
| **32 GB Flagship** | `llama.cpp` | **Qwen4-35B-A3B `UD-Q4_K_XL`** | 128K / `q8_0` | **24.99 GiB** | **100.0 / 94.9** | **100.0** (48K + 112K!) | **100.0** | 198.6 t/s |
| **32 GB Blackwell** | `basalt` | **Qwen4-35B-A3B `NVFP4`** | 128K / `int8` | **21.86 GiB** | **100.0 / 98.8** | **100.0** (48K + 112K!) | **100.0** | **790.7 t/s** |

*\*Strata auto-fills its hot-expert VRAM pool up to `TotalVRAM - vram-reserve-mib` (caching 10,240 experts on a 32 GB GPU); on 12–16 GB cards it shrinks the hot-expert pool and streams cold experts from host RAM.*

### What the Scores Make Clear
1. **The 8 GB Floor Reality:** Tiny models feel fast (`200+ t/s` on 5090, `45–80 t/s` on 8 GB GPUs) and pass simple smoke checks, but hit a hard wall on multi-step `practical-rigor` (`18.5–69.6`) and fail `deep-context` (`0.0 CONTEXT_LIMIT` at 32K).
2. **The 16 GB 64K-vs-32K Tradeoff:** On 16 GB `llama.cpp`, trading 64K context down to 32K unlocks `Qwen3.8-27B UD-IQ4_XS` (`14.02 GiB`), jumping **`+33.5` points on `practical-rigor` (`80.0`)** while clearly sacrificing `deep-context` (`0.0`).
3. **Why 24–32 GB + Qwen4-35B-A3B & Muse-Glimmer-1.5-30B Are the Sweet Spots:**
   - **Qwen4-35B-A3B (`Basalt NVFP4`, `21.9 GiB`)** remains the fastest all-round 32 GB Blackwell flagship (`791–870 tok/s`, Value `98.8`, zero overthink, `+154 MiB` for `262K`).
   - **Muse-Glimmer-1.5-30B (`Basalt NVFP4`, `18.5 GiB` VRAM / `1.4 GiB` RAM, `599–673 tok/s`)** brings **100.0 IQ across all 4 tiers** down to **24 GB Blackwell cards**, while **`GSQ-RCO IQ3_XXS` + `DFlash-2` (`13.86 GiB` at `128K`, `326–374 tok/s`)** brings that exact same **100.0 IQ** all the way down to **16 GB `llama.cpp` gaming PCs** (even **12 GB Headless** at `10.83 GiB` without drafter)!

---

## 4. Measured Speed-Tier Badges

LlamaWatcher attaches speed-tier badges **strictly from real measured benchmark runs** (`avg_gen_tps > 0`) — never fabricated from estimates:

| Measured `avg_gen_tps` | Badge | Real-World Usability |
|---|---|---|
| **< 5 tok/s** | `too-slow` | Too slow for interactive chat or agent loops |
| **5 – 15 tok/s** | `human-reading` | Human reading pace; tolerable for patient async/background work |
| **15 – 30 tok/s** | `agentic-poor` | Usable for unattended cron/background agents |
| **30 – 50 tok/s** | `agentic-medium` | Minimum sweet spot where live pair-coding becomes viable |
| **50 – 90 tok/s** | `agentic-fast` | Comfort zone — snappy, responsive daily-driver throughput |
| **90+ tok/s** | `agentic-plaid` | *"They've gone to plaid!"* (CSS tartan badge) — ultra-fast multi-step agent loops |

---

## 5. Springboarding Further: Tune with AI (`Copy AI Context`)

LlamaWatcher intentionally **does not embed inference** or guess heuristic optimization tips. Once your baseline config starts and runs a benchmark:

1. Open your config in **Config & Logs** and click **Copy AI Context**.
2. LlamaWatcher bundles your exact YAML, CLI command, detected hardware tier & headroom reserve, latest benchmark scores + measured **Speed-Tier**, **observed `gpu_snapshot` free VRAM headroom**, catalog sibling options, and recent server logs.
3. Paste into your preferred coding agent or chat model, get a refined ```yaml block, and click **Paste & Test** to apply and benchmark the improvement apples-to-apples on the Pareto chart.
