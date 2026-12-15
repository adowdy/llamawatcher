# LlamaWatcher — Product & Engineering Specification

> **Purpose:** Self-contained specification and build prompt describing the requirements, architecture, security model, UX, and roadmap of **LlamaWatcher**.
>
> Sections clearly distinguish **Current v1 (Implemented)**, **Planned UX & Core Milestones**, and **Longer-Term Roadmap**.

---

## 1. Vision, Positioning & Target Use Case

Build **LlamaWatcher** as a **lightweight, zero-bloat alternative to LM Studio** built directly on top of `llama.cpp` (`llama-server`):

- **Drop-in simplicity for newcomers:** Minimal first-run setup (password, workspace directory, optional runtime + GGUF model pull) so anyone can drop the binary on their computer and start running local models within minutes.
- **Maximum customizability for power users:** Full direct access to readable per-experiment YAML files, raw `llama-server` CLI flags, side-by-side `llama.cpp` runtime builds (`runtime_dir`), environment variables, and live CLI previews.
- **Desktop-first & server-ready:** Native **Windows** system-tray app with silent background execution (`-H=windowsgui`), portable across **Linux** (`--headless` / systemd) and **macOS**.

### Problems It Solves
1. **Per-model & per-hardware config friction:** Different local models and hardware rigs require vastly different `llama-server` flags (multi-GPU device splits, partial CPU/MoE offload, context length, KV-cache quantization, tensor overrides, speculative decoding) and comparing multiple `llama.cpp` builds side-by-side.
2. **Manual PowerShell & silent crashes:** Replaces manual PowerShell launch/kill scripts with direct child-process supervision, live stdout/stderr log visibility, `/health` polling, and crash recovery.
3. **Practical local LLM benchmarking:** Runs fast smoke checks and rigorous, background-safe agentic/coding/ops/data/long-context benchmarks against a running model, scoring **Speed vs. Intelligence** while penalizing thinking loops and overthinking.
4. **Secure remote visibility & control:** Exposes a single web portal accessible locally and across trusted LAN / VPN / MeshNet peers without exposing an unauthenticated control plane.

---

## 2. Architecture & Tech Stack

### Current v1 (Implemented)
- **Language & Packaging:** Go (`github.com/adowdy/llamawatcher`), compiled to a single standalone executable with the web dashboard embedded via `embed.FS` and zero external runtime dependencies.
- **Windows GUI Binary:** Built with `-ldflags "-H=windowsgui"` so no console window opens on double-click; diagnostics append to `data/llamawatcher.log`. Background subprocesses (`nvidia-smi`, temporary `go test` runs, `llama-server`) suppress console window popups (`HideWindow: true` / `CREATE_NO_WINDOW` / `CREATE_NEW_PROCESS_GROUP`).
- **Linux Cross-Compilation:** Compiles cleanly with `GOOS=linux GOARCH=amd64`, with `--headless` mode for CLI/systemd servers and OS-specific boundaries isolated behind build tags.
- **Package Layout:**
  - `main.go` — CLI flags (`--configs`, `--host`, `--port`, `--headless`, `--start`, `--autostart`, `--reset-password`), startup restore, HTTP server, and tray loop.
  - `internal/config/` — YAML config loader, validation, and deterministic CLI command builder.
  - `internal/runner/` — Child process lifecycle, Job Object / process-group teardown, priority, SSE log ring buffer, `/health` poller, and `auto_restart` circuit breaker.
  - `internal/gpu/` — Cross-platform NVIDIA GPU telemetry via `nvidia-smi`.
  - `internal/tray/` — System tray icon, dynamic status label, and menu actions.
  - `internal/autostart/` — Windows per-user Startup registry toggle (`HKCU`) and last-running model state persistence (`data/state.json`).
  - `internal/auth/` — Loopback-only first-run setup wizard, PBKDF2-SHA256 credentials, rate limiting, and session cookie middleware.
  - `internal/bench/` — Pluggable benchmark registry, streaming OpenAI client with loop guard, Speed-vs-Intelligence scoring, built-in suites, YAML custom suites, and JSONL history store.
  - `internal/web/` — Authenticated REST + SSE API and embedded single-page dashboard (`internal/web/static/index.html`).

---

## 3. Configuration System & Authoring UX (`configs/`)

### Current v1 (Implemented)
- **Global App Config (`configs/_app.yaml`):** Holds dashboard `server.host` (safe public default `127.0.0.1`; opt-in `0.0.0.0` for LAN/VPN), `server.port` (`7860`), and `defaults` (`runtime_dir`, `binary`, `health_path`, `health_interval_ms`, `startup_timeout_sec`, `log_lines`).
- **Per-Run Configs (`configs/<id>.yaml`):** One YAML file per model or parameter experiment (`_` files skipped as run targets), supporting:
  - `name`, `description`, `runtime_dir`, `binary`, `priority` (`normal` | `below_normal` | `high`), `auto_restart`, `health_path`, `env`, `host`, `port`, `model`, `mmproj`
  - Flexible `args` map: scalar -> `--<key> <value>`, boolean `true` -> `--<key>`, list -> repeated `--<key> <item>`, explicit `-` prefix preserved (e.g., `-ngl`)
  - `extra_args`: raw CLI tokens appended verbatim
- **Editor & Preview:** Live CLI command & `ENV` preview, preflight blockers/warnings, **+ Clone**, **Reload**, **Save (`Ctrl+S`)**, and **Delete**.

### Planned UX & Core Milestones
- **`+ New` Config & Curated Model-Family Templates:** Create a brand-new config (not only `+ Clone`) via a template picker prefilled with common hardware-tuned parameters (`host`, `port`, `model`, `ctx-size`, `n-gpu-layers`, `flash-attn`, `cache-type-k`, `cache-type-v`, `jinja`, `threads`, etc.) and a default name, with curated presets for common families (**Gemma**, **Qwen / Qwen MoE**, **Llama**, **Mistral**, **Reasoning/Thinking**, and **Generic CPU/GPU**).
- **Inline Rename (Pencil Icon):** Pencil icon next to each config in the sidebar list (including newly created configs) to rename both the display `name` and the underlying `.yaml` filename cleanly.
- **Editable Configs Folder (Pencil Icon):** Pencil icon next to the `Run Configs` directory path header to change the active configs folder (persisted until changed and synced with Settings).
- **CLI Command Importer (`Import` Button):** Modal dialog where users paste an existing `llama-server` shell or PowerShell command string (handling multiline `` ` `` / `\` continuations, quotes, and env vars). Parses recognized flags into a structured YAML config + `args` map in a single pass and surfaces explicit warnings for unrecognized, conflicting, or illegal flags/paths.
- **Agent-Assisted Optimization Loop ("Copy Context → Paste Back → Restart & Test"):**
  - **Copy Config Context for AI Agent:** One-click button bundling the current YAML config, resolved CLI command, detected `llama.cpp` version, host CPU/RAM/GPU hardware summary (VRAM per GPU), and latest benchmark/log excerpt into a clean copy-pasteable prompt block so users can hand it to any coding/LLM agent to optimize for their rig.
  - **Paste & Apply → Save, Restart & Run Tests:** Seamless action to paste an agent-optimized YAML straight back into the config, save it, immediately restart `llama-server`, and run the benchmark suite to measure score and speed deltas.
- **`llama.cpp` Schema Validation & YAML Hover Tooltips:**
  - Introspect `<runtime_dir>/llama-server --version` and `--help` (cached per runtime binary) as the live flag schema for that exact `llama.cpp` build—preventing false positives across `llama.cpp` versions without hardcoding static flag tables.
  - Surface validation warnings in the editor when a config uses flags unsupported by its target `runtime_dir` binary.
  - **Hover Tooltips in Config Editor:** Hovering over an arg key (e.g., `spec-draft-n-max`) or enum value (e.g., `spec-type: draft-mtp`) shows a highlighted floating tooltip directly above it with a concise description drawn from the runtime's `--help` schema plus a curated glossary for enum values (e.g., *"Maximum number of tokens to predict ahead in each drafting step."* / *"Enable the model's built-in MTP heads (multi-token prediction)."*).

---

## 4. Dashboard Layout & Hardware Telemetry

### Current v1 (Implemented)
- Header status badge, active endpoint link, runner controls (`Launch Selected`, `Restart`, `Stop`), live NVIDIA GPU VRAM/utilization/temp/power strip, and real-time SSE log viewer.

### Planned UX & Core Milestones
- **System CPU & RAM Strip (Above GPUs):** A second hardware telemetry row positioned *above* the GPU strip displaying live host CPU % and system RAM used/total—especially important when tuning MoE / `n-cpu-moe` / `override-tensor` partial CPU offload configs.
- **Collapsible Server Logs:** Toggleable collapse/expand header on the Server Logs drawer so logs stay out of the way when focusing on YAML authoring or benchmarks.

---

## 4B. Dedicated Settings Menu & OS-Friendly Default Directories

### Planned UX & Core Milestones
- **Dedicated `Settings` Page:** Move **Password management** and **Sign Out** out of the main header into a dedicated Settings view that consolidates workspace, startup, runtime, model, and account controls:
  - **Active Run Configs Directory Picker:** Assumes one active run-configs directory open at a time (persisted until changed), with a directory picker and an **"Open Folder"** shortcut in the OS file explorer.
  - **OS-Friendly Default Paths (via `os.UserConfigDir()` & platform local data conventions):**
    - **Windows:** `%APPDATA%\LlamaWatcher\configs` for YAML run configs (small, user-scoped, roaming-friendly), and `%LOCALAPPDATA%\LlamaWatcher\{runtimes,models}` (or user-selected drive/folder) for large `llama.cpp` binaries and multi-GB GGUF weights so they never bloat Roaming profiles.
    - **Linux:** `~/.config/llamawatcher/configs` and `~/.local/share/llamawatcher/{runtimes,models}`.
    - **macOS:** `~/Library/Application Support/LlamaWatcher/{configs,runtimes,models}`.
  - **Startup & Default Model Preferences:** Select the **Default Config** and toggle **`Auto-start default config on launch`** (persisted independently of OS boot autostart).
  - **Runtime Manager & Model Library** (see Section 7).
  - **Account:** Change admin password and Sign Out.

---

## 5. Process Supervision, Tray & Startup Lifecycle

### Current v1 (Implemented)
- Direct child spawn (no PowerShell), Windows Job Objects (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) + priority classes (`BelowNormal` default-friendly), Linux `Setpgid` teardown, `/health` polling, and `auto_restart` backoff + circuit breaker (`3` crashes in `10` minutes).
- System tray menu (`Open Dashboard`, `Stop Server`, checkable `Start with Windows`, `Quit`).
- **Start with Windows:** Tray checkbox writes/removes `LlamaWatcher` in `HKCU\Software\Microsoft\Windows\CurrentVersion\Run` (no Admin required) using the resolved executable path + `--configs` + `--autostart`—users downloading the compiled binary never manually edit the registry.
- **Last-Running Model Restore (`data/state.json`):** Explicit Stop clears `was_running: false`; Quit / OS shutdown preserves `was_running: true` so the last active model relaunches on next startup using its current YAML config.

### Planned UX & Core Milestones
- **Default Config & Startup Mode:**
  - GUI-configurable **Default Config** + persisted **`Auto-start default config`** setting (separate from the OS-level `Start with Windows` checkmark).
  - Clear startup precedence: `--start <id>` CLI override -> `Auto-start default config` (if enabled) -> `Restore last running model` (if `was_running` was true).
- **Expanded Tray Right-Click Menu:**
  - Add **`Launch Default Model`** (disabled/grayed out while a model is already running).
  - Add **`Restart Server`** (restarts the currently active model config directly from the tray).
  - Auto-refresh the `HKCU` Startup command path on launch if **Start with Windows** is enabled and the user moved `llamawatcher.exe` to a new folder.

---

## 6. Authentication, First-Run Setup & Security

### Current v1 (Implemented)
- **Loopback-Only First-Run Password Setup:**
  - When `data/auth.json` does not exist, desktop launch automatically opens `http://127.0.0.1:7860` (skipped during `--autostart`) to a password-manager-friendly **Create Password** form (`autocomplete="username"` + `autocomplete="new-password"`, min 10 chars).
  - `POST /api/auth/setup` verifies the TCP socket `RemoteAddr` is loopback (`net.ParseIP(...).IsLoopback()`, ignoring `X-Forwarded-For`/`Host`), rejects remote LAN/VPN setup attempts with `403`, and locks permanently once complete.
  - `--reset-password` clears `data/auth.json` and sessions to re-enable loopback setup; `LLAMAWATCHER_ADMIN_PASSWORD` supports headless automation.
- **Fail-Closed Auth & Transport Hardening:**
  - Salted PBKDF2-SHA256 (`210,000` iterations, `0600` files), `HttpOnly` + `SameSite=Lax` persisted session cookies (`data/sessions.json`), per-IP login rate limiting (`429` after 5 failures), `Sec-Fetch-Site: cross-site` block, security headers (`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`), `ReadHeaderTimeout: 10s`, 2 MB JSON request body limits, and `.gitignore` excluding `data/`, `benchmarks/`, `*.exe`, and `*.log`.

### Planned UX & Core Milestones
- **Guided "Zero-to-First-Chat" Setup Wizard:**
  1. **Step 1 — Admin Password:** Loopback-only password setup (existing v1 flow).
  2. **Step 2 — Directory Confirmation:** Confirm or override OS-friendly default directories for active run configs, runtimes, and models.
  3. **Step 3 — Optional Example Setup Walkthrough:** Ask *"Walk through an example setup with a small starter model?"*. If accepted:
     - Pull a matching `llama.cpp` runtime (if none is configured yet) and download the **smallest broadly runnable chat GGUF model** (so it works quickly across almost any hardware).
     - Generate a broadly compatible starter runconfig.
     - Let the user spin it up in one click, then prompt them to test the chat interface and/or run benchmark suites (`smoke-fast` / `practical-rigor`) against it.
     - Finish by pointing them to Hugging Face / the built-in Model Library to choose larger models tailored to their hardware.

---

## 7. Runtime & Model Distribution (Easy Drop-In Experience)

### Planned UX & Core Milestones
- **Runtime Manager (inspired by `llama-win-manager`):**
  - Browse and download prebuilt `llama.cpp` releases directly from `ggml-org/llama.cpp` matching the host OS/architecture and accelerator (CUDA, Vulkan, ROCm, Metal, CPU), optionally pulling/bundling required CUDA runtime DLLs on Windows.
  - Installs cleanly into versioned folders (e.g., `runtimes/<tag>-cuda/`), tracks installed `llama.cpp` versions, and lets run configs pick any installed `runtime_dir` with one click.
- **Model Library / Hugging Face Integration:**
  - Paste a Hugging Face repo/file URL or browse GGUF files in a repo, pick a quantization, and download directly into `models/` with live progress, resume support, and split-GGUF awareness—auto-populating a starter run config if desired.

---

## 8. Benchmarking & Speed-vs-Intelligence Scoring (`internal/bench/`, `suites/`)

### Current v1 (Implemented)
- **Pluggable Registry (`Suite` interface):** Built-in suites, user-authored YAML suites, and future external CLI adapters share one runner, scoring engine, UI, and `benchmarks/history.jsonl` store. Executes sequentially at `concurrency=1` so the host stays idle while the GPU runs in the background, and automatically resolves `api-key` / `api-key-file` and `ctx-size` from the active config.
- **Built-In Suites:**
  - `smoke-fast`: Fast streaming JSON arithmetic + single-turn tool-call schema check.
  - `practical-rigor`: 5 deterministic tasks (multi-turn virtual-repo agentic bugfix with tools, ops incident triage with schema & decoy traps, messy CSV deduplication & exact math, novel Go token-bucket module graded by hidden `go test` execution, and multi-hop long-context synthesis auto-scaled under active `ctx-size`).
- **No-Code Custom YAML Suites (`suites/*.yaml`):** Drop `.yaml` files into `suites/` (see `suites/example-custom.yaml.sample`) with deterministic assertions (`json`, `json_fields`, `contains`, `not_contains`, `regex`) and click **Reload Suites**.
- **Scoring & Pareto UI:**
  - Captures streaming `TTFT`, `llama.cpp` `timings` (`pp`/`tg` tok/s), `reasoning_content`/`<think>` split, and aborts repetition spirals live (`LOOP`).
  - **Intelligence (`0–100`)**, **Speed Score (`0–100`, wall-clock time-to-answer + TTFT)**, **Efficiency (`0.40–1.00`)**, and **Value Score** (`Intelligence * (0.75 + 0.25 * (SpeedScore / 100)) * Efficiency`), with `TRUNCATED` and `OVERTHINK` flags.
  - **Tests & Benchmarks Tab:** Suite cards, **Run Full Suite**, **Reload Suites**, live progress, KPI cards, inspectable transcripts, **Speed vs. Intelligence (Pareto)** SVG plot (excluding `smoke` suites by default), and config-hashed run history with score deltas.

### Planned UX & Core Milestones
- Surface per-file YAML parse errors cleanly in the UI for `suites/*.yaml` (instead of failing silently) and optionally allow editing custom suites in-browser.

---

## 9. Broad Portability, Upstream Compatibility & Longer-Term Roadmap

- **Cross-OS & Multi-Vendor Hardware Support:**
  - Full first-class support across **Windows, Linux, and macOS** (Apple Silicon Metal + unified memory).
  - Pluggable hardware telemetry providers (`gpu.Provider`): **NVIDIA** (`nvidia-smi`), **AMD** (`rocm-smi` / `amd-smi`), **Intel Arc**, and **Apple Silicon** (`ioremap`/`powermetrics`/Metal memory stats), alongside cross-platform CPU/RAM metrics.
- **Automated `llama.cpp` Compatibility CI:**
  - Scheduled / release-triggered GitHub Action monitoring major `ggml-org/llama.cpp` releases: runs schema/smoke compatibility checks against updated `llama-server` flags and HTTP endpoints (`/health`, `/v1/models`, `/v1/chat/completions`, `timings`) and opens automated PRs/issues if upstream contracts change.
- **OpenAI-Compatible Model Router Proxy:** Single `/v1` router endpoint mapping model aliases (`fast`, `deep-coder`, `vision`) to configs with on-demand start/swap/idle-unload and optional `models.ini` preset supervision.
- **External Benchmark Adapters:** Thin `Suite` wrappers for `llama-benchy`, `llama.cpp`'s `llama-eval.py` (SACB), and `Toolery`.
- **Enhanced Crash Forensics & Public-Release Polish:**
  - Native desktop notifications (Windows toasts / OS notifications) on crash & recovery, `crashes.jsonl` with CUDA/OOM log excerpts, and optional webhooks.
  - Sanitized `configs/*.yaml.example` templates, `LICENSE` file, host-aware remote endpoint links, and port-in-use preflight checks.
