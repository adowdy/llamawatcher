# LlamaWatcher — Product, Architecture & Design Specification

> **Platform Support Disclaimer:** LlamaWatcher is designed and compiled to be platform-agnostic across **Windows, Linux, and macOS** (with cross-OS CI builds passing on all three targets). However, **live end-to-end runtime testing to date has been performed primarily on Windows**; Linux and macOS runtime behavior should be treated as best-effort until validated on native hardware. Platform-specific implementation details are isolated in [Section 5](#5-platform-specific-design-adaptations).

---

## 1. Vision, Positioning & Core Design Philosophy ("Why")

LlamaWatcher is a **lightweight, zero-bloat local AI control plane, launcher, and benchmark runner** built in Go on top of pluggable inference engines (`llama.cpp`, `basalt`, and `strata`), compiled to a single standalone executable with an embedded web dashboard (`//go:embed`).

The team designed LlamaWatcher around three principles:

1. **Drop-in simplicity for newcomers:** Users should be able to download a single binary, launch it from anywhere on their machine, complete a minimal first-run setup (password, workspace confirmation, optional starter engine + model download), and start chatting or benchmarking within minutes—with zero source checkout or external runtime dependencies.
2. **Maximum transparency and control for power users:** Every model profile lives in a plain, human-editable YAML file (`configs/<id>.yaml`) with full access to raw engine flags, side-by-side runtime folders (`runtime_dir`), environment variables, and live resolved CLI command previews.
3. **Human + Agent parity without token waste:** Both humans (via browser dashboard or tray) and AI agents (via local CLI or scoped remote HTTP gateway) should operate against the **same running daemon** as the single source of truth, so every experiment, config approval, and benchmark result appears live in one place.

---

## 2. Architecture & Implemented System Overview

### 2.1 Single-Daemon Control Plane & Package Layout

The team chose a **single-daemon architecture** where one long-lived process owns process supervision, log streaming, telemetry, secret expansion, benchmark history, and the web/CLI API (`main.go` + 18 focused packages under `internal/`):

- `main.go` — Parses daemon flags (`--home`, `--configs`, `--host`, `--port`, `--headless`, `--start`, `--autostart`, `--no-browser`, `--reset-password`), dispatches client CLI subcommands before daemon startup, enforces single-instance launch, wires stores, and coordinates tray + HTTP shutdown.
- `internal/config/` — YAML config parser/writer (`_app.yaml` and `<id>.yaml`), `EngineAdapter` registry (`engine.go`, `engine_llamacpp.go`, `engine_basalt.go`, `engine_strata.go`), live `--help` schema introspection (`schema.go`), CLI command importer (`import.go`), model-family templates (`templates.go`), and `allow_remote_run` YAML node updates.
- `internal/runner/` — Direct child process spawning (never wrapping inside shell scripts), `/health` polling, SSE log ring buffer, and `auto_restart` exponential backoff with a circuit breaker (>3 crashes in 2 minutes).
- `internal/auth/` — Loopback-only first-run bootstrap, PBKDF2-SHA256 credentials, persistent `HttpOnly` sessions, rate limiting, and scoped remote Bearer tokens (`observer` / `runner`).
- `internal/secrets/` — Local `0600` named secrets store (`data/secrets.json`), runtime `${secret:...}` and ephemeral `${secret_file:...}` placeholder expansion, inline credential lint warnings, and redaction.
- `internal/settings/` — OS-standard config/data path resolution, `LLAMAWATCHER_HOME` / `--home` override, startup preferences, and OpenAI router settings persistence.
- `internal/instance/` — Running-daemon discovery and duplicate-launch prevention (`data/instance.json`).
- `internal/runtimes/` — Host accelerator detection and release puller for `llama.cpp`, `basalt`, and `strata` (installing a foreground `lw_strata_foreground.py` bridge so `strata serve` stays inside LlamaWatcher's Job Object / process group).
- `internal/models/` — Local model library scanner (`.gguf`, `.basalt`, `.strata`) and resumable Hugging Face downloader (including split shards and `mmproj` projectors).
- `internal/recommend/` — Unified hardware profiler (`hardware.go`), embedded versioned 3-slot-per-engine model catalog (`catalog.json` + optional `data/catalog_override.json`), and hybrid lookup+compute fit solver (`solver.go`) applying single-largest-GPU targeting, OS desktop headroom reserves, `parallel: 1` baselines, and automatic 64K vs. 32K higher-intelligence alternates.
- `internal/bench/` — Sequential background-safe benchmark runner, streaming OpenAI client with repetition-loop abortion, Speed-vs-Intelligence scoring + measured-only Speed-Tier classification (`too-slow` through `agentic-plaid`), built-in suites, YAML custom suites (with embedded starter sample seeding), and external CLI suite adapters (`llama-benchy`, `SACB`, `Toolery`).
- `internal/router/` — Single-slot OpenAI-compatible `/v1` model alias proxy with automatic hot-swapping, idle unload, `models.ini` import, and upstream managed key injection.
- `internal/forensics/` — Crash log pattern analyzer, `crashes.jsonl` history store, OS desktop notifications, and webhook alerts.
- `internal/gpu/`, `internal/sysinfo/` — Multi-vendor GPU telemetry (`nvidia-smi`, `amd-smi`/`rocm-smi`, `xpu-smi`, Apple Silicon unified memory/Metal, plus a zero-dependency Windows Registry 64-bit VRAM fallback for non-SMI vendors) and host physical CPU core, RAM, and disk free-space telemetry.
- `internal/power/` — Admin-only host restart/shutdown orchestration (graceful model teardown followed by OS power command).
- `internal/tray/` — Desktop system tray integration and headless build stub (`-tags headless`).
- `internal/cli/` — Thin local and remote CLI client (`agent-guide`, `env`, `status`, `configs`, `run`, `stop`, `restart`, `logs`, `bench`).
- `internal/web/` — Authenticated REST + SSE API, role-based policy enforcement (`agent_policy.go`), `/llms.txt` + `/api/agent/env`, and embedded single-page dashboard (`static/index.html`).

### 2.2 Standalone Release Packaging & Workspace Decoupling

Because release users should be able to drop the executable into any folder and upgrade it in place without losing configs or multi-gigabyte weights, the team decoupled the binary from its state:

- **Predictable per-user storage:** Persistent configuration, YAML run profiles, custom suites, benchmark history, and auth/token/secret files live in the OS-standard per-user config root (`settings.AppBaseDir()`), while heavy downloadable engines and model weights default to the platform's local data directory (`settings.LocalDataDir()`).
- **`LLAMAWATCHER_HOME` / `--home` override:** For containers, system services, or portable external drives, setting `LLAMAWATCHER_HOME` or `--home <dir>` switches LlamaWatcher into a **100% self-contained directory** (keeping both `BaseDir` and `LocalDataDir` inside that custom root).
- **Single-instance guard (`data/instance.json`):** On startup, LlamaWatcher reads `data/instance.json` and probes `/api/auth/status` with an 800 ms timeout. If a live daemon is already running, a duplicate GUI launch simply opens the existing dashboard URL in the user's default browser and exits cleanly—preventing port-bind crashes and stale duplicate processes. When shutting down, `Remove` only deletes `instance.json` if the recorded PID matches `os.Getpid()`.
- **Embedded first-run assets:** Both the web UI (`static/index.html`) and the starter custom suite sample (`internal/bench/sample_suite.go`) are compiled directly into the binary so a standalone release needs zero repository files on disk.

### 2.3 Dashboard Organization

The dashboard is organized around four top-level views to keep daily operations focused and Settings uncluttered:

1. **Config & Logs** — YAML run-config sidebar, live CLI preview & hover schema tooltips, **Copy AI Context** / **Paste & Test** loop, **Allow remote run** approval toggle, host CPU/RAM + GPU telemetry, and collapsible live SSE logs.
2. **Tests & Benchmarks** — Built-in, custom YAML, and external suites, live streaming progress, Speed-vs-Intelligence Pareto chart, inspectable transcripts, and in-browser custom suite editor with YAML parse warnings.
3. **Models & Engines** — Consolidated asset hub combining **Recommended for Your PC** (live hardware-matched 3-slot picks with 64K↔32K alternate toggle and calibrated scores), **Local Models Library**, and **Engine Manager** (a single unified **Available Releases** dropdown listing every supported engine — `[llama.cpp]`, `[Basalt]`, `[Strata]` — prefixed cleanly by engine name, which any future engines should also follow instead of separate per-engine toggle tabs, alongside the installed engines list), keeping heavy asset management out of Settings.
4. **Settings** — Workspace directories (with resolved Home/Data/Binary display), startup default & auto-start preferences, Crash Forensics & Alerts, **Secrets & API Keys**, **Remote Access Tokens**, OpenAI `/v1` Model Router, and Account & Security.

---

## 3. Security Model, Auth & Secrets Decisions ("Why")

Because LlamaWatcher can be bound to a LAN or mesh VPN interface (`0.0.0.0`) and accessed remotely by humans and AI agents, the team treated authentication, credential hygiene, and least-privilege boundaries as core architectural constraints rather than afterthoughts.

### 3.1 Loopback-Only Bootstrap & Session Hardening (`internal/auth/auth.go`)

- **Why loopback-only first-run setup:** An exposed unauthenticated setup screen on LAN/VPN lets any peer claim the admin account. On fresh start (`data/auth.json` absent), `POST /api/auth/setup` checks the raw TCP socket `RemoteAddr` (`net.ParseIP(...).IsLoopback()`), explicitly ignoring spoofable `X-Forwarded-For` or `Host` headers, rejects non-loopback callers with `403`, and permanently locks once completed. Headless servers can pre-seed credentials via `LLAMAWATCHER_ADMIN_PASSWORD` (minimum 10 characters) or SSH port-forward.
- **Credential & transport hygiene:** Passwords use salted PBKDF2-SHA256 (`210,000` iterations). Browser sessions (`data/sessions.json`) use `HttpOnly`, `SameSite=Lax` cookies. Endpoints enforce per-IP login rate limiting (`429` after 5 failures), block `Sec-Fetch-Site: cross-site` mutations, set `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, cap JSON bodies at 2 MB, and enforce `ReadHeaderTimeout: 10s`.

### 3.2 Shareable YAML vs. Local Secrets (`internal/secrets/`)

- **The problem:** LlamaWatcher encourages sharing YAML configs—committing examples, importing CLI commands, and pasting configs into **Copy AI Context** (`agent-context`). Placing plaintext `api-key` values or `HF_TOKEN` inside YAML leaks credentials into chat logs and repos, while maintaining ad-hoc plaintext key files around the filesystem defeats central rotation.
- **Why the team built `${secret:name}` & `${secret_file:name}`:**
  - Named secrets live centrally in `data/secrets.json` (`0600` permissions, atomic write) and are managed in **Settings → Secrets & API Keys** as a single unified table with `engine_api_key` as the built-in default row alongside user-defined custom secrets.
  - YAML configs reference secrets safely by placeholder: `${secret:name}` (for env vars or string flags) and `${secret_file:name}` (for engines expecting a file path like `llama-server --api-key-file`).
  - Placeholders are expanded **only in memory at child-process launch** inside `runner.Manager`: `${secret_file:...}` writes an ephemeral `0600` file under `data/.run/sec-*.key` that is removed on process exit and swept on startup. Command previews, logs, and `agent-context` always display the placeholder—never the resolved secret.
  - **Why not ban raw literal keys in YAML?** The team chose not to break the "any raw engine flag works" contract. Literal credentials still work if an admin insists, but `buildConfigView` surfaces an explicit preflight warning and `secrets.RedactYAML` / `RedactEnv` / `RedactCommandLine` automatically mask literal credentials in `Copy AI Context`, logs, and non-admin API views.
- **Why `0600` file storage instead of an OS-level keychain:**
  - LlamaWatcher supports **"power on server -> auto-start default model"** and headless `--headless` / container setups. OS keychains typically require an unlocked interactive user session (breaking unattended boot) or desktop D-Bus/GUI services (breaking headless servers).
  - Storing `secrets.json` and `tokens.json` with strict `0600` per-user permissions under the user's app data directory matches standard self-hosted server practice (relying on OS user isolation + full-disk encryption) while keeping a minimal `secrets.Store` interface if optional OS keystore backends are added later.
- **Unified `/v1` router & benchmark auth:** When a config references `engine_api_key`, both `internal/bench` and `internal/router` automatically attach `Authorization: Bearer <engine_api_key>` when talking to the local engine—so enabling engine auth never breaks benchmarks or the `/v1` alias proxy across heterogeneous engines.

### 3.3 Scoped Remote Tokens & `allow_remote_run` (`internal/auth/tokens.go`, `internal/web/agent_policy.go`)

- **Why remote tokens cannot write config files:** In LlamaWatcher, an unrestricted `RunConfig` specifies `runtime_dir`, `binary`, `env`, and arbitrary `args`/`extra_args` (such as `--path` or `--log-file`). Granting a remote token write access to YAML configs is therefore equivalent to arbitrary Remote Code Execution and arbitrary host file access—an unacceptable risk for autonomous or prompt-injected remote agents.
- **The 3-tier boundary the team chose:**
  1. **`admin` (Browser Session Cookie Only):** Full control—editing YAML configs, flipping `allow_remote_run`, managing `Secrets & API Keys` and `Remote Access Tokens`, editing global settings, installing/deleting runtimes & models, configuring `/v1` router keys, and triggering host power controls.
  2. **`runner` (Scoped Bearer Token `lw_tok_...`):** Zero file-write access. Can inspect status, hardware, logs, crashes, benchmarks, and configs (with inline secrets redacted), and can **only** `start` / `stop` / `restart` configs explicitly marked `allow_remote_run: true` by an admin—with an optional per-token `Allow benchmarks` toggle for running existing suites.
     - Attempting to start an unapproved config returns `403` with `code: "approval_required"`.
     - Attempting to preempt or stop a currently running unapproved admin config returns `409 Conflict` (`code: "active_config_protected"`) or `403`.
  3. **`observer` (Scoped Bearer Token `lw_tok_...`):** Strictly read-only visibility across status, hardware, configs (redacted), logs, crashes, and benchmark state/history.
- **Why `observer` and `runner` can see unapproved configs:** Hiding unapproved configs would blind a collaborating agent. Allowing read-only visibility (with secrets redacted) enables a clean human-in-the-loop workflow where an agent can inspect all profiles, identify the best fit for the hardware, and ask the admin to flip **Allow remote run** on that specific config.

### 3.4 Agent Interface Architecture: CLI + `/llms.txt` vs. MCP

The team evaluated exposing a 1:1 MCP server wrapping all HTTP endpoints versus a **thin CLI + compact `/llms.txt` + composite endpoints**, and chose the latter for token efficiency and reliability:

- **Progressive disclosure over static schema bloat:** Injecting 40–50 granular MCP tool schemas into every turn wastes thousands of context tokens. Instead, `GET /llms.txt` (or `llamawatcher agent-guide`) delivers a ~100-line role-tailored Markdown playbook on demand, listing only the permissions and approved configs available to the caller's token.
- **Composite & blocking primitives eliminate polling burn:** `GET /api/agent/env` returns hardware, GPUs, runner state, configs, and suites in one call. `POST /api/runner/start?wait=healthy&timeout=180` and `POST /api/bench/run?wait=true` block until completion (returning crash forensics on launch failure), avoiding multi-turn polling loops.
- **Same contract locally and remotely:** Local agents run `llamawatcher <cmd>` (auto-discovering the local daemon via `data/instance.json`); remote agents use the same CLI with `--url`/`--token` or call `/llms.txt` + `/api/agent/env` directly over HTTP.

---

## 4. Configuration, Multi-Engine & Benchmarking Design

- **Pluggable `EngineAdapter` Registry (`internal/config/engine.go`):** Engines are abstracted behind a common interface (`BuildCommand`, `LoadSchema`, `ValidateArgs`, `ListTemplates`, `RenderTemplateYAML`, `ImportCommand`, `ExtractContextSize`, `PreflightWarnings`). Currently registered engines are `llama.cpp` (default, `.gguf` + `mmproj`), `basalt` (RTX 50-series / Blackwell `.basalt` packs), and `strata` (cross-vendor tiered VRAM/RAM MoE `.strata` packs & GGUF).
- **Hardware-Aware Out-of-the-Box Sizing (`internal/recommend/`, `docs/hardware-sizing-guide.md`):** Combines an embedded curated lookup catalog (empirically calibrated on RTX 5090 across 8 GB – 32 GB footprints) with dynamic resource math accounting for single-largest-GPU targeting, Windows desktop/browser VRAM reserves (relaxable for Headless Linux), `parallel: 1` baselines, and 64K vs. 32K higher-intelligence alternates. LlamaWatcher stays strictly inference-free: users start from a sensible default, run deterministic benchmarks (earning measured-only Speed-Tier badges), and springboard to further optimization via the enriched **Copy AI Context** / **Paste & Test** loop and `/llms.txt`.
- **Live Schema Introspection & Hover Tooltips:** Rather than maintaining brittle hardcoded flag lists that drift across weekly `llama.cpp` releases, LlamaWatcher parses `--version` and `--help` from the exact target binary on disk (`runtime_dir`) to power real-time arg validation and in-editor hover tooltips.
- **Speed-vs-Intelligence Benchmarking (`internal/bench/`):** Benchmarks execute sequentially (`concurrency=1`) so GPU/CPU measurements stay deterministic. Scoring combines accuracy (`Intelligence 0–100`), real wall-clock time-to-answer (`SpeedScore 0–100`), and `Efficiency (0.40–1.00)`—penalizing `TRUNCATED`, `OVERTHINK`, and streaming `LOOP` spirals so fast-but-wrong models never outrank accurate ones. Users can drop custom `.yaml` suites into `suites/` or edit them directly in the browser.
- **OpenAI `/v1` Model Router (`internal/router/`):** Routes logical aliases (e.g. `fast`, `deep-coder`) over a single-slot inference runner with automatic model hot-swapping and configurable idle unload.

---

## 5. Platform-Specific Design Adaptations

While LlamaWatcher's core Go logic is shared across operating systems, process supervision, GUI behavior, paths, and hardware telemetry require OS-specific adaptations isolated behind Go build tags.

### 5.1 Windows (Actively Tested)
- **Silent GUI binary:** Built with `-ldflags="-H=windowsgui"` so launching the executable from Explorer or login startup opens no console window; logs append to `data/llamawatcher.log`.
- **Background subprocess console suppression:** Helper binaries (`nvidia-smi`, `llama-server`, `go test`, runtime extractors) use `CREATE_NO_WINDOW` (`hide_windows.go` across `bench`, `config`, `gpu`, `runtimes`) so background telemetry polling and benchmarks never flash transient command-prompt windows on the user's desktop.
- **Job Object teardown & priority:** `runner/proc_windows.go` attaches child inference servers to a Windows Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` (preventing orphaned multi-GB GPU processes if LlamaWatcher exits unexpectedly) and supports `BelowNormal` / `High` priority classes.
- **Roaming vs. Local storage split:** `settings.go` puts small YAML configs, suites, and state under `%APPDATA%\LlamaWatcher` while placing multi-GB models and runtime binaries under `%LOCALAPPDATA%\LlamaWatcher` so Windows Roaming profiles are never bloated (unless `--home` / `LLAMAWATCHER_HOME` overrides both into a self-contained folder).
- **Autostart, Toasts, Power & CUDA bundling:** `autostart_windows.go` manages per-user `HKCU\Software\Microsoft\Windows\CurrentVersion\Run` entries (preserving `--home` / `--configs` without requiring Admin elevation); `notify_windows.go` delivers native crash/recovery toasts; `power_windows.go` implements host reboot/shutdown; `runtimes/llamacpp.go` optionally bundles required CUDA runtime DLLs alongside `llama-server.exe`.

### 5.2 Linux (Cross-Compiled — Pending Live Validation)
- **Implemented adaptations:**
  - `runner/proc_other.go` uses `Setpgid` process groups for clean child-tree teardown.
  - `settings.go` follows XDG conventions (`$XDG_CONFIG_HOME/llamawatcher` for configs/state and `$XDG_DATA_HOME/llamawatcher` or `~/.local/share/llamawatcher` for models/runtimes).
  - `--headless` mode runs without tray dependencies for CLI and server deployments; `forensics/notify_linux.go` and `power/power_other.go` wrap Linux notification/power paths; `gpu/` supports `nvidia-smi`, `amd-smi`/`rocm-smi`, and Intel `xpu-smi`.
- **Pending live validation & future Linux-specific work:**
  - End-to-end validation on native Linux desktop & headless servers (Ubuntu/Debian/Arch), `systemd --user` / system unit generator for `autostart`, and native desktop tray behavior across GNOME/KDE/Wayland.

### 5.3 macOS (Cross-Compiled Headless — Pending Live Validation)
- **Implemented adaptations:**
  - `build-release.yml` cross-compiles `GOOS=darwin GOARCH=arm64` with `-tags headless` (`tray/tray_headless.go`) as a pure-Go CGO-free binary.
  - `settings.go` resolves `~/Library/Application Support/LlamaWatcher`; `gpu/provider_apple_darwin.go` and `provider_apple_parser.go` parse Apple Silicon unified memory and Metal stats; `forensics/notify_darwin.go` handles macOS notifications.
- **Pending live validation & future macOS-specific work:**
  - Live testing on Apple Silicon hardware (`llama.cpp` Metal runtime downloads, memory telemetry accuracy), native Cocoa menu-bar tray testing, `launchd` login autostart agent support, and `.app` / Homebrew packaging.

---

## 6. Active Roadmap (Current Backlog)

All v1 core features, `LLA-2` through `LLA-20`, and standalone/secrets/remote-token milestones (`PR #20`–`PR #24`) are implemented and merged on `main`. Active upcoming work is tracked below:

1. **Optional HTTPS / TLS & Homelab Setup Guide (`LLA-21` — Todo):**
   - Preserve zero-config HTTP (`127.0.0.1:7860`) as the effortless local default while adding optional `server.tls_cert` / `server.tls_key` in `_app.yaml` (and `--tls-cert` / `--tls-key` flags) so `instance.json` and browser auto-open switch cleanly to `https://`.
   - Ship a concise, beginner-friendly homelab guide (`docs/https-homelab.md` linked from Settings when accessed over non-loopback HTTP) covering Tailscale HTTPS, `mkcert` trusted local LAN certs (including Firefox enterprise roots), and a minimal Caddy reverse proxy for untrusted networks—eliminating browser `<Not Secure>` warnings and enabling secure remote Web Clipboard + token transport.
2. **Native Linux & macOS Hardware Validation & Packaging:**
   - Validate headless and tray builds on real Linux and Apple Silicon hosts, add `systemd` / `launchd` autostart parity, and add release packaging (GitHub Releases artifacts, Winget/Scoop/Homebrew).
3. **Secret Rotation Restart UX & Optional Coarse-Grained MCP:**
   - Prompt or offer a one-click active-server restart in Settings after rotating `engine_api_key` so running engines never stay on an old key.
   - *(Optional)* `llamawatcher mcp` exposing 6–8 coarse-grained tools for sandboxed desktop chat clients that lack shell access.
4. **vLLM Engine Adapter & Additional Backends (`LLA-22` — Todo):**
   - Implement a `vllm` `EngineAdapter` (`vllm serve` CLI construction, `--max-model-len` context extraction, `${secret:engine_api_key}` injection, `/health` polling, preflight validation, starter YAML templates, and a distinct sidebar badge) alongside `[vLLM]` integration in the unified **Engines & Models -> Engine Manager** dropdown with native Linux/WSL2 runtime support.
   - Continue expanding `EngineAdapter` and external benchmark harnesses as additional local inference backends mature.
