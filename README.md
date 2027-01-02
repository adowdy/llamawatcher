# LlamaWatcher

**One-click local AI launcher, visual setup wizard, hardware-aware recommender, and benchmark dashboard** for `llama.cpp`, `Basalt`, and `Strata` — built as a single lightweight binary in Go.

No terminal required: download the app, double-click, follow the 4-step **Guided Setup Wizard** to get a universal **"Hello World"** chat model running in your browser, and then level up to configs sized automatically for your PC's GPU and RAM.

> **Platform Status:** Cross-compiled for **Windows, Linux, and macOS** on every release. Live end-to-end testing so far has been primarily on **Windows**; Linux and macOS runtime validation is ongoing.

---

## At a Glance

| Guided First-Time Setup Wizard | Dashboard & Live GPU Telemetry |
| :---: | :---: |
| ![LlamaWatcher Guided First-Time Setup Wizard](docs/screenshots/setup-wizard.png) | ![LlamaWatcher Dashboard and YAML Editor](docs/screenshots/dashboard.png) |
| **Recommended for Your PC** | **Multi-Folder Workspace Settings** |
| ![Recommended for Your PC](docs/screenshots/recommended-for-pc.png) | ![Account & Security and Multi-Folder Workspace Settings](docs/screenshots/settings-multi-folders.png) |

---

## Quick Start

### Windows (No Terminal, No Go, No Git Required)

1. **Download** `llamawatcher-windows-amd64.exe` from the [GitHub Releases](https://github.com/adowdy/llamawatcher/releases) page *(or grab the rolling [`latest`](https://github.com/adowdy/llamawatcher/releases/tag/latest) build)*.
2. **Double-click to launch.**
   - *Windows SmartScreen note:* Because LlamaWatcher is an unsigned indie open-source release, Windows may show *"Windows protected your PC"*. Click **More info → Run anyway**. You can verify the download anytime against `SHA256SUMS.txt` on the Release page.
   - *Tip:* Right-click the LlamaWatcher system tray icon and enable **Start with Windows** if you want it to launch automatically at login (no Admin required).
3. **Follow the 4-step Setup Wizard** that opens automatically in your browser at `http://127.0.0.1:7860`:
   - **Step 1 — Account & Folders:** Create your local admin password, optionally generate an `engine_api_key` (for LAN/agent tools), optionally opt in to **Allow LAN / VPN peers to access this dashboard (`0.0.0.0:7860`)** after setup completes, and confirm or add extra **Engines** and **Models** folders across drives.
   - **Step 2 — Hello World Engine & Model:** One-click installs a host-matched `llama.cpp` build (works on CPU-only or any GPU) plus the tiny universal `Qwen2.5-0.5B-Instruct (Q4_K_M, ~491 MB)` starter model — skipping downloads automatically if already in any library folder (`✓ In Library`).
   - **Step 3 — Launch & Test Chat:** Click **Create & Launch Hello World Server**, watch the live status turn **✓ Ready**, and click **Open Local Chat in Browser ↗** to send your first message.
   - **Step 4 — Size a Model for Your PC:** Continue straight to hardware-matched picks sized automatically to your largest GPU, system RAM, and desktop headroom.
4. **Stay up to date in one click:** Release builds check GitHub Releases automatically every 30 seconds and show an **`⬆ Update to vX.Y.Z`** button in the dashboard header (plus manual **Check for Updates** in Settings). When launched from `Downloads` or `Temp`, updating automatically installs LlamaWatcher to `%LOCALAPPDATA%\Programs\LlamaWatcher\llamawatcher.exe`, creates a **Start Menu** shortcut (`Win → LlamaWatcher`), refreshes **Start with Windows**, and relaunches — while custom portable folders / `--home` installs swap in place.
4. **Load the model that fits your hardware & use case:** In **Engines & Models → Recommended for Your PC**, choose a curated slot (**Best Intelligence**, **High Context**, **Max Speed**, **Best Subagent**, or **Concurrent 2**), download (or reuse `✓ In Library`), create the run config in one click, and hit **Launch Selected**.
5. **Chat or connect an agent harness:** Open the engine's built-in browser chat UI directly, or point any OpenAI-compatible client or coding-agent harness — like [Hermes](https://github.com/NousResearch/hermes-agent) or [Pi](https://github.com/badlogic/pi-mono) — at the exposed `/v1` API endpoint (automatically gated by your `engine_api_key` when configured).
6. **Benchmark, tweak, and compare on your rig:** Not sure if you have the best setup? Open **Tests & Benchmarks** to run test suites that score your config on your actual hardware, tweak YAML parameters (or click **Copy AI Context** to tune with an AI assistant), and easily compare speed/intelligence scores across different models and run configs side by side.
7. **Hands-off hosting & admin management:** Once you settle on a config, LlamaWatcher hosts the model runtime and exposes the endpoint for you — no terminal commands required — while tracking live logs, auto-restarting on crashes, saving crash forensics for follow-up, and giving you full web admin management.

### Linux *(Coming soon)*

> *Coming soon:* A guided Linux Quick Start and packaging walkthrough is on the way. `llamawatcher-linux-amd64` is already cross-compiled in CI on every release — see [Developer / CLI / Headless Usage](#developer--cli--headless-usage) below if you'd like to run it headless now.

### macOS *(Coming soon)*

> *Coming soon:* A native macOS Quick Start and Apple Silicon validation guide is on the way. `llamawatcher-darwin-arm64-headless` is already cross-compiled in CI on every release — see [Developer / CLI / Headless Usage](#developer--cli--headless-usage) below if you'd like to try it early.

---

## Key Features

- **Unified First-Time Setup Wizard**: Account creation, optional API key generation, multi-folder workspace paths, universal **Hello World** starter (`Qwen2.5 0.5B`), live `/health` status, browser chat link, and hardware-aware model sizing in one modal flow.
- **Hardware-Aware Recommendations (Engine-Agnostic)**: Automatically detects your largest GPU, system RAM, and Windows/Linux desktop headroom to pick the best engine (`llama.cpp`, `Basalt`, or `Strata`) and fill curated slots — **Best Intelligence** (≥64K), **High Context** (128K+), **Max Speed**, **Best Subagent** (32K), and **Concurrent 2** (`2×128K+` single direct model aligned with harness-level delegation such as [Hermes](https://github.com/NousResearch/hermes-agent) `delegation.max_concurrent_children: 2` + `delegation.reasoning_effort`) (see [`docs/hardware-sizing-guide.md`](docs/hardware-sizing-guide.md)).
- **Ready for Chat & Agent Harnesses**: Use the engine's built-in browser chat UI or point any OpenAI-compatible coding-agent harness such as [Hermes](https://github.com/NousResearch/hermes-agent) or [Pi](https://github.com/badlogic/pi-mono) directly at LlamaWatcher's hosted `/v1` endpoint (with optional `engine_api_key` protection).
- **Cross-Engine Concurrency Badges (`concurrent N`) & Consistent Prefab Configs**: Any run config with `max-running`, `parallel`, or `-np` set to `2` or higher automatically displays a **`concurrent N`** badge in the sidebar list, and recommendation cards standardize on **`Concurrent 2`** / **`Concurrent 2 ready`**. All prefab configs (templates, recommended picks, Hello World, and examples) ship with commented-out `# api-key-file` / `# api-key` and `# parallel: 2` / `# max-running: 2` lines ready to uncomment in one click.
- **Loopback-First Dashboard Network Access**: First-run setup stays safely on `127.0.0.1:7860` with no unexpected firewall prompts. Toggle **Allow LAN / VPN peers (`0.0.0.0`)** anytime under **Settings → Account & Security** (or opt in during Setup Wizard Step 1) — persists to `configs/_app.yaml` and rebinds the dashboard listener live without stopping your running model.
- **One-Click In-App Updates & Start Menu Integration**: Release builds display your current version pill, check GitHub Releases automatically, verify SHA-256, and let you install updates from the header **`⬆ Update`** button. Copies started from `Downloads` / `Temp` automatically install to `%LOCALAPPDATA%\Programs\LlamaWatcher\llamawatcher.exe` with a Start Menu shortcut and refreshed login autostart; custom portable folders and `--home` setups swap in place.
- **Optional Pair Mux & `subagent_profile`**: For clients or harnesses that cannot override `reasoning_effort` per subagent call, YAML run configs still support optional `pair_alias` + `subagent_profile` (exposing separate `planner` / `subagent` aliases with distinct default `reasoning_effort` values behind LlamaWatcher's built-in proxy on a single loaded model).
- **Multi-Folder Engines & Models Libraries**: Keep all `llama.cpp`, `Basalt`, and `Strata` builds together under one simple `engines/` parent folder (plus optional extra drives like `D:\engines`, `E:\weights`, or NAS mounts). Configs, Engine Manager, Recommended picks, and Quick Smoke-Test starters scan every configured folder equally and show **`✓ In Library`** instead of re-downloading.
- **Easy-to-Edit YAML Run Configs & Live CLI Preview**: Any engine flag works out of the box with live `--help` schema validation, hover tooltips, portable shorthand filenames, and **Copy AI Context** / **Paste & Test** agent tuning loops.
- **Measured-Only Speed-Tier Badges**: Run real benchmarks to earn honest speed tags (`xslow`, `slow`, `medium`, `med-high`, `fast` [50–90 tok/s], and CSS tartan **`xfast`** [90+ tok/s]).
- **Built-in & Custom Benchmark Suites**: Run test suites against your own rig to score speed vs. intelligence, detect thinking loops, view Pareto plots, run Tier 3/4 stress suites or external adapters (`llama-benchy`, `SACB`, `Toolery`), and compare config-hashed run histories side by side so you can tweak parameters and pick the best model setup easily.
- **Hands-Off Hosting, Process Supervision & Crash Forensics**: Hosts your chosen model runtime and exposes its API endpoint without terminal commands — with direct child spawning, `/health` polling, auto-restart circuit breaker on crash, saved crash forensics for follow-up, webhook alerts, optional desktop toasts, and OS-native teardown.
- **Live Server Logs (SSE), Crash Forensics Tab & Multi-Vendor GPU Telemetry**: Inspect live logs and structured **Crash Forensics** as sibling tabs right inside the **Run Config & Logs** pane (with one-click clear and webhook/toast alert settings in **Settings**), alongside NVIDIA (`nvidia-smi`), AMD (`amd-smi` / `rocm-smi`), Intel Arc (`xpu-smi`), and Apple Silicon (unified memory / Metal) telemetry.
- **Security & Scoped Remote Access**: Loopback-only admin setup, PBKDF2-SHA256 login, local `Secrets & API Keys` placeholders (`${secret:...}` / `${secret_file:...}`), optional native HTTPS/TLS ([`docs/https-homelab.md`](docs/https-homelab.md); see [`docs/security-review-todo.md`](docs/security-review-todo.md) for the planned 1-click built-in HTTPS roadmap), and scoped `observer` / `runner` Bearer tokens gated by per-config `allow_remote_run`.
- **Single-Binary Desktop + CLI + Headless Modes**: System tray icon, `--headless` server mode (`-tags headless` for pure-Go builds), `LLAMAWATCHER_HOME` / `--home` override, single-instance guard, and `env`/`status`/`run`/`logs`/`bench` CLI subcommands.

---

## Developer / CLI / Headless Usage

```sh
# Run from source (opens tray icon + web dashboard in your default browser)
go run .

# Run headless (no tray icon — ideal for servers, containers, or SSH)
./llamawatcher --headless

# Override home directory (self-contained configs, models, runtimes, and data)
./llamawatcher --home /path/to/llamawatcher-home

# Auto-launch a specific config on startup, or reset stored admin password
./llamawatcher --start gemma-4-e2b
./llamawatcher --reset-password

# CLI client subcommands (auto-discovers local daemon, or pass --url / --token)
./llamawatcher env
./llamawatcher run gemma-4-e2b --wait-healthy
./llamawatcher bench run smoke-fast --wait
```

*(On Windows, use `.\llamawatcher.exe`; build a console-free Windows tray binary with `go build -ldflags "-H=windowsgui -s -w" -o llamawatcher.exe .`.)*

### Headless Servers, Auto-Start & Network Access

- **Loopback-Only First-Run Setup:** On first launch (when `data/auth.json` does not exist), LlamaWatcher opens `http://127.0.0.1:7860` where the Setup Wizard creates your admin password (minimum 10 characters, salted PBKDF2-SHA256). Remote LAN/VPN clients cannot claim an unclaimed instance.
- **Restore Last Model & OS Login Autostart:** Whenever LlamaWatcher shuts down while a model is running, it remembers that config in `data/state.json` and relaunches it on next startup. On Windows, the tray menu's **Start with Windows** registers login autostart under `HKCU` without Admin elevation.
- **Headless Servers:** Set `LLAMAWATCHER_ADMIN_PASSWORD` (min 10 chars) on first run, or SSH port-forward (`-L 7860:127.0.0.1:7860`) to complete the loopback Setup Wizard.
- **LAN / MeshNet & Optional HTTPS/TLS:** Toggle **Settings → Account & Security → Dashboard Network Access** to switch `server.host` between `127.0.0.1` and `0.0.0.0` live (no model restart), or edit `configs/_app.yaml` directly (and optionally configure `tls_cert`/`tls_key` per [`docs/https-homelab.md`](docs/https-homelab.md)). Issue scoped `observer` or `runner` tokens under **Settings → Remote Access Tokens** and approve specific configs with **Allow remote run**.

### Install & Auto-Update Channel (Windows)

```powershell
# One-time install to %LOCALAPPDATA%\Programs\LlamaWatcher (no admin). Registers login autostart,
# a Start Menu shortcut, and sets the model run config that starts on launch.
powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -DefaultConfig qwen4-35b-a3b-basalt-dual128k
```

- **Pipeline:** every push to `main` runs vet/tests on Linux, builds a commit-stamped Windows GUI binary, smoke-tests it, and publishes it plus `latest.json` (SHA-256 manifest) to the rolling **`latest`** GitHub Release (`.github/workflows/build-release.yml`). Pushing a version tag (`v*`, e.g. `v1.0.0`) publishes a full public GitHub Release with Windows `.exe`, Linux, and macOS binaries plus `SHA256SUMS.txt`.
- **Self-update:** release builds check `latest.json` (stamped with version tags, URLs, and SHA-256 checksums) automatically every 30 seconds and surface an **`⬆ Update to vX.Y.Z`** button in the dashboard header plus manual **Check for Updates** in Settings. On Windows, copies launched from `Downloads` or `Temp` automatically install to `%LOCALAPPDATA%\Programs\LlamaWatcher\llamawatcher.exe`, create/refresh the Start Menu shortcut, and update `HKCU` login autostart so startup never points at a stale executable; canonical and portable/`--home` copies swap in place (`llamawatcher.exe.old` kept for rollback). All updates preserve your flags and active model (`--start <active config>`).
- **Controls:** set `"auto_update": false` in `settings.json` to opt out. `llamawatcher version` prints the build, `llamawatcher update` checks the channel (`--apply` installs while stopped), and `llamawatcher autostart enable|disable|status` manages login startup.
- **Uninstall:** `scripts\install.ps1 -Uninstall` (keeps your data in `%APPDATA%\LlamaWatcher`).

> **Security Model:** Admin sessions can edit run configs and launch local binaries. Keep a strong password, bind to `127.0.0.1` unless you need LAN/VPN access, use `${secret:...}` / `${secret_file:...}` placeholders instead of plaintext keys in YAML, and use a mesh VPN or TLS before exposing port `7860` across untrusted networks.

---

## Config Format & Example Library

Each `configs/<id>.yaml` file defines one runnable configuration (files prefixed with `_`, like `_app.yaml`, hold global defaults). Browse ready-to-use examples in [`configs/examples/`](configs/examples/README.md) — from the universal [`hello-world-qwen25-0.5b.yaml`](configs/examples/hello-world-qwen25-0.5b.yaml) starter to calibrated 8 GB–32 GB tier configs and `Concurrent 2` (`parallel: 2`) setups.

```yaml
engine: llama.cpp
name: Hello World (Qwen2.5 0.5B)
host: 127.0.0.1
port: 8080
model: qwen2.5-0.5b-instruct-q4_k_m.gguf
args:
  ctx-size: 4096
  n-gpu-layers: 99
  parallel: 1
```

---

## Adding Your Own Benchmark Tests (No Code Required)

You can add your own test suites by dropping a `.yaml` file into the `suites/` folder — no Go knowledge or recompiling required.

### 1. Create a Suite File
1. Copy `suites/example-custom.yaml.sample` to `suites/my-tests.yaml` (any `.yaml` or `.yml` file not starting with `_`).
2. Open the **Tests & Benchmarks** tab in the dashboard and click **Reload Suites**.
3. Your suite appears automatically as a runnable card and is also included when you click **Run Full Suite**.

### 2. YAML Test Format
```yaml
id: my-ops-eval                     # Unique ID (optional; defaults to filename)
name: My Ops & Coding Eval          # Display title in the UI
description: Checks JSON + Go SQL   # Short description
category: custom                    # "custom" or "rigor" appear on Pareto chart; "smoke" is excluded
estimated_duration: ~30s

tasks:
  - id: sql-fix
    name: Parameterized SQL Fix
    category: code                  # Badge shown in the task table
    weight: 1.5                     # Relative importance in Intelligence score (default: 1.0)
    temperature: 0.0                # Sampling temperature (default: 0.0)
    max_tokens: 1500                # Output token cap (including <think> tokens)
    timeout_sec: 60                 # Per-task timeout
    ideal_wall_ms: 12000            # Target responsiveness reference
    max_reasoning_tokens: 2000      # Flags OVERTHINK if exceeded
    system: You are a senior Go engineer.
    prompt: |
      Fix the SQL injection bug and return ONLY JSON:
      {"vulnerability": "sql_injection", "fixed_line": "..."}
    checks:
      json: true                    # Requires valid JSON in final content
      json_fields:                  # Exact field checks (supports dot.paths like meta.ok)
        vulnerability: "sql_injection"
      contains:                     # Substrings that MUST appear
        - "QueryRow"
      not_contains:                 # Substrings that MUST NOT appear
        - "Sprintf"
      regex:                        # Regular expressions that MUST match
        - 'QueryRow\([^)]*(\?|\$1)'
```

### 3. How Scoring Works
Every run tracks three primary numbers plus diagnostic flags:
- **Intelligence (`0–100` baseline, up to `200` on Full Suite):** Weighted pass rate across deterministic checks (`json`, `json_fields`, `contains`, `not_contains`, `regex`, or compiled Go unit tests). Baseline suites (Tier 1 Smoke + Tier 2 Agentic Rigor) score `0–100`; combining them with Tier 3 (`Frontier Hard`) adds up to `+50`, and Tier 4 (`Deep Context 48K / 112K`) adds another `+50` (`200` max).
- **Speed Score (`0–100`):** Computed from real wall-clock **Time-to-Answer** (including `<think>` tokens and TTFT), not raw decode tok/s alone.
- **Thinking Efficiency (`40%–100%`):** Flags and penalizes `TRUNCATED` responses, `OVERTHINK` token burn, and `LOOP` repetition spirals (aborted automatically during streaming).
- **Value Score (`0–200`):** `Intelligence * (0.75 + 0.25 * SpeedScore/100) * Efficiency` — accuracy gates speed so a fast-but-wrong model never beats a smart one.
- **Measured Speed-Tier Badges:** `<5 tok/s` `xslow`, `5–15` `slow`, `15–30` `medium`, `30–50` `med-high`, `50–90` `fast`, `90+` **`xfast`** (CSS tartan plaid badge).
- **Pareto Chart:** Plots **Speed vs. Intelligence** for real workloads (`smoke` suites excluded by default), dynamically scaling its Y-axis above `100` when Tier 3/4 runs are present.

### 4. Plugging In External Benchmark Tools (Developers)
Built-in and YAML suites implement the `Suite` interface in `internal/bench/types.go` (`Info()` + `Run()`). External harnesses such as `llama-benchy` or `llama-eval.py` can be integrated as a thin Go adapter in `internal/bench/` that runs the CLI and maps its output into `[]bench.TaskResult`.
