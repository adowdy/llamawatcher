# LlamaWatcher

Lightweight system-tray launcher, web dashboard, and benchmark runner for local AI inference engines (`llama.cpp`, `basalt`, `strata`), built in Go.

> **Platform Status:** Designed to be platform-agnostic across **Windows, Linux, and macOS** (cross-compiled in CI on every PR). Live end-to-end testing so far has been primarily on **Windows**; Linux and macOS runtime validation is upcoming.

## Features

- **Easy-to-edit YAML run configs** that work out of the box across all major platforms (Windows, Linux, and macOS).
- **Built-in runtime, hardware-aware sizing & model management**: detect your largest GPU, RAM, and Windows desktop headroom reserve to pick from 3 curated slots per engine (`llama.cpp`, `basalt`, `strata`) — including automatic 64K baseline vs. 32K higher-intelligence alternates — and pull engines & Hugging Face models from **Models & Engines** (see [`docs/hardware-sizing-guide.md`](docs/hardware-sizing-guide.md)).
- **Flexible `args` map**: any engine flag works out of the box (scalars, booleans, single-dash flags like `-ngl`, and repeated flags like `override-tensor`), with live `--help` schema validation and hover tooltips.
- **Live CLI preview & YAML editor** in the browser dashboard (`http://127.0.0.1:7860`), plus **Copy AI Context** / **Paste & Test** agent optimization loop.
- **Process supervision & clean teardown**: direct child spawning, `/health` polling, crash forensics + auto-restart circuit breaker, and OS-native process-group/job teardown.
- **Live server logs (SSE)** and **Multi-Vendor GPU telemetry**: NVIDIA (`nvidia-smi`), AMD (`amd-smi` / `rocm-smi`), Intel Arc (`xpu-smi`), and Apple Silicon (unified memory / Metal).
- **Built-in & Custom Benchmark Suites**: Speed vs. Intelligence scoring, measured-only Speed-Tier badges (`too-slow` through CSS tartan `agentic-plaid`), thinking-loop detection, Pareto plot, external adapters (`llama-benchy`, `SACB`, `Toolery`), and config-hashed run history.
- **Security & Scoped Remote Access**: Loopback-only admin setup, PBKDF2-SHA256 login, local `Secrets & API Keys` placeholders (`${secret:...}` / `${secret_file:...}`) so YAML files stay shareable, and scoped `observer` / `runner` Bearer tokens gated by per-config `allow_remote_run`.
- **Single-Binary Desktop + CLI + Headless Modes**: System tray, `--headless` server mode (`-tags headless` for pure-Go builds), `LLAMAWATCHER_HOME` / `--home` override, single-instance guard, and `env`/`status`/`run`/`logs`/`bench` CLI subcommands.

## Quick Start

```sh
# Run from source (opens tray icon + web dashboard in your default browser)
go run .

# Run headless (no tray icon — ideal for servers, containers, or SSH)
./llamawatcher --headless

# Override home directory (self-contained configs, models, runtimes, and data)
./llamawatcher --home /path/to/llamawatcher-home

# Optional native HTTPS/TLS (or set server.tls_cert / server.tls_key in configs/_app.yaml)
./llamawatcher --host 0.0.0.0 --tls-cert ./certs/server.crt --tls-key ./certs/server.key

# Auto-launch a specific config on startup, or reset stored admin password
./llamawatcher --start gemma-4-e2b
./llamawatcher --reset-password

# CLI client subcommands (auto-discovers local daemon, or pass --url / --token)
./llamawatcher env
./llamawatcher run gemma-4-e2b --wait-healthy
./llamawatcher bench run smoke-fast --wait
```

*(On Windows, use `.\llamawatcher.exe`; build a console-free Windows tray binary with `go build -ldflags "-H=windowsgui" -o llamawatcher.exe .`.)*

### First-Time Setup, Auto-Start & Network Access

- **Loopback-Only First-Run Setup:** On first launch (when `data/auth.json` does not exist), LlamaWatcher opens `http://127.0.0.1:7860` where you create your admin password directly (minimum 10 characters, saved as a salted PBKDF2-SHA256 hash). Remote LAN/VPN clients are blocked from claiming the account during setup.
- **Restore Last Model & OS Login Autostart:** Whenever LlamaWatcher shuts down while a model is running, it remembers that config in `data/state.json` and relaunches it on next startup. On Windows, the tray menu's **Start with Windows** option registers login autostart under `HKCU` without requiring Admin elevation.
- **Headless Servers:** Set `LLAMAWATCHER_ADMIN_PASSWORD` (min 10 chars) on first run, or SSH port-forward (`-L 7860:127.0.0.1:7860`) to complete the loopback setup wizard.

### Install \& Auto-Update Channel (Windows)

```powershell
# One-time install to %LOCALAPPDATA%\Programs\LlamaWatcher (no admin). Registers login autostart,
# a Start Menu shortcut, and sets the model run config that starts on launch.
powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -DefaultConfig qwen4-35b-a3b-basalt-dual128k
```

- **Pipeline:** every push to `main` runs vet/tests on Linux, then builds a commit-stamped Windows binary, smoke-tests it, and publishes it plus `latest.json` (SHA-256 manifest) to the rolling **`latest`** GitHub Release (`.github/workflows/build-release.yml`).
- **Self-update:** installed (CI-built) copies poll that manifest every 10 minutes, verify the SHA-256, then **wait until the model server is idle** (Basalt `/v1/status` / llama.cpp `/slots`; no model running = apply immediately). They then swap the exe in place (previous build kept as `llamawatcher.exe.old`), relaunch themselves with the same flags and the model that was serving (`--start <active config>`), and the new process waits for the old PID to release its ports. Login autostart keeps pointing at the same installed path, so it persists across updates.
- **Controls:** set `"auto_update": false` in `settings.json` to opt out. `llamawatcher version` prints the build, `llamawatcher update` checks the channel (`--apply` installs while the app is stopped), and `llamawatcher autostart enable|disable|status` manages login startup. Plain `go build` binaries are unstamped dev builds and never self-update.
- **Trust model:** updates are only accepted from `https://github.com/<repo>/releases/download/` and must match the manifest's SHA-256. The manifest comes from the same repo, so repo write access is the trust root; protect `main` accordingly.
- **Uninstall:** `scripts\install.ps1 -Uninstall` (keeps your data in `%APPDATA%\LlamaWatcher`).
- **LAN / MeshNet, HTTPS & Remote Agents:** Set `server.host: 0.0.0.0` in `configs/_app.yaml` and allow TCP port `7860` through your firewall. To eliminate browser "Not Secure" warnings and encrypt login sessions / Bearer tokens over your LAN or VPN, see the [Homelab HTTPS / TLS Setup Guide](docs/https-homelab.md) (Tailscale Serve, `mkcert` + native `--tls-cert`/`--tls-key`, or a 3-line Caddy reverse proxy). Issue scoped `observer` or `runner` tokens under **Settings → Remote Access Tokens** and approve specific configs with **Allow remote run**.

> **Security Model:** Admin sessions can edit run configs and launch local binaries. Keep a strong password, bind to `127.0.0.1` unless you need LAN/VPN access, use `${secret:...}` / `${secret_file:...}` placeholders instead of plaintext keys in YAML, and enable [native HTTPS/TLS or a mesh VPN / reverse proxy](docs/https-homelab.md) before exposing port `7860` across untrusted networks.

## Config Format

Each `configs/<id>.yaml` file defines one runnable configuration (files prefixed with `_`, like `_app.yaml`, hold global defaults):

```yaml
name: Gemma 4 E2B (Fast Test)
runtime_dir: /path/to/llamacpp
binary: llama-server        # llama-server.exe on Windows
host: 127.0.0.1
port: 8083
model: /path/to/weights/gemma-4-E2B-it-Q4_K_M.gguf
args:
  ctx-size: 32768
  n-gpu-layers: 99
```

---

## Adding Your Own Benchmark Tests (No Code Required)

You can add your own test suites by dropping a `.yaml` file into the `suites/` folder—no Go knowledge or recompiling required.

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
- **Intelligence (`0–100` baseline, up to `200` on Full Suite):** Weighted pass rate across deterministic checks (`json`, `json_fields`, `contains`, `not_contains`, `regex`, or compiled Go unit tests). Baseline suites (Tier 1 Smoke + Tier 2 Agentic Rigor) score `0–100`; combining them with Tier 3 (`Frontier Hard`) adds up to `+50`, and Tier 4 (`Deep Context 48K / 112K`) adds another `+50` (`200` max) so high-performing models can differentiate above `100`.
- **Speed Score (`0–100`):** Computed from real wall-clock **Time-to-Answer** (including `<think>` tokens and TTFT), not raw decode tok/s alone.
- **Thinking Efficiency (`40%–100%`):** Flags and penalizes `TRUNCATED` responses, `OVERTHINK` token burn, and `LOOP` repetition spirals (which are aborted automatically during streaming).
- **Value Score (`0–200`):** `Intelligence * (0.75 + 0.25 * SpeedScore/100) * Efficiency` — accuracy gates speed so a fast-but-wrong model never beats a smart one.
- **Pareto Chart:** Plots **Speed vs. Intelligence** for real workloads (`smoke` suites are excluded by default), dynamically scaling its Y-axis above `100` when Tier 3/4 runs are present.

### 4. Plugging In External Benchmark Tools (Developers)
Built-in and YAML suites implement the `Suite` interface in `internal/bench/types.go` (`Info()` + `Run()`). External harnesses such as `llama-benchy` or `llama-eval.py` can be integrated as a thin Go adapter in `internal/bench/` that runs the CLI and maps its output into `[]bench.TaskResult`.
