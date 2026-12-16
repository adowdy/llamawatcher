# LlamaWatcher

Lightweight Windows system-tray launcher, web dashboard, and benchmark runner for `llama.cpp` (`llama-server`), built in Go for easy Linux portability.

## Features

- **Easy-to-edit YAML run configs** stored in an OS-friendly config folder (`%APPDATA%\LlamaWatcher\configs` on Windows, `~/.config/llamawatcher/configs` on Linux, `~/Library/Application Support/LlamaWatcher/configs` on macOS — see `configs/examples/` for starter templates).
- **Per-config `runtime_dir`** so you can point different configs at different `llama.cpp` builds/folders side-by-side.
- **Flexible `args` map**: any `llama-server` flag works out of the box (scalars, booleans, single-dash flags like `-ngl`, and repeated flags like `override-tensor`).
- **Live CLI preview & YAML editor** in the browser dashboard (`http://127.0.0.1:7860`).
- **Process supervision & clean teardown** (Windows Job Objects + `BelowNormal` priority support; Linux `Setpgid` support).
- **Live server logs (SSE)** and **Multi-Vendor GPU telemetry**: NVIDIA (`nvidia-smi`), AMD (`amd-smi` / `rocm-smi`), Intel Arc (`xpu-smi`), and Apple Silicon (unified memory / Metal via `system_profiler` + `vm_stat`).
- **Built-in & Custom Benchmark Suites**: Speed vs. Intelligence scoring, thinking-loop detection, Pareto plot, and config-hashed run history.
- **Authentication Gate**: Salted PBKDF2-SHA256 admin login with `HttpOnly` session cookies and login rate-limiting.
- **System tray** + `--headless` mode for CLI, macOS, or Linux servers (`go build -tags headless` for pure-Go CGO-free headless builds).

## Quick Start

```powershell
# Run with system tray + web dashboard
go run .

# Or build a standalone Windows tray binary (no console window)
go build -ldflags "-H=windowsgui" -o llamawatcher.exe .
.\llamawatcher.exe

# Run headless (no tray icon — great for CLI testing or Linux servers)
.\llamawatcher.exe --headless

# Auto-launch a specific config on startup
.\llamawatcher.exe --start gemma-4-e2b

# Reset stored password (re-enables loopback first-run setup)
.\llamawatcher.exe --reset-password
```

### First-Time Setup, Auto-Start & Network Access

- **Loopback-Only First-Run Setup:** On first launch (when `data/auth.json` does not exist), LlamaWatcher automatically opens `http://127.0.0.1:7860` where you create your admin password directly (minimum 10 characters, saved as a salted PBKDF2-SHA256 hash). Remote LAN/MeshNet clients are strictly blocked from claiming the account during setup.
- **Start with Windows & Restore Last Model:** Right-click the Windows tray icon and check **Start with Windows** to register LlamaWatcher under `HKCU\Software\Microsoft\Windows\CurrentVersion\Run` (no Admin required). Whenever LlamaWatcher closes or Windows restarts while a model is running, it remembers that config in `data/state.json` and automatically starts it again on next launch using its current YAML config.
- **Headless Servers:** Set `LLAMAWATCHER_ADMIN_PASSWORD` (min 10 chars) on first run, or SSH port-forward (`-L 7860:127.0.0.1:7860`) to complete the loopback setup wizard.
- **LAN / MeshNet:** Set `server.host: 0.0.0.0` in `configs/_app.yaml` and allow TCP port `7860` through your firewall.

> **Security Model:** Authenticated users can edit run configs and launch configured local binaries. Always keep a strong password, bind to `127.0.0.1` unless you need LAN/VPN access, and do not expose port `7860` directly to the public internet without a TLS reverse proxy.

## Config Format

Each `configs/<id>.yaml` file defines one runnable configuration (files prefixed with `_`, like `_app.yaml`, hold global defaults):

```yaml
name: Gemma 4 E2B (Fast Test)
runtime_dir: C:\llamacpp
binary: llama-server.exe
host: 127.0.0.1
port: 8083
model: C:\weights\gemma-4-E2B-it-Q4_K_M.gguf
args:
  device: CUDA0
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
- **Intelligence (`0–100`):** Weighted pass rate across deterministic checks (`json`, `json_fields`, `contains`, `not_contains`, `regex`, or compiled Go unit tests in the built-in suite).
- **Speed Score (`0–100`):** Computed from real wall-clock **Time-to-Answer** (including `<think>` tokens and TTFT), not raw decode tok/s alone.
- **Thinking Efficiency (`40%–100%`):** Flags and penalizes `TRUNCATED` responses, `OVERTHINK` token burn, and `LOOP` repetition spirals (which are aborted automatically during streaming).
- **Value Score (`0–100`):** `Intelligence * (0.75 + 0.25 * SpeedScore/100) * Efficiency` — accuracy gates speed so a fast-but-wrong model never beats a smart one.
- **Pareto Chart:** Plots **Speed vs. Intelligence** for real workloads (`smoke` suites are excluded by default so they don't skew the chart).

### 4. Plugging In External Benchmark Tools (Developers)
Built-in and YAML suites implement the `Suite` interface in `internal/bench/types.go` (`Info()` + `Run()`). External harnesses such as `llama-benchy` or `llama-eval.py` can be integrated as a thin Go adapter in `internal/bench/` that runs the CLI and maps its output into `[]bench.TaskResult`.
