# LlamaWatcher

Lightweight Windows system-tray launcher and web dashboard for `llama.cpp` (`llama-server`), built in Go for easy Linux portability.

## Features (v1)

- **Easy-to-edit YAML run configs** in `configs/` (one file per model or parameter experiment).
- **Per-config `runtime_dir`** so you can point different configs at different `llama.cpp` builds/folders.
- **Flexible `args` map**: any `llama-server` flag works out of the box (scalars, booleans, and repeated flags like `override-tensor`).
- **Live CLI preview & YAML editor** in the browser dashboard (`http://127.0.0.1:7860`).
- **Process supervision & clean teardown** (Windows Job Objects + `BelowNormal` priority support; Linux `Setpgid` support).
- **Live server logs (SSE)** and **NVIDIA GPU telemetry** (`nvidia-smi`).
- **System tray** + `--headless` mode for CLI or Linux servers.

## Quick Start

```powershell
# Run with system tray + web dashboard
go run .

# Or build a standalone binary
go build -o llamawatcher.exe .
.\llamawatcher.exe

# Run headless (no tray icon — great for CLI testing or Linux servers)
.\llamawatcher.exe --headless

# Auto-launch a specific config on startup
.\llamawatcher.exe --start gemma-4-e2b
```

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
