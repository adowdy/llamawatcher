# Homelab HTTPS / TLS Setup Guide

By default, LlamaWatcher listens over plain HTTP on `http://127.0.0.1:7860` so local single-machine use requires zero certificates or configuration.

When you expose the dashboard to another device on your LAN or mesh VPN (`server.host: 0.0.0.0`), browsers display a **"Not Secure"** warning and send admin login sessions and Bearer tokens unencrypted unless protected by HTTPS/TLS.

LlamaWatcher supports **optional native HTTPS** directly via `configs/_app.yaml` (`server.tls_cert` and `server.tls_key`) or CLI flags (`--tls-cert` and `--tls-key`), and also works cleanly behind TLS reverse proxies (`X-Forwarded-Proto: https` automatically marks session cookies `Secure`).

Choose whichever of the three paths below fits your homelab best:

| Option | Best For | Cert Renewal | Extra Software |
| --- | --- | --- | --- |
| **1. Tailscale / Mesh VPN HTTPS** | Private remote access from laptops & phones with real trusted certs | Automatic (`tailscale serve`) | Tailscale |
| **2. `mkcert` + Native TLS** | Pure LAN / Nord Meshnet / WireGuard with zero reverse proxy | Long-lived local CA (~2+ years) | `mkcert` (one-time) |
| **3. Caddy Reverse Proxy** | Existing homelab hostnames or custom domains | Automatic | Caddy |

---

## Option 1: Tailscale / Mesh VPN HTTPS (Easiest Zero-CA Path)

### 1A. `tailscale serve` (Recommended — Zero Cert Management)

Keep LlamaWatcher on its safe loopback default (`server.host: 127.0.0.1`, `server.port: 7860` — no TLS flags needed) and let Tailscale terminate HTTPS in front of it:

1. Enable **MagicDNS** and **HTTPS Certificates** in the Tailscale admin console (**DNS** tab).
2. On the machine running LlamaWatcher, run:
   ```sh
   tailscale serve --bg 7860
   ```
3. Open `https://<machine>.<tailnet>.ts.net` from any device on your tailnet.

Tailscale automatically provisions and renews a publicly trusted Let's Encrypt certificate, forwards `X-Forwarded-Proto: https` so LlamaWatcher sets `Secure` session cookies, and keeps port `7860` closed on your LAN firewall.

### 1B. `tailscale cert` + Native LlamaWatcher TLS

If you want LlamaWatcher itself to serve HTTPS on `:7860`:

```sh
tailscale cert <machine>.<tailnet>.ts.net
```

Then point `configs/_app.yaml` at the generated files (or pass `--tls-cert` / `--tls-key`):

```yaml
server:
  host: 0.0.0.0
  port: 7860
  tls_cert: /path/to/<machine>.<tailnet>.ts.net.crt
  tls_key: /path/to/<machine>.<tailnet>.ts.net.key
```

> **Renewal note:** Certificates minted by `tailscale cert` expire every 90 days. Re-run `tailscale cert` and restart LlamaWatcher on a monthly cron/scheduled task to stay renewed.

> **Nord Meshnet / WireGuard users:** Mesh VPNs already encrypt packets between peers, but browsers still mark plain `http://` URLs as **"Not Secure"**. Pair Meshnet or WireGuard with **Option 2 (`mkcert`)** using your Meshnet hostname (e.g. `ad-gamerig`) to get a green padlock with zero extra proxies.

---

## Option 2: Trusted Local LAN Certs with `mkcert` + Native TLS

[`mkcert`](https://github.com/FiloSottile/mkcert) generates locally trusted certificates for LAN hostnames, `.local` names, Meshnet hostnames, and private IP addresses—with no reverse proxy required.

### 1. Install `mkcert`

- **Windows:** `winget install FiloSottile.mkcert` (or `choco install mkcert` / `scoop install mkcert`)
- **macOS:** `brew install mkcert`
- **Linux (Debian/Ubuntu):** `sudo apt install mkcert libnss3-tools`

### 2. Create and Trust Your Local Root CA

Run once on the LlamaWatcher host:

```sh
mkcert -install
```

### 3. Mint a Certificate for Your Hostnames and IPs

Include every hostname and IP address you use to open LlamaWatcher (including `localhost` and `127.0.0.1` so the local tray **Open Dashboard** link also validates cleanly):

**Windows (PowerShell):**
```powershell
$certDir = Join-Path $env:APPDATA "LlamaWatcher\certs"
New-Item -ItemType Directory -Force -Path $certDir | Out-Null
Set-Location $certDir
mkcert -cert-file server.crt -key-file server.key ad-gamerig ad-gamerig.local localhost 127.0.0.1 192.168.1.50
```

**Linux / macOS:**
```sh
mkdir -p ~/.local/share/llamawatcher/certs
cd ~/.local/share/llamawatcher/certs
mkcert -cert-file server.crt -key-file server.key my-gpu-box my-gpu-box.local localhost 127.0.0.1 192.168.1.50
```

*(Replace `ad-gamerig` / `192.168.1.50` with your machine's real hostname, Meshnet name, and LAN IP.)*

### 4. Enable Native TLS in LlamaWatcher

Add `tls_cert` and `tls_key` to `configs/_app.yaml` (relative paths resolve against your `configs/` directory, or use absolute paths):

```yaml
server:
  host: 0.0.0.0
  port: 7860
  tls_cert: C:\Users\<you>\AppData\Roaming\LlamaWatcher\certs\server.crt
  tls_key: C:\Users\<you>\AppData\Roaming\LlamaWatcher\certs\server.key
```

Alternatively, override on the command line (CLI flags override `_app.yaml`):

```powershell
.\llamawatcher.exe --host 0.0.0.0 --tls-cert .\certs\server.crt --tls-key .\certs\server.key
```

Restart LlamaWatcher. The startup log, `data/instance.json`, tray **Open Dashboard** menu item, and browser auto-open will automatically switch to `https://`.

### 5. Trust the Root CA on Client Devices (Laptop / Phone / Tablet)

Run `mkcert -CAROOT` on the host to locate `rootCA.pem`.

> **Security rule:** Copy **only** `rootCA.pem` to your other devices. **Never** copy or share `rootCA-key.pem`.

- **macOS:** Double-click `rootCA.pem` → Keychain Access → **System** keychain → double-click the cert → **Trust → Always Trust**.
- **Windows:** Double-click `rootCA.pem` → **Install Certificate** → **Local Machine** → **Place all certificates in the following store** → **Trusted Root Certification Authorities**.
- **iOS / iPadOS:** AirDrop `rootCA.pem` → **Settings → Profile Downloaded** (install) → **Settings → General → About → Certificate Trust Settings** (enable full trust).
- **Android:** **Settings → Security → Encryption & credentials → Install a certificate → CA certificate**.

---

## Option 3: Minimal Caddy Reverse Proxy

If you prefer keeping LlamaWatcher on plain HTTP (`127.0.0.1:7860`) behind a lightweight reverse proxy, [Caddy](https://caddyserver.com/) needs only three lines in a `Caddyfile`:

```caddyfile
ad-gamerig.local {
    tls internal
    reverse_proxy 127.0.0.1:7860
}
```

- Start Caddy (`caddy run` or install as a system service) and run `caddy trust` to install Caddy's local root CA on the host.
- If you own a public domain pointed at your homelab (or use a DNS-01 ACME plugin), remove `tls internal` and Caddy automatically obtains and renews a public Let's Encrypt certificate.
- Caddy forwards `X-Forwarded-Proto: https` automatically and streams LlamaWatcher's live SSE logs without extra buffering configuration.

---

## Firefox Certificate Trust Note

Unlike Chrome, Edge, and Safari, **Firefox uses its own built-in root certificate store by default** on Windows and macOS—so it may still display a certificate warning even after `mkcert -install` or `caddy trust`.

To make Firefox automatically trust certificates installed in your OS root store:

1. Open `about:config` in the Firefox address bar and accept the risk prompt.
2. Search for `security.enterprise_roots.enabled`.
3. Double-click it to set the value to **`true`**.
4. Restart Firefox.

*(On Linux, ensure `libnss3-tools` / `certutil` is installed before running `mkcert -install` so `mkcert` registers directly in Firefox's NSS store.)*

---

## CLI & Operational Notes

- **Zero-config HTTP stays default:** Leaving `tls_cert` and `tls_key` empty keeps `http://127.0.0.1:7860` unchanged. Setting only one of the two fails cleanly at startup with a clear error message.
- **First-run admin setup:** Creating the initial admin password remains loopback-only (`https://127.0.0.1:7860` when native TLS is enabled, or `http://127.0.0.1:7860` otherwise).
- **LlamaWatcher CLI (`env`, `status`, `run`, `logs`, `bench`):** Automatically discovers `https://` from `data/instance.json`. If your certificate only covers your LAN hostname (not `127.0.0.1`) or is self-signed, either point `--url https://<cert-hostname>:7860`, trust the CA via `mkcert -install`, or pass `--insecure` (or set `LLAMAWATCHER_INSECURE_TLS=1`).
- **Inference engine ports (`:8080`–`:8083`):** Native TLS secures the LlamaWatcher dashboard, authentication, `/api/*` control plane, and `/v1` OpenAI model router. Direct inference backends (`llama-server`, `basalt`, `strata`) remain HTTP unless configured separately or accessed through LlamaWatcher's `/v1` router over HTTPS.
