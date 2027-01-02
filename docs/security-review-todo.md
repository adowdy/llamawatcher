# Security Review TODO — Simple HTTPS & LAN / Meshnet Hardening

> **Current threat model note:** When LlamaWatcher binds `0.0.0.0:7860` over plain `http://`:
> - Traffic between **Nord Meshnet / Tailscale / WireGuard** peers is already encrypted inside the VPN tunnel itself.
> - However, **wildcard `0.0.0.0` also opens port `7860` on your local LAN / Wi-Fi interface**, where plain HTTP sends admin login credentials, session cookies, and Bearer tokens unencrypted to anyone on the same local network, and browsers show **"Not Secure"**.
> - See [`docs/https-homelab.md`](https://github.com/adowdy/llamawatcher/blob/main/docs/https-homelab.md) for the three supported HTTPS setups available today (`tailscale serve`, `mkcert`, and Caddy).

## 1. 1-Click Built-In HTTPS Toggle ("Keep It Simple" UX)

**Goal:** Let users flip a single **"Enable HTTPS (Local CA)"** toggle in **Settings → Account & Security** with zero CLI tools (`mkcert`, OpenSSL, or reverse proxies) required.

- [ ] **Built-in Go Local Root CA + leaf certificate generator** (`crypto/ecdsa` + `crypto/x509`, pure stdlib):
  - Store generated CA and server cert under `data/tls/` (`ca.crt`, `ca.key`, `server.crt`, `server.key`) with `0600` permissions on private keys.
  - Auto-populate **Subject Alternative Names (SANs)**: `localhost`, `127.0.0.1`, `::1`, machine hostname, `<hostname>.local`, and active non-loopback LAN / Meshnet / Tailscale IPv4 addresses.
  - Automatically regenerate leaf cert if host IPs change or cert nears expiration (keeping the same Root CA so client devices only trust it once).
- [ ] **Live TLS listener rebind** via `dashboardHTTP` in `main.go`:
  - Switch HTTP ↔ HTTPS immediately without stopping the running inference server.
  - Support a **Settings → Download Local CA Cert (`llamawatcher-ca.crt`)** button + 2-line trust guide for Windows/macOS/iOS/Android (for a clean green padlock with zero browser warnings).
- [ ] **Plain-HTTP quick alternative note**:
  - Keep existing `tailscale serve --bg 7860` documented as the zero-CA path for Tailscale users (automatically trusted Let's Encrypt cert + keeps `:7860` loopback-only).

## 2. Interface-Scoped Bind Option (Instead of Wildcard `0.0.0.0`)

**Goal:** Let Meshnet / Tailscale users expose the dashboard **only** on their encrypted VPN adapter so local Wi-Fi neighbors cannot reach `:7860` at all.

- [ ] Detect active network interfaces (`net.Interfaces()`), labeling loopback (`127.0.0.1`), Meshnet/Tailscale (`100.64.0.0/10`), and private LAN (`192.168.x.x` / `10.x.x.x`) addresses.
- [ ] Upgrade **Dashboard Network Access** in Settings from a binary checkbox (`127.0.0.1` vs `0.0.0.0`) to a simple dropdown:
  - `Local only (127.0.0.1)` *(default)*
  - `VPN / Meshnet interface only (100.x.x.x)` *(recommended when using Meshnet/Tailscale)*
  - `All interfaces (0.0.0.0)` *(LAN + VPN — pair with HTTPS)*

## 3. Session, Cookie & API Hardening Review

- [ ] Audit `Secure` cookie attribute across both native TLS and reverse-proxy `X-Forwarded-Proto: https`.
- [ ] Emit `Strict-Transport-Security` header when serving native TLS (opt-in / conservative `max-age` so reverting to HTTP during troubleshooting doesn't lock out local browsers).
- [ ] Add `Origin` / `Sec-Fetch-Site` same-origin CSRF validation on cookie-authenticated mutating `/api/*` requests when exposed beyond loopback.
- [ ] Audit Windows Firewall UX when switching to `0.0.0.0` or VPN-scoped bind (surface a concise tip to allow only on Private/Meshnet profiles, never Public Wi-Fi).
- [ ] Surface a persistent, subtle warning pill/banner whenever `server.host` is non-loopback over plain `http://` linking directly to HTTPS setup (`docs/https-homelab.md` or the future 1-click toggle).
- [ ] Audit `engine_api_key` enforcement reminder when any model config binds `0.0.0.0:8082` without `api-key` / `api-key-file`.
