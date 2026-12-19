<#
.SYNOPSIS
  Installs (or updates / uninstalls) LlamaWatcher for the current user on Windows.

.DESCRIPTION
  - Installs llamawatcher.exe to %LOCALAPPDATA%\Programs\LlamaWatcher (no admin needed).
  - Registers login autostart (HKCU Run) pointing at the installed exe, so it launches on
    boot and starts your default model config (settings.json: auto_start_default).
  - Adds a Start Menu shortcut.
  - After install the app keeps itself current: it polls the rolling "latest" GitHub release
    that CI publishes on every push to main, and updates when the model server is idle.

  Your configs, models, secrets, and settings live in %APPDATA%\LlamaWatcher and are never touched.

.PARAMETER FromFile
  Install this local exe instead of downloading the latest release (e.g. a dev build).
.PARAMETER DefaultConfig
  Config ID to set as the default model run config and auto-start on launch.
.PARAMETER NoLaunch
  Do not start the app after installing.
.PARAMETER Uninstall
  Remove the app, shortcut, and autostart entry (data is kept).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -DefaultConfig qwen4-35b-a3b-basalt-dual128k
#>
[CmdletBinding()]
param(
  [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'Programs\LlamaWatcher'),
  [string]$FromFile,
  [string]$DefaultConfig,
  [string]$Repo = 'adowdy/llamawatcher',
  [switch]$NoLaunch,
  [switch]$Uninstall
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$exe       = Join-Path $InstallDir 'llamawatcher.exe'
$dataRoot  = Join-Path $env:APPDATA 'LlamaWatcher'
$settings  = Join-Path $dataRoot 'settings.json'
$shortcut  = Join-Path ([Environment]::GetFolderPath('Programs')) 'LlamaWatcher.lnk'

# llamawatcher.exe is a GUI-subsystem binary: PowerShell's `&` neither waits for it nor shows its output.
function Invoke-LlamaWatcher {
  param([Parameter(ValueFromRemainingArguments)][string[]]$CliArgs)
  $out = Join-Path $env:TEMP 'lw-install-out.txt'
  $p = Start-Process -FilePath $exe -ArgumentList $CliArgs -Wait -PassThru -NoNewWindow -RedirectStandardOutput $out
  if (Test-Path $out) { Get-Content $out | Write-Host }
  if ($p.ExitCode -ne 0) { throw "llamawatcher $($CliArgs -join ' ') failed (exit $($p.ExitCode))" }
}

function Stop-RunningLlamaWatcher {
  # Kill the whole tree (the app + its inference engine) of whichever instance owns the data dir,
  # so the new copy is not blocked by the single-instance guard or a held model port.
  $inst = Join-Path $dataRoot 'data\instance.json'
  if (Test-Path $inst) {
    try {
      $pid_ = (Get-Content $inst -Raw | ConvertFrom-Json).pid
      $proc = if ($pid_) { Get-Process -Id $pid_ -ErrorAction SilentlyContinue } else { $null }
      # instance.json can be stale and its PID reused: only kill it if it really is LlamaWatcher.
      if ($proc -and $proc.ProcessName -like 'llamawatcher*') {
        Write-Host "Stopping running LlamaWatcher (pid $pid_) and its engine..."
        & taskkill.exe /PID $pid_ /T /F | Out-Null
      }
    } catch { Write-Warning "Could not stop running instance: $_" }
  }
  # Anything still running from the install dir (also releases the file lock for the copy).
  Get-Process -Name 'llamawatcher' -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -eq $exe } | ForEach-Object { & taskkill.exe /PID $_.Id /T /F | Out-Null }
  Start-Sleep -Seconds 2
}

if ($Uninstall) {
  Stop-RunningLlamaWatcher
  if (Test-Path $exe) { Invoke-LlamaWatcher autostart disable }
  if (Test-Path $shortcut) { Remove-Item $shortcut -Force }
  if (Test-Path $InstallDir) { Remove-Item $InstallDir -Recurse -Force }
  Write-Host "Uninstalled. Your data in $dataRoot was kept."
  return
}

New-Item -ItemType Directory -Force $InstallDir | Out-Null
$staged = Join-Path $InstallDir 'llamawatcher.exe.staged'

if ($FromFile) {
  Write-Host "Installing from $FromFile"
  Copy-Item -LiteralPath $FromFile -Destination $staged -Force
} else {
  $base = "https://github.com/$Repo/releases/download/latest"
  Write-Host "Fetching latest manifest from $base ..."
  $m = Invoke-RestMethod -Uri "$base/latest.json" -UseBasicParsing
  $asset = $m.assets.'windows-amd64'
  if (-not $asset) { throw 'Latest release has no windows-amd64 asset.' }
  if ($asset.url -notlike "https://github.com/$Repo/releases/download/*") { throw "Unexpected asset URL: $($asset.url)" }
  Write-Host "Downloading $($m.commit.Substring(0,7)) ($($m.built_at)) ..."
  Invoke-WebRequest -Uri $asset.url -OutFile $staged -UseBasicParsing
  $hash = (Get-FileHash $staged -Algorithm SHA256).Hash.ToLower()
  if ($hash -ne $asset.sha256.ToLower()) { Remove-Item $staged -Force; throw "SHA256 mismatch (got $hash, expected $($asset.sha256))." }
}

Stop-RunningLlamaWatcher
Move-Item -LiteralPath $staged -Destination $exe -Force
Write-Host "Installed: $exe"
Invoke-LlamaWatcher version

# Default model + runtime run config, persisted in settings.json (preserving everything else).
if ($DefaultConfig) {
  New-Item -ItemType Directory -Force $dataRoot | Out-Null
  $s = if (Test-Path $settings) { Get-Content $settings -Raw | ConvertFrom-Json } else { [pscustomobject]@{} }
  $s | Add-Member -NotePropertyName default_config_id   -NotePropertyValue $DefaultConfig -Force
  $s | Add-Member -NotePropertyName auto_start_default  -NotePropertyValue $true -Force
  $s | ConvertTo-Json -Depth 10 | Set-Content -Path $settings -Encoding UTF8
  Write-Host "Default config set to '$DefaultConfig' (auto-start on launch)."
} elseif (Test-Path $settings) {
  $s = Get-Content $settings -Raw | ConvertFrom-Json
  if (-not $s.default_config_id -or -not $s.auto_start_default) {
    Write-Warning "No default config with auto-start is set in $settings; the model will not start on login. Re-run with -DefaultConfig <id>."
  } else {
    Write-Host "Default config: $($s.default_config_id) (auto-start on launch)."
  }
} else {
  Write-Warning "No settings yet. Re-run with -DefaultConfig <id> once you have a run config."
}

# Login autostart -> the installed exe (the updater replaces this file in place, so the path is stable).
Invoke-LlamaWatcher autostart enable

# Start Menu shortcut.
$ws = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut($shortcut)
$lnk.TargetPath = $exe
$lnk.WorkingDirectory = $InstallDir
$lnk.Description = 'LlamaWatcher'
$lnk.Save()

if (-not $NoLaunch) {
  Start-Process -FilePath $exe -ArgumentList '--no-browser' -WorkingDirectory $InstallDir
  Write-Host 'LlamaWatcher started (dashboard: http://127.0.0.1:7860).'
}
Write-Host 'Done. It will start at login and keep itself up to date.'
