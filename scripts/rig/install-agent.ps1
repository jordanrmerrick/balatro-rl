<#
.SYNOPSIS
Installs, updates or removes the Balatro rig agent on this Windows PC.

.DESCRIPTION
- Installs uv if it is missing (no admin rights, no WSL).
- Downloads this repository from GitHub into %LOCALAPPDATA%\balatro-rig\agent.
- Creates the agent's Python environment and a `rig` command.
- Creates %APPDATA%\balatro-rig\config.toml from the example the first time.
- Adds the agent to Windows startup (Task Manager > Startup apps can turn it
  off) and starts it. Its tray icon controls it.
- Keeps Windows from restarting the PC by itself, so jobs aren't cut off: no
  automatic restarts for updates while you are signed in (updates still
  install; you restart when it suits you), active hours 8:00-2:00, and wake
  timers on (for the training schedule's morning wake). This needs
  administrator rights once (a UAC prompt), and only when something has to
  change. The previous values are saved, and -Uninstall restores them.
  -NoSystemSettings skips this part.

Running it again updates the agent: a running job saves and stops first, then
resumes when the new agent starts.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File install-agent.ps1
.EXAMPLE
powershell -ExecutionPolicy Bypass -File install-agent.ps1 -Ref some-branch
.EXAMPLE
powershell -ExecutionPolicy Bypass -File install-agent.ps1 -Uninstall
.EXAMPLE
powershell -ExecutionPolicy Bypass -File install-agent.ps1 -NoSystemSettings
#>
param(
    [string]$Repo = "jordanrmerrick/balatro-rl",
    [string]$Ref = "main",
    [switch]$Uninstall,
    [switch]$NoStart,
    [switch]$NoSystemSettings
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$RigHome = Join-Path $env:LOCALAPPDATA "balatro-rig"
$Src = Join-Path $RigHome "agent"
$ConfigDir = Join-Path $env:APPDATA "balatro-rig"
$Config = Join-Path $ConfigDir "config.toml"
$Startup = [Environment]::GetFolderPath("Startup")
$Shortcut = Join-Path $Startup "Balatro rig agent.lnk"
$BinDir = Join-Path $env:USERPROFILE ".local\bin"
$Python = Join-Path $Src ".venv\Scripts\python.exe"
$PythonW = Join-Path $Src ".venv\Scripts\pythonw.exe"
$SettingsBackup = Join-Path $RigHome "windows-settings-backup.json"

# Windows settings the rig wants (see the description above).
$AuKey = "HKLM:\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate\AU"
$UxKey = "HKLM:\SOFTWARE\Microsoft\WindowsUpdate\UX\Settings"
$ActiveStart = 8   # active hours 8:00 to 2:00: 18 hours, the most Windows allows
$ActiveEnd = 2

# Runs elevated. Never uses New-Item -Force on an existing key: on the registry
# that recreates the key and drops its other values.
$ApplySettings = @'
param([string]$Backup, [int]$Start, [int]$End)
$ErrorActionPreference = "Stop"
$au = "HKLM:\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate\AU"
$ux = "HKLM:\SOFTWARE\Microsoft\WindowsUpdate\UX\Settings"
if (-not (Test-Path $Backup)) {
    $old = @{}
    $p = Get-ItemProperty -Path $au -ErrorAction SilentlyContinue
    if ($p -and $null -ne $p.NoAutoRebootWithLoggedOnUsers) { $old.NoAutoRebootWithLoggedOnUsers = $p.NoAutoRebootWithLoggedOnUsers }
    $q = Get-ItemProperty -Path $ux -ErrorAction SilentlyContinue
    if ($q -and $null -ne $q.ActiveHoursStart) { $old.ActiveHoursStart = $q.ActiveHoursStart }
    if ($q -and $null -ne $q.ActiveHoursEnd) { $old.ActiveHoursEnd = $q.ActiveHoursEnd }
    New-Item -ItemType Directory -Force -Path (Split-Path $Backup) | Out-Null
    $old | ConvertTo-Json | Set-Content -Path $Backup -Encoding UTF8
}
foreach ($k in @($au, $ux)) { if (-not (Test-Path $k)) { New-Item -Path $k | Out-Null } }
Set-ItemProperty -Path $au -Name NoAutoRebootWithLoggedOnUsers -Value 1 -Type DWord
Set-ItemProperty -Path $ux -Name ActiveHoursStart -Value $Start -Type DWord
Set-ItemProperty -Path $ux -Name ActiveHoursEnd -Value $End -Type DWord
powercfg /setacvalueindex SCHEME_CURRENT SUB_SLEEP RTCWAKE 1
powercfg /setactive SCHEME_CURRENT
'@

$RestoreSettings = @'
param([string]$Backup)
$ErrorActionPreference = "Stop"
$au = "HKLM:\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate\AU"
$ux = "HKLM:\SOFTWARE\Microsoft\WindowsUpdate\UX\Settings"
$old = Get-Content -Path $Backup -Raw | ConvertFrom-Json
if ($null -ne $old.NoAutoRebootWithLoggedOnUsers) {
    Set-ItemProperty -Path $au -Name NoAutoRebootWithLoggedOnUsers -Value $old.NoAutoRebootWithLoggedOnUsers -Type DWord
} else {
    Remove-ItemProperty -Path $au -Name NoAutoRebootWithLoggedOnUsers -ErrorAction SilentlyContinue
}
foreach ($name in @("ActiveHoursStart", "ActiveHoursEnd")) {
    if ($null -ne $old.$name) { Set-ItemProperty -Path $ux -Name $name -Value $old.$name -Type DWord }
}
Remove-Item -Path $Backup
'@

function Test-IsAdmin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    return ([Security.Principal.WindowsPrincipal]$id).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

# Run a script block's text as administrator (a UAC prompt unless already
# elevated). Returns $true if it ran and succeeded.
function Invoke-AsAdmin([string]$Script, [string[]]$ScriptArgs) {
    $file = Join-Path $env:TEMP ("balatro-rig-" + [guid]::NewGuid().ToString("N") + ".ps1")
    Set-Content -Path $file -Value $Script -Encoding UTF8
    try {
        if (Test-IsAdmin) {
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $file @ScriptArgs
            return ($LASTEXITCODE -eq 0)
        }
        $quoted = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$file`"") + ($ScriptArgs | ForEach-Object { "`"$_`"" })
        $proc = Start-Process -FilePath "powershell.exe" -ArgumentList $quoted -Verb RunAs -Wait -PassThru -WindowStyle Hidden
        return ($proc.ExitCode -eq 0)
    } catch {
        return $false
    } finally {
        Remove-Item $file -ErrorAction SilentlyContinue
    }
}

function Test-SettingsApplied {
    $p = Get-ItemProperty -Path $AuKey -ErrorAction SilentlyContinue
    $q = Get-ItemProperty -Path $UxKey -ErrorAction SilentlyContinue
    return ($p -and $p.NoAutoRebootWithLoggedOnUsers -eq 1 -and $q -and
            $q.ActiveHoursStart -eq $ActiveStart -and $q.ActiveHoursEnd -eq $ActiveEnd)
}

function Set-WindowsSettings {
    if ($NoSystemSettings) { return }
    if (Test-SettingsApplied) {
        Write-Host "Windows settings: already set (no automatic update restarts while signed in; active hours $($ActiveStart):00-$($ActiveEnd):00)."
        return
    }
    Write-Host "Windows settings: asking for administrator rights to stop automatic update restarts..."
    if (Invoke-AsAdmin $ApplySettings @($SettingsBackup, "$ActiveStart", "$ActiveEnd")) {
        Write-Host "Windows settings: no automatic update restarts while signed in; active hours $($ActiveStart):00-$($ActiveEnd):00; wake timers on."
    } else {
        Write-Warning "Windows settings were not changed (the prompt was declined or failed). Run the installer again to retry, or add -NoSystemSettings."
    }
}

function Stop-Agent {
    if (-not (Test-Path $Python)) { return }
    $running = Get-Process pythonw -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -eq $PythonW }
    if (-not $running) { return }
    Write-Host "Asking the running agent to save its job and stop..."
    & $Python -m rig agent stop | Out-Null
    $deadline = (Get-Date).AddMinutes(5)
    while ((Get-Date) -lt $deadline) {
        $running = Get-Process pythonw -ErrorAction SilentlyContinue |
            Where-Object { $_.Path -eq $PythonW }
        if (-not $running) { return }
        Start-Sleep -Seconds 2
    }
    Write-Host "The agent did not stop in 5 minutes; stopping it (the job resumes from its last save)."
    $running | Stop-Process -Force
}

if ($Uninstall) {
    Stop-Agent
    Remove-Item $Shortcut -ErrorAction SilentlyContinue
    Remove-Item (Join-Path $BinDir "rig.cmd") -ErrorAction SilentlyContinue
    if (Test-Path $SettingsBackup) {
        Write-Host "Restoring the Windows settings the installer changed (administrator rights needed)..."
        if (Invoke-AsAdmin $RestoreSettings @($SettingsBackup)) {
            Write-Host "Windows settings restored."
        } else {
            Write-Warning "Windows settings were not restored; run -Uninstall again to retry."
        }
    }
    Write-Host "Removed the agent from startup. Kept $RigHome (jobs, environments) and $ConfigDir (config)."
    Write-Host "Delete those folders too to remove everything."
    return
}

# 1. uv
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) {
    Write-Host "Installing uv..."
    powershell -ExecutionPolicy Bypass -NoProfile -Command "irm https://astral.sh/uv/install.ps1 | iex"
    $uv = Join-Path $BinDir "uv.exe"
    if (-not (Test-Path $uv)) { throw "uv did not install; see https://docs.astral.sh/uv/" }
}
Write-Host "uv: $uv"

# 2. The agent's code, at $Ref. The folder keeps its path, so its .venv stays valid.
Stop-Agent
$tmp = Join-Path $env:TEMP ("balatro-rig-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
    $zip = Join-Path $tmp "src.zip"
    Write-Host "Downloading $Repo at $Ref..."
    Invoke-WebRequest -UseBasicParsing -Uri "https://codeload.github.com/$Repo/zip/$Ref" -OutFile $zip
    Expand-Archive -Path $zip -DestinationPath $tmp
    $top = Get-ChildItem -Path $tmp -Directory | Select-Object -First 1
    New-Item -ItemType Directory -Force -Path $Src | Out-Null
    Get-ChildItem -Path $Src -Force | Where-Object { $_.Name -ne ".venv" } |
        Remove-Item -Recurse -Force
    Get-ChildItem -Path $top.FullName -Force | Move-Item -Destination $Src
} finally {
    Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
}

# 3. The agent's Python environment (no torch: jobs get their own environments).
Push-Location $Src
try {
    & $uv sync --frozen --no-dev --extra rig
    if ($LASTEXITCODE -ne 0) { throw "uv sync failed" }
} finally {
    Pop-Location
}

# 4. A `rig` command for any terminal (uv's bin folder is on PATH).
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
Set-Content -Path (Join-Path $BinDir "rig.cmd") -Encoding ASCII -Value "@`"$Python`" -m rig %*"

# 5. Windows settings (no surprise restarts), then the config the first time.
Set-WindowsSettings

if (-not (Test-Path $Config)) {
    New-Item -ItemType Directory -Force -Path $ConfigDir | Out-Null
    Copy-Item (Join-Path $Src "scripts\rig\config.example.toml") $Config
    Write-Host ""
    Write-Host "Created $Config. Fill in the [store] section (bucket and keys), save it, then run:"
    Write-Host "    rig agent doctor"
    Write-Host "and run this installer again to start the agent."
    Start-Process notepad.exe $Config
    return
}

# 6. Check, then start with Windows and now.
& $Python -m rig agent doctor
if ($LASTEXITCODE -ne 0) {
    Write-Host "Fix the problems above (config: $Config), then run this installer again."
    return
}
$shell = New-Object -ComObject WScript.Shell
$lnk = $shell.CreateShortcut($Shortcut)
$lnk.TargetPath = $PythonW
$lnk.Arguments = "-m rig agent run"
$lnk.WorkingDirectory = $Src
$lnk.Description = "Balatro rig agent (training jobs; tray icon controls it)"
$lnk.Save()
Write-Host "Added to startup: $Shortcut"
if (-not $NoStart) {
    Start-Process -FilePath $PythonW -ArgumentList "-m", "rig", "agent", "run" -WorkingDirectory $Src
    Write-Host "Agent started: look for the 'B' icon in the notification area."
}
