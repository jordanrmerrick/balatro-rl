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

Running it again updates the agent: a running job saves and stops first, then
resumes when the new agent starts.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File install-agent.ps1
.EXAMPLE
powershell -ExecutionPolicy Bypass -File install-agent.ps1 -Ref some-branch
.EXAMPLE
powershell -ExecutionPolicy Bypass -File install-agent.ps1 -Uninstall
#>
param(
    [string]$Repo = "jordanrmerrick/balatro-rl",
    [string]$Ref = "main",
    [switch]$Uninstall,
    [switch]$NoStart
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

# 5. Config, the first time.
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
