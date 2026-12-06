# Training rig: run jobs on the home PC

- The rig runs training jobs on a Windows PC with a GPU, queued from any other machine.
- The two machines never connect to each other; both talk only to a storage bucket.
- The PC's owner stays in charge: training pauses, freezes or stops taking work from the tray icon, and pauses by itself while a game runs.
- A paused job saves a checkpoint and later continues from it, so pausing loses at most one update.

## How a job flows

- `rig submit` records the command, the commit it runs at and any untracked input files (such as a starting checkpoint) in the bucket.
- The agent on the PC takes the next job, downloads that commit from GitHub, sets up its Python environment and runs it.
- While it runs, the agent uploads its log, its latest progress row and its output files every few minutes.
- `rig status`, `rig logs` and `rig fetch` read those back on the submitting machine.

The commit must be on GitHub, since that's where the PC gets the code. For `scripts/train_rl.py` the rig adds `--resume`, which makes the same command both start and continue a run. Its default outputs are the run folder's `latest.pt`, `log.csv` and JSON files. Jobs with the same `uv.lock` share one Python environment, so PyTorch with CUDA is installed only once.

## Controlling the PC

- **Accept new jobs** (tray checkbox): when off, the PC finishes or resumes its own job but takes nothing new from the queue.
- **Pause training**: the running job saves after its current update and exits; nothing runs until **Resume training**.
- **Freeze now**: the job's processes are suspended at once without saving; they keep their memory, including GPU memory, and **Unfreeze** continues them exactly where they were.
- **Auto-pause**: while Steam reports a running game, or a program listed in the config runs, the job pauses; it resumes two minutes after the game closes.
- **Training hours**: `[agent.schedule] hours = "09:00-20:00"` runs jobs only then. At the end the job saves and pauses, and it resumes when the hours begin. With `sleep_outside = true` the agent also puts the PC to sleep once nobody has used it for 15 minutes, and a Windows wake timer wakes it at the start time.
- **Quit**: the job saves and stops, then the agent exits; it starts again with Windows.
- **Sleep**: while the agent runs with "Accept new jobs" on, or a job runs, it keeps Windows from going to sleep (the screen still turns off). Untick "Accept new jobs", pause or quit, and the PC sleeps as usual. `keep_awake = "while_training"` in the config keeps it awake only during jobs.

The tray icon is green while training, grey when idle, amber when paused and blue when frozen. Hovering over it shows the job and its progress. The same controls work from a terminal: `rig agent pause`, `rig agent resume`, `rig agent freeze`, `rig agent accept off` and `rig agent status`. The submitting machine can ask for `rig pause`, `rig resume` and `rig cancel`, but it can never make the PC run anything while the PC is paused or not accepting work.

A job that doesn't stop within three minutes of a pause is killed. It then resumes from its last periodic checkpoint, saved every 25 updates by default. A job interrupted by a crash or reboot resumes the same way when the agent starts again.

## Setting up

- **Bucket:** create an S3-compatible bucket and an access key that can read and write it.
- **Submitting machine:** install the `rig` extra and write a config with the bucket details.
- **PC:** run the installer, fill in the same bucket details and run it again.

**Bucket.** Cloudflare R2 works well: there are no download fees, and the free tier is 10 GB. Create a bucket (for example `balatro-rig`) and an R2 API token with "Object Read & Write" on that bucket only. Note the access key ID, the secret and the account's S3 endpoint (`https://<account-id>.r2.cloudflarestorage.com`). AWS S3, Backblaze B2 and MinIO also work.

**Submitting machine** (Linux or macOS):

```bash
uv sync --extra rl --extra rig
mkdir -p ~/.config/balatro-rig
cp scripts/rig/config.example.toml ~/.config/balatro-rig/config.toml   # fill in [store]
uv run --extra rig rig status
```

**PC** (Windows 10 or 11 with a recent NVIDIA driver; neither WSL nor admin rights are needed). Download `scripts/rig/install-agent.ps1` from this repository, then run it in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File install-agent.ps1
```

The installer also stops Windows from restarting the PC by itself, so jobs aren't cut off. It turns off automatic update restarts while you're signed in, sets active hours to 8:00–2:00, and turns on wake timers. This shows a UAC prompt once, and only when something needs changing. The previous values are saved, and `-Uninstall` restores them; `-NoSystemSettings` skips this. Windows 10 Home may ignore the no-restart policy, but active hours still apply.

The first run installs uv and the agent, creates `%APPDATA%\balatro-rig\config.toml` and opens it in Notepad. Fill in the `[store]` section, then run the installer again. It checks the setup (`rig agent doctor`), adds the agent to Windows startup and starts it. Running it later updates the agent. `-Uninstall` removes it from startup but keeps the job folders and config.

## Everyday use

```bash
rig submit g_D -- python scripts/train_rl.py --name g_D --round-mode agent --deck "" \
    --num-envs 64 --num-workers 12 --vec-env async --overlap-update --num-steps 128 \
    --total-timesteps 8000000 --init-checkpoint runs/g_C_econ/latest.pt ...
rig status                 # the PC (online, what it's doing, GPU) and recent jobs
rig logs g_D -f            # follow the log; any unique part of a job id works
rig fetch g_D              # outputs into runs/g_D/ here
rig pause g_D              # or resume, or cancel
```

`--priority 5` runs a job ahead of the others. `--input PATH` sends a file the command doesn't name, and `--output GLOB` sets which files come back. A queued job can be cancelled before it starts.

## What the PC will run

- Only scripts under `scripts/` in the repositories listed in the PC's `allowed_repos`, at commits that exist on GitHub.
- Never a shell command, and never environment variables that change where code or Python comes from.
- Jobs run as the PC's user at below-normal priority, each in its own folder under `%LOCALAPPDATA%\balatro-rig\jobs`.

Anyone holding the bucket keys can queue jobs, so keep the keys private, and give the PC a key for that bucket alone.
