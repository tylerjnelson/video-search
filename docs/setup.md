# Setup

## Requirements
- Windows 11 with WSL2 and a Linux distribution (the engine runs in WSL; the page is used from the Windows browser). Plain Linux also works for the engine, but the Windows integration (opening files, shortcuts, autostart) needs WSL2.
- An NVIDIA GPU with a recent driver (CUDA in WSL) and a budget of about 16 GB of VRAM. The models run one at a time; no separate CUDA toolkit is needed.
- Python 3.12, [uv](https://docs.astral.sh/uv/) and FFmpeg (installed in WSL, for example from the distribution's package manager).
- Optional: VLC on Windows, used for "Open at time".

## Steps
1. Clone the repository inside WSL (on the Linux filesystem, not under `/mnt/c`).
2. `uv sync` creates `.venv` with Python 3.12 and the pinned CUDA 12 build of PyTorch.
3. Copy `config.example.toml` to `config.toml` (git-ignored) and edit it. Set `[folders] inbox` and `library` to folders on the Windows drive as seen from WSL (for example `/mnt/c/Users/<you>/Videos/inbox`). The data folder (database, thumbnails, logs) defaults to `./data`. Other sections hold the service port, the search cutoff, duplicate and grouping settings, and the VLC path; the defaults are documented in the file.
4. `uv run videosearch init` creates the folders and the database. (Or activate `.venv` and run `videosearch ...` directly; the examples below assume that.)

The command-line option `-c CONFIG` (before the subcommand) selects another config file; otherwise `$VIDEOSEARCH_CONFIG`, then `./config.toml` is used.

Models download on first use: about 10 GB in total (embedding model, small captioner, speech model and the sound tagger), plus about 18 GB for the tagger and the larger vision-language model (which writes the captions and the names; it is downloaded in full and quantised to 4-bit on load), plus about 3 GB for the full-size Whisper model (the main speech model, also used for translation); the turbo speech model, the second one, is part of the 10 GB. OCR models are small ONNX files fetched when first needed; per-script models (Cyrillic, Arabic, Korean, ...) download only when a video needs them.

## Start the service from Windows (optional)

**Start shortcut.** `videosearch shortcut [--out DIR] [--start-menu] [--desktop] [--distro NAME] [--project DIR]` generates a Windows `.bat` from the current environment and prints where it wrote it. By default it goes into the data folder; `--start-menu` and `--desktop` also write `Video search.bat` into those Windows folders so you can double-click or pin it. The `.bat` opens the page if the service already answers; otherwise it starts the service in a minimised console window (closing that window stops the service and lets WSL shut down), waits up to 60 seconds, and opens the page. It needs `curl.exe`, which ships with Windows 10 and 11. Generated files hold machine-specific values and are never committed. To edit one by hand, copy `scripts/windows/videosearch-start.example.bat` and fill in `<distro>`, `<project>` and `<config>`.

**Autostart.** Starts the web service when Windows starts, with nothing to click. WSL does not boot by itself, and systemd services do not keep a WSL instance alive, so there are two parts.

`videosearch autostart install [--config PATH] [--wsl-at-login]`
- Always: writes a systemd user unit (`~/.config/systemd/user/videosearch.service`, running `videosearch serve` with `Restart=on-failure`), enables it, and turns on user lingering (`loginctl enable-linger`) so it starts when WSL boots without a login session. If lingering is refused the command stops and tells you what to run.
- With `--wsl-at-login`: creates the Startup shortcut "Start WSL" (target `conhost.exe`, arguments `--headless wsl.exe -d "<distro>" --exec sleep infinity`; no window, no admin rights) and starts it once, so you need not log out. It is generic (not specific to this project) and is only created if no Startup shortcut keeping the distro running exists. **To make it by hand instead:** press Win+R, run `shell:startup`, choose New > Shortcut, paste `conhost.exe --headless wsl.exe -d <distro> --exec sleep infinity` (use your distribution's name), and name it "Start WSL".

Only the web service starts: no ingest and no model is loaded until the first search, so that first search loads the 4 GB query model from disk and can take from 20 seconds to about 2 minutes on a slow disk. After 15 idle minutes the model leaves the GPU but stays in system memory, so later searches are ready in a second or two; after an ingest it is loaded again in the background. Other commands: `videosearch autostart status` (unit, lingering, service, Startup shortcut and keep-alive), `videosearch autostart remove` (removes the unit; lingering and the shortcut stay, and its path is printed) and `remove --include-wsl-startup` (also stops the keep-alive and deletes the shortcut this command created). Service logs: `journalctl --user -u videosearch`. With autostart, a browser bookmark or the installed app is enough to open the page.

## Contributors
This is a public repository: secrets and personal or machine-specific details are never committed.
1. Install [gitleaks](https://github.com/gitleaks/gitleaks#installing).
2. Enable the pre-commit hook: `git config core.hooksPath scripts/hooks`. It also requires `user.email` to be your GitHub noreply address.
3. Optional: copy `.gitleaks.local.example.toml` to `.gitleaks.local.toml` and list your own usernames, hostnames and similar strings. The hook then blocks them too.
4. Run the tests with `uv run pytest -q`.
