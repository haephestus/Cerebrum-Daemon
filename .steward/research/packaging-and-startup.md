# Packaging & startup (local cross-platform)

Status: notes only (ship phase not started). See [[plan/ship]].

## Goal / constraint
- Daemon must run continuously from OS startup until the user stops it (rules out Flutter-managed sidecar as the core lifecycle).
- Local + cross-platform target means per-OS packaging + per-OS supervisor; there is no single portable service manager.
- The Flutter app can be bundled in one installer, but runtime must remain two processes (daemon owns state/workers; client talks over HTTP). One process defeats the daemon model.

## What this repo actually runs today
- Entrypoint: `src/cerebrum_inator.py` -> uvicorn `0.0.0.0:8000`, prints local `X-Daemon-Key` on startup.
- Imports require `src` on `PYTHONPATH` (`from database...` / `from features...`). `src/.envrc` exports `PYTHONPATH=$PWD` (root) which does NOT match the import layout; use `PYTHONPATH=src` or run from `src/`.
- State: platformdirs user dirs (`~/.local/share/cerebrum`, config, cache). Key: `<config>/daemon_api_key.txt`.
- Deps: `src/requirements.txt` only (no pyproject). Local Ollama required for AI path.

## Cross-platform blockers (real, in code now)
- `uvloop==0.21.0` in requirements: not supported on Windows (install fails).
- `get_or_create_daemon_key()` uses `chmod(0o600)` (Unix semantics) (`src/features/user/auth/daemon_auth_inator.py`).
- Native deps: `ocrmypdf` (needs tesseract+ghostscript), `faiss-cpu`, `onnxruntime`, `pillow` — per-OS packaging burden.
- Ollama is a separate per-OS runtime dependency.
- Binds `0.0.0.0` hardcoded (`src/cerebrum_inator.py`) — wider than a local-only daemon needs.
- No Windows/macOS runtime evidence.

## Recommended packaging (per OS) — startup-on-boot, user stops it

### Common shape
- Package as an embedded Python runtime (python-build-standalone) + pinned venv/wheels + small launcher script. PyInstaller is second choice. Nuitka is highest risk here (dynamic imports + native/heavy deps: faiss/onnxruntime/ocrmypdf/torch stack) and solves packaging, not supervision.
- Default bind should be `127.0.0.1` for local-only (currently hardcoded `0.0.0.0` — config gap).
- Run as the LOGGED-IN USER (state/keys live in user profile via platformdirs).

### Linux (systemd) — preferred when present
- User service: `~/.config/systemd/user/cerebrum-daemon.service`, `WantedBy=default.target`, `Restart=on-failure`.
- Install: place service + enable `systemctl --user daemon-reload && systemctl --user enable --now cerebrum-daemon`.
- This machine (NixOS): venv python is a nix-store symlink (GC-root caveat, same as steward). Use absolute ExecStart to venv python, set `WorkingDirectory` to `.../src` (or set `PYTHONPATH`). See deployed unit on this PC.
- No-systemd distros (OpenRC/runit/s6/dinit): different unit formats; no single portable answer. Fallback = XDG autostart desktop entry (weaker, session-only).

### macOS (launchd LaunchAgent)
- `~/Library/LaunchAgents/com.cerebrum.daemon.plist`.
- Keys: `Label`, `ProgramArguments` (absolute python/launcher), `WorkingDirectory`, `RunAtLoad`=true, `KeepAlive` (or `KeepAlive.SuccessfulExit=false`) for crash-restart, `StandardOutPath`/`StandardErrorPath` under `~/Library/Logs/` or app support.
- Load: `launchctl bootstrap gui/$UID ~/Library/LaunchAgents/com.cerebrum.daemon.plist` (or legacy `launchctl load -w`). Stop: `launchctl bootout gui/$UID/<label>`.
- Runs in user session at login (matches per-user platformdirs state). For pre-login service use LaunchDaemon, but that conflicts with per-user state/key layout — avoid unless storage is reworked.

### Windows (startup + continuous, per-user)
- Best fit for per-user daemon: **Scheduled Task** (At log on, run whether or not logged on as needed / or "At log on" for the user), action = launcher/binary, "Restart on failure" settings configured; or a Startup-folder/Run-key entry (weaker, no supervision).
- Service wrapper (WinSW/NSSM) is an option if you need a true Windows Service, BUT run it as the USER (not LocalSystem) because config/keys/DB live in the user profile; otherwise platformdirs paths diverge.
- Packaging: ship embedded Python + wheels, or PyInstaller-built exe. Must resolve uvloop (drop/gate on Windows) and native deps (tesseract/ghostscript installers/bundles for ocrmypdf). No chmod-600 reliance.
- Stop/start: Task Scheduler UI or `schtasks /End /Run`; service wrapper gives `sc stop/start`.

## Cloud note (not this target now)
- Cloud is a different target: stateful node (Docker Compose web+worker + persistent volume) > serverless, because state is local FS/SQLite/FAISS and workers drain DB-backed queues.
- Resolved (this change): workers now run in all modes by default (embedded in the API process). For a split web/worker deploy, run `PYTHONPATH=src python -m features.worker` (drains grading + engram-generation DB queues) and set `CEREBRUM_EMBEDDED_WORKERS=0` on the web process to avoid double-processing. The file-processing queue remains web-process-only because it is an in-memory queue fed by upload routes.
- Still unresolved for cloud: host/port now env-driven (`CEREBRUM_HOST`/`CEREBRUM_PORT`, default `0.0.0.0:8742`), but state is still local FS/SQLite/FAISS (no durable-volume/external-storage story) and `.steward/plan/ship.md` still blocks cloud deploy before hardening + storage/worker deployment design.
