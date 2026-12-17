# CLAUDE.md

Read this first in a new session. It is short on purpose: details live in the docs under `docs/`.

## What this repo is

**Omo Agent**: a dependency-light local LLM engine in C with a Python launcher (`c/omega`), plus an Omarchy/Arch installer, a desktop window, a web service and a coding agent (Omo Code). The owner is `ahmad-el-abdallah`.

- `origin` = https://github.com/ahmad-el-abdallah/omo-agent (public, branch `main`)
- The attribution the Apache-2.0 licence requires lives in `NOTICE` and `THIRD_PARTY_NOTICES.md`: never remove or reword it.
- Rename history: colibri -> Omega Agent -> **Omo Agent** (all in Dec 2026). `omarchy/migrate_legacy.py` moves an older install's data through both steps. The engine keeps its names (`c/omega`, `OMEGA_*`, `.omega` model folders).

## What is where

| Path | What |
|---|---|
| `install.sh` | One-command setup on Arch/Omarchy or Debian/Ubuntu: packages, NVIDIA/CUDA check, build, optional model, app install. Idempotent. |
| `omarchy/omo_agent.py`, `omarchy/omo-agent` | GTK3 + WebKit window: starts `omega web`, shows the chat, **stops the service when closed**, repairs the page if a switch ends it. |
| `omarchy/omo_web.py`, `omarchy/omo-web` | `omo-web`: same page on `127.0.0.1:8090`, headless, for servers/containers; uses a running engine without stopping it; optional systemd unit. |
| `ui/agent/`, `ui/agent.js`, `ui/agent.css` | **Omo Code**, the coding agent: a server-side tool loop with Plan/Build/Auto modes, approvals, sandbox, Undo, saved sessions, skills (always-on / on-request), `.omega/PROJECT.md` notes, compaction, Think/effort, online search, slow-model mode. |
| `ui/tor.py`, `ui/onion.py`, `ui/webmodes.py` | **Search modes** Web / Onion / Both: Tor detection + a stdlib SOCKS5 client, four onion search engines (Ahmia, OnionLand, Torch, Tor66) and onion pages, and the one place that decides which network a call may use. Used by Omo Code's Search control and the chat's `+` menu; `install.sh --tor` installs Tor. See [docs/AGENT.md](docs/AGENT.md#search-modes-web-onion-both). |
| `docs/` | Project docs (below) + engine docs. |

## Documentation index

| File | Contents |
|---|---|
| [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md) | what Omo Agent is, quick start, model/context choices, feature list |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | requirements, install/run/update/uninstall, build and test commands, installer testing, reference machine and speed levers |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | components and data flow, ports, window lifecycle, web service, per-model settings, repo map |
| [docs/AGENT.md](docs/AGENT.md) | Omo Code reference: architecture, all tools, permissions matrix, hard-deny list, always-allow, sandbox, tool-call parsing, compaction, skills, notes, sessions, route hardening, tests |
| [docs/THEME.md](docs/THEME.md) | Glassy Dark theme: `ui/theme.css` tokens, glass rules, WebKit limits |
| [docs/COOLPILOT.md](docs/COOLPILOT.md) | coolpilot integration |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | problems that each cost real time once, testing traps, WebKit vs Chromium |

Engine docs (`docs/SETTINGS.md`, `docs/ENVIRONMENT.md`, `docs/FORMATS.md`, `docs/qwen36.md`, …) stay where tests and code expect them.

## The machine this runs on

ASUS TUF Gaming A15, Omarchy (Arch) + Hyprland on Wayland, **RTX 4060 Laptop 8 GB**, 16 GB RAM (about 14 usable), CUDA 13.4 at `/opt/cuda`, system Python 3.14. Models (Qwen4-35B-A3B Uncensored, MoE): **IQ2_XS, the default** (`~/omo-models/qwen4-uncensored-iq2xs.omega`, **30–32 tok/s**) and IQ3_S (`~/omo-models/qwen4-uncensored.omega`, 11–12 tok/s). GGUFs are in `~/models/`; their 11.5 GB second shard is one hardlinked file. Never force `Q38_MTP=1`. Context window (8k/16k/32k/64k) is per model, chosen on the Models page; 32k costs about 29% of decode speed, 64k about 50%. Details: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#reference-machine-and-performance).

## Repo map

- `c/` engine and launcher: `omega`, `openai_server.py` (gateway), `setup_flow.py`, `Makefile`, engines `qwen36.c` / `qwen38.c` / `omega_glm.c` (GLM), `backend_cuda.cu`, `tests/`.
- `ui/` chat UI (`server.py`, `index.html`, `models.py`, stdlib only) + the agent; `desktop/` is a Tauri shell (unused).
- `omarchy/` window and web service; `install.sh`.
- `docs/` documentation; `site/`, `docker/`, `assets/` (icon, logo, social preview), `tests/` are minor.

## Everyday commands

Run from the repo root; on Arch with CUDA, `export CUDA_HOME=/opt/cuda PATH=/opt/cuda/bin:$PATH` first.

```sh
make -C c qwen38 qwen36 ARCH=native CUDA=1 CUDA_HOME=/opt/cuda CUDA_ARCH=native   # build (GLM: target `omega_glm`)
c/omega import <first-shard>.gguf --out ~/omo-models/<name>.omega            # GGUF -> model dir (links, no copy)
c/omega plan --model <dir> --vram 8 --ctx 16384                                    # VRAM/RAM/SSD split
c/omega web  --model <dir> --vram 8 --ctx 16384 --ram 9 --port 8100 --ui-port 8890 --no-browser
c/omega stop --port 8100                      # stop defaults to 8000: always pass --port
c/omega tune --model <dir>                    # measure; last run kept the defaults
omo-agent                                  # the window (also in the Omarchy menu): starts and stops everything
make -C c test                               # engine suite (see CONTRIBUTING.md for oracle checks)
```

Settings: `~/.config/omo-agent/config.json` (override: `OMEGA_CONFIG`; `model`, `vram` 8, `ctx` 16384, `ram` 9, ports 8100/8890, env `OMEGA_CUDA_CHAIN_POOL_GB=1.5`; `models` holds per-model overrides). Tests: `python3 -m unittest discover -s ui/tests` (also `ui/tests/real_tasks.py` against the live model; run with `OMEGA_AGENT_STATE=<scratch>`).

## Working agreements (the owner's preferences)

- **Ask before anything outward-facing or destructive**: pushing, creating or renaming repos, force pushes, deleting folders, `sudo`. Push to `origin` only when asked.
- **Commit identity** is the repo-local GitHub noreply email, never the personal Gmail. End commit messages with the attribution line the harness gives.
- Use the **advisor tool after every task**, before reporting done. Plan mode for bigger changes.
- Keep answers short and honest: say what was verified and what was not. Prefer fixing root causes over workarounds.
- New notes go in `docs/`. Keep this file under 200 lines.

## Gotchas that cost time (full list: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md))

- Port **8000 is already used** on this machine; we use 8100 (API) and 8890 (UI), 8090 for `omo-web`.
- Dense models (e.g. Qwen3.8-27B) cannot stream experts from SSD: only MoE models benefit from omega's tiering.
- Use `/usr/bin/python3` for GTK/WebKit: the mise Python cannot import `gi`.
- Never test with `pgrep -f "<script name>"` inside a shell whose own command line contains it: it matches itself.
- The assistant scratch directory (a tmpfs under `/tmp`) has about 7 GB free: do not build a model there.
- Closing the window runs `omega stop --port 8100`; `omo-web` never stops an engine it did not start.

## Related projects

- **coolpilot** (`~/Documents/coolpilot`, repo `ahmad-el-abdallah/coolpilot`): the owner's laptop control panel (Flask + React). Its **Omo Agent page** opens `install.sh` in a terminal, lists models, sets the default and shows status. Details: [docs/COOLPILOT.md](docs/COOLPILOT.md).
