# Architecture

How the pieces fit together: the engine, the gateway, the page server, Omega Code, and the two ways to run them (desktop window or web service).

## Components

```
┌──────────────────────────────────────────────────────────────────┐
│  c/omega web  (Python launcher)                                    │
│                                                                   │
│  c/qwen38, c/qwen36 …   ── C/CUDA engine, holds the model         │
│           ▲                                                       │
│           │ local HTTP                                            │
│  c/openai_server.py     ── OpenAI-compatible gateway (/v1, /health)│
│           ▲                                                       │
│  ui/server.py           ── chat page, Models page, Omega Code   │
│           ▲                 (stdlib only, 127.0.0.1:8890)          │
└───────────┼──────────────────────────────────────────────────────┘
            │
   ┌────────┴─────────┐
   │                  │
omarchy/omega_agent.py   omarchy/omega_web.py
GTK3 + WebKit window     headless page on 127.0.0.1:8090
(starts/stops the        (same page in a browser; never takes
 service with it)         over an engine it did not start)
```

- **Engine** (`c/`): the C/CUDA engine. MoE models keep hot experts in VRAM, warm ones in RAM, cold ones on SSD.
- **Gateway** (`c/openai_server.py`): OpenAI-compatible API, plus the UI's own routes (models, health, proxy).
- **Page server** (`ui/server.py`): the chat UI, Models page and the `/agent/*` routes for Omega Code. Standard library only.
- **Omega Code** (`ui/agent/`): a server-side tool loop; the page is a viewer and approver (see [AGENT.md](AGENT.md)).
- **Window / web service** (`omarchy/`): thin front ends that own the process lifecycle.

## Ports

| Port | Default | What |
|---|---|---|
| API | **8100** | gateway (`/health`, `/v1/chat/completions`, `/models/*`) |
| Page | **8890** | `ui/server.py`, used by the desktop window |
| Web | **8090** | `omega-web`'s page (it proxies to the API) |

Port 8000 is deliberately avoided: something else on the reference machine already uses it.

## Desktop window (`omarchy/omega_agent.py`)

A GTK3 + WebKit2 (4.1) window around `ui/server.py`. `omarchy/omega-agent` is a launcher; the installer copies both to `~/.local/share/omega-agent/` and `~/.local/bin/`. The Tauri project in `desktop/` is not used.

**Lifecycle**

1. If `/health` already answers on the API port, **attach** (do not stop the engine on close).
2. Otherwise start `c/omega web --model M --vram V --ctx C --ram R --port P --ui-port U --no-browser` in its own session (`start_new_session=True`, `PR_SET_PDEATHSIG`), logging to `~/.local/share/omega-agent/server.log`. Free ports are chosen if the configured ones are taken.
3. Show a "loading the model" page while `/health` returns 503 (about 5–10 s), then load `http://127.0.0.1:<ui_port>/`.
4. On close (window, SIGINT, SIGTERM): `omega stop --port P`, then `killpg` as a fallback. Measured ~3.6 s; engine, ports and pidfile all gone.
5. If `omega` or `model` is missing: a **welcome page** with Fast / Quality model cards; a card (or **Repair install…** in the menu) runs `setup_cmd` in a terminal (`xdg-terminal-exec`, with `--model fast|quality` as `$@`) and polls `setup.status` (`running` / `ok` / `failed`).

**Header and pages (Dec 2026).** The header bar has a status chip on the left (Starting / Loading the model / Ready · model / Engine stopped…, refreshed every 3 s) and a menu on the right: Restart engine (only for an engine this window started), Open in browser, Show log, Open data folder, Repair install…, About. The window's own pages (`render_page`: starting, loading, errors, welcome) are self-contained HTML; their buttons are `omega:<action>` links caught by the WebView's `decide-policy` and run by `App.do_action`. The loading page ticks through four steps (`STAGES`) read from markers in the engine log (`server.log`), so a changed log line only means a step is not ticked. The icon is `assets/omega-icon.svg`, installed to `~/.local/share/icons/hicolor/scalable/apps/omega.svg` by `install.sh`.

**Page recovery.** Attaching to a running engine used to load the page without checking that `ui/server.py` was up. `poll()` now checks the page too and starts `ui/server.py` itself as a child (up to 5 tries); a failed page load triggers the same repair. Tested with GTK stubbed (`ui/tests/test_app_recover.py`).

**Things that matter**

- Run with **`/usr/bin/python3`**: the mise Python cannot import `gi`.
- `WEBKIT_DISABLE_DMABUF_RENDERER=1` is set; without it WebKit fails on this Wayland setup.
- Chats and settings live in WebKit storage under `~/.local/share/omega-agent/webdata` (persistent).
- After updating the repo, copy `omarchy/omega_agent.py` to `~/.local/share/omega-agent/` (the window runs that copy).

## Web service (`omarchy/omega_web.py`)

`omega-web` serves the same page on **http://127.0.0.1:8090** with no window and no GTK: for servers, cloud machines and containers.

| Command | Does |
|---|---|
| `start [--port 8090] [--no-wait]` | background; waits for the page; prints `READY http://127.0.0.1:8090` |
| `run` | foreground (systemd / container) |
| `stop` | stops what it started |
| `status` | running?, address, engine state, model, log path |
| `logs [-n 50]` | tail of `~/.local/share/omega-agent/web.log` |

**Behaviour**

- Same settings as the window (`~/.config/omega-agent/config.json`); `web_port` (8090) is optional.
- If 8090 is taken it refuses (you asked for that address). A busy API port that is not an engine is skipped to the next free one.
- **An engine that already runs is used, not taken over**: it starts only the page in front of it, and `stop` stops only that. An engine it started itself is stopped with `omega stop --port`.
- **Local only**: every address is `127.0.0.1`; there is no listen-elsewhere option (the agent can run commands). For a remote machine use an SSH tunnel with the same port on both ends: `ssh -L 8090:127.0.0.1:8090 user@host`.
- Not set up: says exactly what is missing and exits 3.

**systemd.** `--service` installs and enables `~/.config/systemd/user/omega-web.service` (`ExecStart=omega-web run`). On a server, `loginctl enable-linger $USER` keeps it running after logout.

## Per-model engine settings (`ui/model_profiles.py`)

Settings tuned for one model can crash the next. The config can hold per-model overrides:

```json
"models": {
  "/home/you/omega-models/qwen3-coder-30b": {
    "vram": 7, "ctx": 8192, "ram": 8,
    "env": { "OMEGA_CUDA_CHAIN_POOL_GB": "1.0" }
  }
}
```

The settings file is `~/.config/omega-agent/config.json`; `OMEGA_CONFIG` (or the older `OMEGA_APP_CONFIG`) points the window, `omega-web`, the page server and `model_profiles` at another one. `model_profiles.apply()` rewrites `--vram/--ctx/--ram` and the environment for the model being started: its own profile, else the defaults. Used by `ui/models.py` `switch_model` and `omarchy/omega_agent.py` `start_service`. Paths are compared by real location. A profile may also hold `"name"`: the display name the user gave the model on the Models page (pencil next to the name; an empty name restores the original). It never renames the folder, so paths and ids stay valid. The context window chosen on the Models page is saved the same way (`model_profiles.set_ctx`). The trash button deletes the model's folder, omega's own `gguf/<name>` copy of the weights and this entry (`/models/delete`); GGUF files elsewhere, or ones another installed model still points at, stay on the disk.

## Where the page and engine launcher are customised

Everything for the window, web service and agent is **new files** (`omarchy/`, `ui/agent/`, `ui/agent.js`, `ui/agent.css`, `ui/model_profiles.py`, `ui/tor.py`, `ui/onion.py`, `ui/webmodes.py`, `install.sh`), plus edits to these files:

- `ui/models.py`: survive repeated model switches; apply per-model profiles; save/read the chosen context window; show and save a custom display name (`/models/rename`); delete a model (`/models/delete`); an empty search box returns no GGUFs instead of every popular repository.
- `ui/server.py`: agent routes/static files.
- `ui/index.html`: stylesheet link, rail button, agent section, script tag, and the chat's model menus can switch to another installed model (`switchModel`, same `/models/use` as the Models page).
- `ui/agent/tools.py`: secret filter also strips names ending in `TOKEN`.


## Repo map

```
c/                     engine + launcher (omega, openai_server.py, qwen36.c, qwen38.c, …)
ui/                    chat UI (server.py, index.html, models.py) + the agent
  agent/               Omega Code server side (see AGENT.md)
  agent.js, agent.css  Omega Code page
  theme.css            colour tokens + glass layer (see docs/THEME.md)
  model_profiles.py    per-model engine flags
  tests/               unit, browser and real-model tests
omarchy/               GTK window, web service, launchers, systemd unit
install.sh             one-command installer (pacman/apt; app/web/both)
docs/                  documentation
desktop/, docker/, site/, tests/
```

## Tests that cover this

- `ui/tests/test_app_recover.py`: the window starts the page when it is down.
- `ui/tests/test_omega_web.py`: web service lifecycle and attaching to a running engine.
- `ui/tests/test_installer.py`: installer syntax, options, package lists, root without sudo.
