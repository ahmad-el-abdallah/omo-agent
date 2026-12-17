# coolpilot

**coolpilot** is the owner's separate project (`~/Documents/coolpilot`, repo `ahmad-el-abdallah/coolpilot`, public): a local control panel for the ASUS laptop (power modes, fans, GPU, battery, displays, Docker…). It is a Flask backend (Waitress, runs as **root** on `127.0.0.1:8787`) plus a React 19 / TypeScript / Vite frontend. It is **not** the omega window; if a request says "coolpilot", it means this project.

For other ways to run Omega Agent beyond the default desktop window (the headless web service), see [ARCHITECTURE.md](ARCHITECTURE.md#web-service-omarchyomega_webpy).

## The Omega Agent page

A sidebar section "Local AI" with a **Omega Agent** page (also in Ctrl+K search):

- status badges: NVIDIA driver, CUDA toolkit (`/opt/cuda/bin/nvcc`), engine built, default model present, app installed, running now (`GET http://127.0.0.1:8100/health`);
- a **Models** card: every folder of `~/omega-models` with its picker name and size, badges *default* (the window config's `model`) and *running now* (`/tmp/omega-serve-<port>.pid`, written by `omega serve` and by `omega web`, so it follows a picker switch), and **Make default** (rewrites only `model` in `~/.config/omega-agent/config.json`, to a listed folder only);
- the model choice for Set up (`install.sh --model fast|quality|both|none`, a segmented control with the differences table), "CPU only", a confirm dialog; **Set up / repair** and **Open Omega Agent**;
- the tail of `install.sh`'s log.

Backend: `backend/coolpilot/omega.py` with `GET /api/omega`, `POST /api/omega/setup` (`{variant, cpu}`, `variant` whitelisted to `none|fast|quality|both`; the old `{model: bool}` still works), `POST /api/omega/default` (`{path}`) and `POST /api/omega/open`. Because the backend is root and the installer needs a password for `pacman`, **it does not run the installer itself**: it opens `xdg-terminal-exec bash -lc <wrapper>` in the desktop user's session (`diag._as_user`) and only reads `~/.local/share/omega-agent/setup.status` and `install.log`. If the launcher dies, the status becomes `failed` instead of staying `running`.

It finds the installer at `~/omega-agent/install.sh` or `~/Documents/omega-agent/install.sh`, else downloads it from the raw GitHub URL. Page: `frontend/src/pages/Omega Agent.tsx`; tests: `backend/tests/test_omega.py` (`cd backend && uv run pytest`); docs: coolpilot's `docs/pages.md`.

## Changing it, and deploying

- `install.sh` now also has `--tor` / `--no-tor` (an optional Tor install for the Search menu). `--yes` alone does not install Tor, so coolpilot's Set up with a model (`--yes --model fast|quality|both`) behaves as before; its "no model" choice runs `--no-model` **without** `--yes` in a terminal, so that run now stops at the Tor question (Enter installs it). To keep that run silent, coolpilot's `omega.py` could add `--no-tor` (or `--tor`) to its flags: not changed here, and deploying it needs the owner's `sudo ./install.sh` in coolpilot. If `install.sh`'s location, flags (`--model` values), the status-file contract, the import folder names or the `omega-serve-<port>.pid` format change here, update `omega.py` and its tests there.
- coolpilot's installed copy is `/opt/coolpilot` (a stale snapshot until redeployed): run `sudo ./install.sh` in `~/Documents/coolpilot` (needs the owner's password; an assistant cannot do it). After frontend changes run `npm run build` (the built `frontend/dist/` is committed).
- Visual check without root: `cd backend && uv run python tests/demo_server.py` serves the UI on port 8790.
- Not verified end to end: pressing Set up in the deployed service, and "Open Omega Agent" launched from the root service.
