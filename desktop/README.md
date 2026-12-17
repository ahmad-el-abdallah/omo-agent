# Omega Agent desktop

The chat page (`ui/`, the one `omega ui` serves) in a window of its own. The
window is a Tauri v2 shell with no second frontend: it shows the same page the
browser does, served by the same `ui/server.py`. The model stays where the user
put it: the window starts and stops omega's server, it does not carry one.

<p align="center">
  <img src="../docs/media/desktop/desktop-chat.png" width="900" alt="the omega window on Windows: the chat page, a question, the reasoning folded, the answer and its speed">
</p>
<p align="center"><em>The window on Windows, its page talking to Qwen3.8-Flash-Next on a CPU-only server through an ssh tunnel.</em></p>

## What it does when it opens

1. It finds `omega`: next to the program (a release archive) or above it (this
   checkout, from `desktop/src-tauri/target/release`). `OMEGA_OMEGA` names it
   by hand.
2. It finds Python 3: `py -3`, `python`, `python3`, then the usual install
   folders on Windows (python.org, Anaconda, Miniconda). `OMEGA_PYTHON` names it
   by hand.
3. It finds the omega server:
   - one that runs already, the one `omega setup` configured or one on
     `127.0.0.1:8000`, is used as it is;
   - otherwise it runs `omega start --no-ui` (the API alone: this window shows
     the chat, so the server starts no chat UI of its own on port + 790), waits
     for the model to load and shows how long it has been loading;
   - with nothing set up it says so, with the command that sets a model up
     (`omega setup`), and a Retry button.
4. It serves the chat page with `ui/server.py` on `127.0.0.1:18790` (the next
   free port up to 18799 when another program holds it) and shows it. The port
   stays the same from one start to the next because the page keeps its
   conversations in the browser storage of its address.

Closing the window stops the page's server, and the omega server too when it
was the window that started it (`omega stop`). A server that was already
running keeps running.

Links that leave omega open in the system's browser.

## Another server

```sh
omega-desktop --backend http://127.0.0.1:8000
```

or `OMEGA_BACKEND` in the environment: the window then starts nothing and
stops nothing, and waits for that address when it does not answer yet. An ssh
tunnel to a server on another machine works the same way.

## Logs

The page's server writes to `omega-desktop-ui.log` in the system's temporary
directory. The omega server it starts writes where `omega start` always does
(`omega logs`).

## In the release archives

Every archive carries the program next to `omega`: `omega-desktop.exe` on
Windows, `omega-desktop` on Linux and macOS. Windows has the WebView2 runtime
it needs (part of Windows 10 and 11); Linux needs WebKitGTK 4.1
(`libwebkit2gtk-4.1-0` on Debian and Ubuntu).

## Build

```sh
cd desktop/src-tauri
cargo build --release
```

The program lands in `desktop/src-tauri/target/release/`; run from there, it
finds `c/omega` and `ui/server.py` of this checkout. On Linux the build needs
`libwebkit2gtk-4.1-dev`.

## Validation

```sh
cargo fmt --manifest-path src-tauri/Cargo.toml --check
cargo clippy --manifest-path src-tauri/Cargo.toml -- -D warnings
```
