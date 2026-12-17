<p align="center">
  <img src="assets/omega-logo.svg" width="460" alt="Omega Agent — tiny engine, immense model">
</p>

<h3 align="center">A local-first AI engine and coding assistant for ordinary hardware.</h3>

<p align="center">
  Run a 35B-parameter mixture-of-experts model on an 8 GB laptop GPU.<br>
  Then chat with it, search with it, and let Omega Code read, edit and run your project — with the model on your machine.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/ahmad-el-abdallah/omega-agent?color=2ea043" alt="License: Apache-2.0"></a>
  <a href="https://github.com/ahmad-el-abdallah/omega-agent"><img src="https://img.shields.io/github/languages/top/ahmad-el-abdallah/omega-agent?color=00599c" alt="Top language"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/platform-Linux%20%C2%B7%20Arch%20%7C%20Debian-5b5b5b" alt="Linux: Arch and Debian">
  <img src="https://img.shields.io/badge/engine-C%20%2F%20CUDA%20%2F%20HIP-00599c" alt="Engine: C, CUDA and HIP">
</p>

<p align="center"><sub><b>omega v2.4.0</b> · Apache-2.0</sub></p>

<p align="center">
  <a href="#installation">Install</a> ·
  <a href="#features">Features</a> ·
  <a href="#search-modes-web-onion-both">Search</a> ·
  <a href="#how-it-fits-together">Architecture</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#testing">Testing</a> ·
  <a href="#documentation">Docs</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

<p align="center">
  <img src="docs/images/readme/chat.png" width="900" alt="Omega Agent chat: a locally generated answer from Qwen4-35B, with prompt-processing and generation speed">
</p>
<p align="center"><sub>Qwen4-35B-A3B (IQ2_XS), running locally on the reference laptop.</sub></p>

**Omega Agent** runs large open models on the computer you already have. A mixture-of-experts model uses only a fraction of its weights for each token, so the engine keeps the hottest experts in GPU memory, the next in system RAM, and reads the rest from the SSD. That is how a 35B-parameter model with about 3B active parameters runs on an 8 GB laptop GPU — and why the same trick does not help dense models.

Around that engine, Omega Agent provides the pieces that make it a usable local assistant: a one-command installer, a GTK desktop window, a headless web service, a full chat page, **Omega Code** (a coding agent with approvals, Undo and a sandbox), optional private search over **Tor**, and model and context management.

There is no hosted model behind it: inference runs through the engine on the machine you installed it on.

## Why Omega Agent

- **A big model on a small card.** The default 35B model keeps about 3B parameters active per token. The engine holds the hot experts in VRAM, the warm ones in RAM, and streams the rest from the SSD.
- **An agent, not just a chat box.** Omega Code reads and searches files, edits them, runs commands, shows every change as a card, and gives you **Undo** for every edit.
- **Desktop or browser.** Use the GTK window on your machine, or `omega-web` on a headless server and reach it through an SSH tunnel.
- **Local by default.** The page and the agent bind to loopback only. Prompts and files stay on your machine unless you turn on online search.
- **Search you control.** Off by default. Turn it on for the ordinary web, for hidden `.onion` sites through Tor, or for both, and the model is told which it may use.

## Quick start

```sh
curl -fsSL https://raw.githubusercontent.com/ahmad-el-abdallah/omega-agent/main/install.sh | bash
```

The installer asks which model to download and whether to install Tor (for the Onion search mode; the default is yes), checks the NVIDIA driver and CUDA, builds the engine, verifies the model against pinned SHA-256 values, and adds **Omega Agent** to your application menu. It is safe to run again: it only does what is still missing.

| | Desktop app | Web service |
|---|---|---|
| Start | the **Omega Agent** menu entry, or `omega-agent` | `omega-web start` |
| Open it | its own window | **http://127.0.0.1:8090** |
| Needs | a desktop session (GTK + WebKit) | nothing graphical — a server or container is fine |
| Stop | close the window (the engine stops) | `omega-web stop` |
| Install with | `install.sh --mode app` | `install.sh --mode web` (or `--mode both`) |

The first run takes about **10–15 minutes**: build, then a **24 GB** (Fast) or **31 GB** (Quality) download. Step-by-step instructions, every path the installer writes, and the uninstall commands are in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Features

### Local inference, three tiers

A mixture-of-experts layer has many small "experts" and uses only a few of them for each token. Omega Agent exploits that: the experts used most stay on the GPU, the next ones in RAM, and the cold ones are read from the SSD when they are needed. The dense "trunk" of the model stays in memory.

This is tiering, not a smaller model. The full 35B weights are on disk; the engine chooses where each expert lives. It only helps **MoE** models — a dense model reads every weight for every token, which is why the dense Qwen3.8-27B was dropped on this hardware.

<details>
<summary><b>Model families supported by the engine</b></summary>

Omega Agent uses one of them (Qwen4-35B-A3B). The engine runs thirteen model families today: ten for language models, **GLM-5.2/5.3** (which also runs **Mistral-Large-4**), **GLM-5.3-Flash**, **Inkling**, **Kimi K3** (and K3.1 Pro), **DeepSeek V4 Flash**, **DeepSeek V4.1 Flash**, **MiMo-V2.6 Flash** (and Pro), **Qwen3.8-Flash-Next** (which also runs **Qwen4-35B-A3B**), **Qwen3.6** (which also runs Qwen3-Coder, the dense Qwen3.8-27B, **Flint**, **Muse Spark Open** and **LFM3-VL**) and **OLMoE**; one that draws pictures, **Qwen-Image-2.1**; and two that answer decisions, **Laya** and **GLiNER2.5-Decide**, with a third decision model, **Clef**, on the Qwen3.6 engine. The documents under `docs/` describe them, the GPUs, the benchmarks and the APIs. The page runs language models; it has no image-generation screen, and the picture-drawing and decision models stay engine-only.

</details>

### The chat page

The first item in the left rail is a complete chat page, served by `ui/server.py` in the window and in the browser.

| | |
|---|---|
| **Conversations** | a sidebar list with search, a new-chat button, and **export** of any conversation as Markdown or JSON |
| **Attachments** | documents (PDF, Word, text and about thirty code and text types; a scanned PDF page goes to the model as a picture) and images, for models that read pictures. The bundled model is text-only |
| **Controls** | **Reasoning** on/off, temperature, **top-p**, an output-token limit, and KV slots (a context kept per conversation slot) |
| **Live numbers** | in the top bar: tokens used, the **context meter** (amber from 60%, red from 85% of the window), prompt speed and generation speed |
| **Answers** | rendered Markdown with code blocks and a Copy button; an HTML answer opens in a sandboxed preview panel |
| **Settings** | language (Italian, English, German, Brazilian Portuguese, Indonesian, Simplified and Traditional Chinese), theme, the engine address and API key |
| **Web search** | off by default; the `+` menu has the same **Web / Onion / Both** choice as Omega Code ([below](#search-modes-web-onion-both)) |

Two more pages show what the engine is doing:

- **Monitor** — live speed, CPU and RAM, a context gauge and recent turns, plus a **Profiling** tab with time per phase and per-turn charts.
- **Expert map** — a live view of which experts are in VRAM, RAM or on disk while the model writes (also a side panel in the chat).

### Omega Code

<p align="center">
  <img src="docs/images/omega-code.png" width="820" alt="Omega Code: a Plan answer, a Build request, and an edit waiting for approval">
</p>
<p align="center"><sub>Omega Code: a Plan answer, then a Build request, with the edit waiting for approval (a staged demo with a scripted model).</sub></p>

Omega Code is the second item in the left rail. Choose a project folder (type it, or **Browse**: a folder list, never file contents) and ask for a task. The agent reads files, searches the folder, edits or creates files, runs commands, and shows each step as a card. It runs **on the UI server, not in the page**, so reloading the page never kills a run.

| Mode | Color | What it may do |
|---|---|---|
| **Plan** | blue | read, search and run read-only commands; answer with a plan. **Build this plan** carries it out |
| **Build** | teal | ask before every edit and every command (the Edits dropdown can relax this for edits) |
| **Auto** (default) | amber | work inside the folder without asking; still ask for risky commands, anything outside the folder, secrets, broad deletes, and running a file it just wrote |

| Tool | What it does |
|---|---|
| `read_file`, `grep`, `glob` | read and search the folder; searches run in a separate process with a deadline and never read keys or `.env` files |
| `edit_file`, `write_file` | change or create files; every change has an **Undo** |
| `delete_path` | delete into a trash that Undo can restore; never follows a symlink; never the folder itself or anything above it |
| `bash` | run a command in its own process group, with a timeout, an output cap, and an environment without your secrets |
| `web_search`, `web_fetch` | online search and page reading (off by default, budgeted per run); the Search control picks Web, Onion or Both |
| `save_skill`, `use_skill` | the model's side of skills and project memory |

<p align="center">
  <img src="docs/images/toolbar.png" width="700" alt="The Omega Code toolbar: modes, Think with its effort, the Search menu with Web, Onion and Both, and the Edits dropdown">
</p>

The toolbar next to the box holds the controls:

- **Think** with a real effort setting (Low, High, Max) that is really sent to the model; the menu shows the writing speed measured on your machine.
- **Search**: Off / Web / Onion / Both, with Tor's state and an **Install Tor** button when it is missing.
- **Edits** dropdown: **Manual approve**, **Only outside the workspace**, or **Always approve**. "Always approve" is your blanket yes for ordinary work: edits, ordinary commands, web access and reads outside the folder then run without a card, and commands run without the sandbox. It still asks for anything that deletes, dangerous commands, secrets, `.git`, a call that may be quoted from untrusted text, skills, and anything through Tor.
- A **context ring** and **writing speed**, and an "N always-allowed" chip that clears the session's "Always allow" choices.

Around the box: a **session sidebar** (every session is saved; group them, select several and delete in one go), a **model chip** that switches model and context window and **restores the previous model if the new one does not start**, a **Skills** panel, `/skills` to attach a recipe, automatic **compaction** when the context fills, a **slow-model mode** for models that read prompts slowly, tolerant tool-call parsing for models that format calls differently, and Markdown answers built without `innerHTML`. Keyboard: **Enter** sends, **Shift+Enter** adds a line, **Esc** stops, and **↑/↓** in an empty box walk earlier messages.

A model that gets stuck repeating the same call is stopped on the third identical call (only when the result was the same each time), and after two blocked repeats it must answer in words — you get an explanation of what it tried, not a bare error.

<details>
<summary><b>Safety layers (and their limits)</b></summary>

1. **Modes are enforced in code**, not only in the prompt: Plan cannot write, whatever the model says.
2. **A command classifier** sorts every shell command into read-only, ordinary, "ask", or dangerous (`sudo`, package managers, `kill`, `curl | sh`, `git push --force`, `git reset --hard`, running a file the agent just wrote, and more).
3. **"Always allow"** on a card allows *that exact command* again for the session and the folder. Dangerous ones never offer it; they ask every time.
4. **A sandbox** (bubblewrap, when installed) runs commands the agent starts on its own with the folder writable, the rest of the machine read-only, and no network.
5. **Undo** for every edit, new file and delete. It only goes through if the file is exactly as the agent left it, so it never overwrites something you changed later.
6. **Untrusted text stays text.** A tool call quoted back from a tool result or a web page is not run without asking, and project notes written after the agent read such text are not trusted by the next session.
7. **Routes are locked down**: loopback only, Host and Origin checks, and a per-process token on everything that can run a command.

These checks are best-effort. Use Auto on work you can undo, such as a git repository. The full model is in [docs/AGENT.md](docs/AGENT.md#security-model).

</details>

<details>
<summary><b>Skills and project notes: memory that survives a session</b></summary>

A model's weights never change, so each new session would repeat the last one's mistakes. Omega Code has three kinds of memory:

| | **Always-on skills** | **On-request skills** | **Project notes** |
|---|---|---|---|
| What it is | a lesson or convention: "run the tests with `PYTHONPATH=src ...`" | a longer recipe you need now and then | a map of one project, in `.omega/PROJECT.md` |
| When it is read | every new session, before it starts | only when you attach it with `/skills` | every new session in that folder |
| Who writes it | the model offers it after fixing a mistake, **you approve** | you, or the model offers it and you choose the kind | the agent rewrites it after each task |
| Does the model see it? | yes: an index in the prompt, and `use_skill` opens the full text | **no**, until you attach it to a message | yes, up to 1,800 characters |
| After compaction | **still there** | travels with the message it was attached to | still there |

Sessions are saved under `~/.local/share/omega-code/sessions/`; skills live in `~/.local/share/omega-code/skills/`. Project notes are plain text in your repository, and a notes file the agent did not write in a clean run is not injected.

</details>

Everything else — route hardening, the decision matrix, compaction, tool-call parsing, the tests — is in **[docs/AGENT.md](docs/AGENT.md)**.

### Search modes: Web, Onion, Both

One control — in Omega Code's toolbar and in the chat's `+` menu — decides **which network a search may use**. It is off until you turn it on.

| Mode | Search | Pages the model may open |
|---|---|---|
| **Off** | no search tools are offered | — |
| **Web** | DuckDuckGo, or your own SearXNG; direct | ordinary public pages, direct |
| **Onion** | **four onion search engines at once** through Tor — Ahmia, OnionLand, Torch and Tor66 — their results taken in turn, each labelled with its engine | `.onion` pages and public clearnet pages, **all through Tor** — nothing connects directly |
| **Both** | the web and the onion results together, each labelled with its network | `.onion` through Tor, ordinary pages direct |

- **Tor is yours to run.** Omega Agent talks to a Tor SOCKS proxy on `127.0.0.1:9050` (the `tor` service) or `:9150` (Tor Browser, while it is open), and lets **Tor resolve every name**. If Tor is not running, onion search fails with a message; it never falls back to a direct connection.
- **Easy setup.** `install.sh` offers to install Tor (`--tor` to say yes, `--no-tor` to say no), and the Search menu has an **Install Tor** button that opens a terminal with the right `pacman`, `apt`, `dnf` or `zypper` command, so you type the password there.
- **The model is told how to search.** Engines match keywords, so it is asked to turn your request into a few specific words, try other wordings before giving up, ask one short question if the request is too vague, and use onion only when you want hidden services. On a small 2-bit model this improves its queries; it cannot guarantee it searches exactly what you meant.
- **Four onion engines, and what that means.** **Ahmia** filters abusive content. **OnionLand** is ad-funded (its paid rows are dropped) and we could not verify any filtering. **Torch** and **Tor66** are **unfiltered**, and their addresses are **not verified by their operators** (they answer through Tor and name themselves, nothing more). Every result shows its engine, and unfiltered ones are tagged as such. A short **keyword screen** hides results (and refuses pages) that match child-abuse terms and says how many it hid — a minimal layer, **not a guarantee**; the model is also told to skip and never open or repeat anything abusive or illegal. You choose the engines: list them in `onion_engines` in `~/.config/omega-agent/config.json` (for example `["ahmia"]` for the filtered one only).
- **Safer by default.** In Build, every onion or Both search asks first, and neither "Always allow web" nor "Always approve" covers it. Onion pages are labelled untrusted — the model summarises them and never runs or downloads anything from them. Onion routes also need the page's own header, so another website cannot make your machine use Tor.

**Verified so far.** On 16 December 2026, with a real Tor service on the reference laptop and the harmless query "debian": all four engines answered in about 7 s and their results merged in turn, Both mode added the web results in about 5 s, a hidden-service page opened in about 3 s through Tor, and a clearnet page opened through Tor in Onion mode. Each engine's page layout is read from HTML, so a layout change would show up as "no results" and a note while the other engines still answer (the parsers are tested on trimmed real pages). DuckDuckGo's onion address was tried and **dropped**: its onion service answers this client with "browser not supported", and Omega Agent does not impersonate a browser. Haystak was considered and dropped (it publishes no address). Details and troubleshooting: [docs/AGENT.md](docs/AGENT.md#search-modes-web-onion-both) and [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

### Desktop and web interfaces

| | **Desktop app** | **Web service** |
|---|---|---|
| What it is | a small GTK3 + WebKit window around the same page | the same page served by `omega-web` |
| Starts | the engine, the gateway and the page | the engine, the gateway and the page |
| On close | runs `omega stop`, then frees the memory | `omega-web stop` stops only what it started |
| Reach | local desktop | `http://127.0.0.1:8090`; use an SSH tunnel for a remote machine |
| Extra | a **Set up / repair** button (runs the installer in a terminal); restarts the page if it dies | `omega-web status`, `logs -n 50`, `run`; optional systemd user service (`--service`) |

The web service listens on **127.0.0.1 only**, on purpose: Omega Code can run commands. To use a remote machine, forward the port with the same number on both ends:

```sh
ssh -L 8090:127.0.0.1:8090 user@host
```

The desktop window is the GTK/WebKit window in `omarchy/` (the Tauri project in `desktop/` is not used). A separate project, [coolpilot](docs/COOLPILOT.md) (the owner's laptop control panel), has an Omega Agent page that lists models, sets the default and runs the installer.

### Models and context

<p align="center">
  <img src="docs/images/readme/models.png" width="900" alt="The Models page: context-window choice and the best models for this machine">
</p>
<p align="center"><sub>The Models page. Context is per model — this machine is running 32k here — and the cards separate measured speeds from estimates.</sub></p>

The Models page is where models are found, fitted and switched:

- **Search** Hugging Face and the models omega can read, and **download** with progress, a disk-space check and cancel.
- A **machine card** (CPU, RAM, GPU, disk, and RAM and SSD bandwidth *measured on this machine*) and **"the best for this machine"** cards that say where a model would live (all in RAM, VRAM + RAM, or streamed from the SSD) with **measured** or **estimate** labels on every speed.
- **Switch** the running model (the engine restarts, and the previous model comes back if the new one fails), **rename** it (the pencil changes only the name shown) or **delete** it (the trash button, with a confirmation: it removes the model folder and omega's own copy of the weights, and leaves GGUFs you imported from your own folders).
- **Import** an existing GGUF: `c/omega import <first-shard>.gguf --out …`. Ask `c/omega plan` what the VRAM/RAM/SSD split would be.
- **Per-model settings** in `~/.config/omega-agent/config.json` (`OMEGA_CONFIG` points everything at another file): settings tuned for one model can crash the next, so the profile system applies them only to the model they belong to. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#per-model-engine-settings-uimodel_profilespy).

Both bundled models are AtomicChat's **Qwen4-35B-A3B Uncensored**, in two sizes:

| | Quant | Download | Decode | Prompt processing | Choose it when |
|---|---|---|---|---|---|
| **Fast** (default) | IQ2_XS | 24 GB | **30–32 tok/s** | 160 tok/s | you want quick answers and agent steps |
| **Quality** | IQ3_S | 31 GB | 11–12 tok/s | 168 tok/s | you want the best quality and can wait |

Fast is almost three times quicker because about twice as many experts fit on the GPU and almost nothing has to be read from the SSD. On the seven graded agent tasks (both pass), Fast took **231 s** and Quality **419 s**: an agent also spends time reading prompts and running tools, so it gains less than raw decode speed does.

Choose a context window **per model** on the Models page: **8k, 16k, 32k or 64k**. A bigger window leaves less RAM for warm experts, so it costs decode speed (IQ2_XS, same laptop):

| Window | 16k (default) | 32k | 64k |
|---|---|---|---|
| Decode | 31.5 tok/s | 22.7 tok/s (−29%) | 15.9 tok/s (−50%) |

## How it fits together

```mermaid
flowchart TB
  subgraph host["Your machine · loopback only"]
    app["omega-agent<br/>GTK3 + WebKit window"]
    web["omega-web<br/>headless launcher"]
    page["ui/server.py<br/>chat · Omega Code · Models"]
    gw["openai_server.py<br/>OpenAI-compatible gateway"]
    eng["C / CUDA engine<br/>qwen38 · qwen36 · omega"]
    vram[("GPU VRAM<br/>hot experts")]
    ram[("System RAM<br/>warm experts")]
    ssd[("SSD<br/>cold experts · model files")]
  end
  app -->|"page on :8890"| page
  web -->|"page on :8090"| page
  page -->|"streamed requests"| gw
  gw -->|"API on :8100"| eng
  eng <--> vram
  eng <--> ram
  eng <--> ssd
```

`c/omega web` starts three things: the engine, the OpenAI-compatible gateway, and `ui/server.py`. The desktop window starts it and stops it on close; `omega-web` starts it too, but never stops an engine it did not start. Omega Code's routes live on `ui/server.py`, and every model request is streamed through the gateway. Search goes out from `ui/server.py` — directly for the web, through the local Tor proxy for onion.

| Port | Process | Used by |
|---|---|---|
| **8100** | `openai_server.py` | the desktop app and `omega-web` |
| **8890** | `ui/server.py` | the desktop window |
| **8090** | `ui/server.py` | `omega-web` |

`ui/server.py` defaults to **8790** when run on its own; the app config sets 8890 for the window and `omega-web` uses 8090.

**Why not port 8000?** Something else on the reference machine already uses it. Ports are configurable in `~/.config/omega-agent/config.json`.

## Benchmarks

The laptop numbers below were measured on one machine, in **December 2026**. They are a baseline, not a promise: hardware, quantization, context size and the expert cache all change the result.

**Hardware:** ASUS TUF Gaming A15, AMD Ryzen 7 (16 threads, Radeon 680M iGPU), **NVIDIA RTX 4060 Laptop, 8 GB VRAM**, **16 GB RAM** (about 14 GiB usable), 952 GB SSD, Omarchy (Arch) + Hyprland, CUDA 13.4. Launch flags: `--vram 8 --ctx 16384 --ram 9`.

| Model | Quant | Download | Decode (short answers, warmed) | Prompt processing | Context |
|---|---|---|---|---|---|
| Qwen4-35B-A3B Uncensored | IQ2_XS | 24 GB | **30.2–32.3 tok/s** | **160 tok/s** | 16k default |
| Qwen4-35B-A3B Uncensored | IQ3_S | 31 GB | **11.1–11.8 tok/s** | **168 tok/s** | 16k default |

Prompt processing is the `omega tune` measurement on short prompts. A cold ~1,000-token prompt takes about **14.5 s** on this machine (≈69 tok/s), and the page's per-turn "pp/s" includes first-token latency, so it reads lower.

**What did not help** (each measured against the baseline): a performance power profile, GPU boost, a larger CUDA chain pool (prompts got 35% slower), and MTP speculative decoding. `Q38_MTP=1` can look faster on a short answer and then lose VRAM on a long prompt; **never force it**. A bigger context costs speed: −29% at 32k and −50% at 64k. Details: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#reference-machine-and-performance).

## Installation

### Requirements

| | |
|---|---|
| **System** | Arch Linux / Omarchy (`pacman`) or Debian / Ubuntu (`apt`). Other systems: see [GPU_BACKENDS.md](GPU_BACKENDS.md) |
| **GPU** | an NVIDIA card with a working driver (`nvidia-smi` answers). The numbers here are from **8 GB of VRAM**; without a GPU, use `--cpu` (much slower) |
| **RAM** | 16 GB (about 14 usable) was tested |
| **Disk** | Fast 24 GB, Quality 31 GB, both 44 GB (they share one 11.5 GB file); plus a few GB for the build |
| **Python** | 3.10 or newer (the app and agent are standard-library only) |
| **`sudo`** | only for packages: build tools, GTK/WebKit for the window, on Arch the CUDA toolkit, and Tor if you choose it |
| **Optional** | `bubblewrap` — Omega Code then runs unattended commands in a sandbox. `tor` — for the Onion and Both search modes |

### Arch Linux / Omarchy

```sh
curl -fsSL https://raw.githubusercontent.com/ahmad-el-abdallah/omega-agent/main/install.sh | bash
```

The installer uses `pacman`, installs CUDA if `nvcc` is missing, builds with CUDA, downloads and verifies the model, and installs the desktop app. Add `--mode web` for a headless server, or `--mode both` for both.

### Debian / Ubuntu

```sh
curl -fsSL https://raw.githubusercontent.com/ahmad-el-abdallah/omega-agent/main/install.sh | bash -s -- --mode web --yes
~/.local/bin/omega-web start
# open http://127.0.0.1:8090 (through an SSH tunnel on a remote machine)
```

On Debian/Ubuntu the installer looks for `nvcc` (cloud GPU images usually have it) and otherwise prints the command to install CUDA and falls back to a CPU build. **It has not yet been run on a clean Debian/Ubuntu image**; its package logic is covered by tests.

### Desktop, web, or both

| Command | Result |
|---|---|
| `./install.sh` | the desktop app on a desktop session, the web service otherwise |
| `./install.sh --mode app` | the **Omega Agent** menu entry, `omega-agent`, and the GTK/WebKit window |
| `./install.sh --mode web` | `omega-web`; add `--service` for a systemd user service |
| `./install.sh --mode both` | both front ends, sharing one config, one set of models and one engine |

**CPU-only:** add `--cpu` to skip the NVIDIA/CUDA check and build for the CPU. It works, but it is much slower; no CPU benchmark is claimed here.

**Other platforms:** the engine also supports macOS, Windows, AMD GPUs through HIP/ROCm, and Vulkan. Those paths are **not** set up by the installer — use `start-here.sh` (Linux/macOS), `START-HERE.bat` (Windows), and [GPU_BACKENDS.md](GPU_BACKENDS.md).

### Installer options

| Option | Effect |
|---|---|
| `--model fast` (default) | IQ2_XS: 24 GB, ~31 tok/s |
| `--model quality` | IQ3_S: 31 GB, ~11 tok/s |
| `--model both` | both (44 GB; the shared 11.5 GB file is stored once) |
| `--model none` / `--no-model` | build and install, download nothing |
| `--yes` | no questions (this alone does **not** install Tor) |
| `--cpu` | skip CUDA and build for the CPU |
| `--mode app\|web\|both` | which front end to install |
| `--service` | with `--mode web`, install a systemd user service |
| `--tor` | install Tor (the package and its service) for the Onion and Both search modes |
| `--no-tor` | do not install Tor. Without either flag, a terminal run asks (default yes) and a piped or `--yes` run skips it |

### Update

```sh
cd ~/omega-agent && git pull && ./install.sh --no-tor
```

It rebuilds only what changed and keeps your models and settings. Drop `--no-tor` if you want the installer to offer Tor again. The uninstall commands are in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#uninstall); check each path before you delete model files.

<details>
<summary><b>Run the engine directly</b></summary>

```sh
export CUDA_HOME=/opt/cuda PATH=/opt/cuda/bin:$PATH          # Arch + CUDA

c/omega web --model ~/omega-models/qwen4-uncensored-iq2xs.omega \
  --vram 8 --ctx 16384 --ram 9 --port 8100 --ui-port 8890 --no-browser
c/omega stop --port 8100                                       # always pass --port
c/omega status · c/omega logs -n 50 · c/omega doctor
c/omega plan --model <dir> --vram 8 --ctx 16384
c/omega tune --model <dir>
c/omega tui  --model <dir>
make -C c qwen38 qwen36 ARCH=native CUDA=1 CUDA_HOME=/opt/cuda CUDA_ARCH=native
```

</details>

## Testing

```sh
# the UI, agent, search and installer suite (about 3 minutes): give it a scratch state file so it never touches ~/.local/share/omega-code
OMEGA_AGENT_STATE=$(mktemp -d)/state.json python3 -m unittest discover -s ui/tests

# README / settings-doc checks: they read this README, so keep its version banner and every model-family name
cd c && python3 -m unittest tests.test_family_registry tests.test_settings_doc_subcommands
```

The browser tests (`ui/tests/browser_smoke.py`, `browser_options.py`, `browser_skills.py`) need Node, Playwright and Chromium, and `ui/tests/real_tasks.py` runs seven graded tasks against a running engine. The search tests use a fake SOCKS5 server and saved pages, so they need neither Tor nor the internet. More in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#testing).

## Documentation

| Document | What it covers |
|---|---|
| **[Project overview](docs/PROJECT_OVERVIEW.md)** | what Omega Agent is, quick start, model and context choices |
| **[Development](docs/DEVELOPMENT.md)** | install, run, update, uninstall, build/test commands, the reference machine and measurements |
| **[Architecture](docs/ARCHITECTURE.md)** | components, ports, window lifecycle, web service, per-model settings |
| **[Omega Code](docs/AGENT.md)** | architecture, all tools, permissions, hard-deny list, sandbox, skills, notes, search modes, tests |
| **[Safety model](docs/AGENT.md#security-model)** | route hardening, approvals, the command classifier, what is best-effort |
| **[Coolpilot](docs/COOLPILOT.md)** | the separate laptop control panel and its Omega Agent page |
| **[Troubleshooting](docs/TROUBLESHOOTING.md)** | problems that each cost real time once, including Tor |
| **[GPU backends](GPU_BACKENDS.md)** | CUDA and HIP/ROCm builds, Windows DLL notes |
| **[Contributing](CONTRIBUTING.md)** | development and oracle-check rules |

## Project status

| Check | Result |
|---|---|
| UI, agent, search and installer suite (fake model, fake Tor, web service, installer) | **505 tests, pass** (the installer's 14 are part of it) |
| README/family and settings-doc tests | **67 tests, pass** |
| Web-guard and route tests | **55 tests, pass** |
| Graded agent tasks against the real model | **7/7**, both quantizations |
| Search modes through a real Tor service | **run once** (16 Dec 2026): all four onion engines, Both, a hidden-service page and a clearnet page through Tor worked |
| Installer on a clean Arch install | **not run** (tested in an isolated home on Arch) |
| Installer on a clean Debian/Ubuntu image | **not run** (package logic tested only) |
| Installing Tor through `install.sh --tor` or the Install Tor button | **not covered by the test suite** (the yes/no logic and the install command are tested; running the package manager needs `sudo`) |
| Windows/macOS through the installer | **not supported** |
| Image input | **not downloaded** (the model runs text-only here; the chat can attach pictures for models that read them) |

Known limitations: compressed models can be a little less accurate; a 35B model with ~3B active parameters is not a frontier model; Auto mode is best-effort and should be used on work you can undo; online search sends your search words to DuckDuckGo (or your SearXNG), and onion search sends them through Tor to Ahmia, OnionLand, Torch and Tor66 (the last two are unfiltered and not operator-verified); onion pages can be false or harmful and are treated as untrusted text. The full list is in [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## Repository layout

<details>
<summary><b>Show the tree</b></summary>

```text
install.sh                  one-command installer (pacman/apt; app/web/both; idempotent; optional Tor)
omarchy/                    GTK window, omega-web service, launchers, systemd unit
ui/                         chat page, agent and search
  agent/                    Omega Code server side: runner, tools, permissions, sandbox, skills, notes, store
  agent.js, agent.css       Omega Code page
  tor.py, onion.py, webmodes.py   search modes: Tor + SOCKS5 client, the four onion engines and onion pages, which network a call may use
  model_profiles.py         per-model engine flags
  tests/                    unit, browser and real-model tests (and saved search pages in fixtures/)
c/                          engine and launcher: omega, openai_server.py, qwen36.c, qwen38.c, omega_glm.c, backend_cuda.cu
omega/                    pip-installable `omega` entry point
docs/                       documentation
desktop/                    Tauri shell (not used)
site/, docker/, assets/     site, container files, logo and icon
```

</details>

## Credits and licence

Omega Agent is released under the **Apache-2.0** licence; see [LICENSE](LICENSE), [NOTICE](NOTICE) (which carries the attribution the licence requires) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The bundled models are Qwen4-35B-A3B by the Qwen team, quantized by AtomicChat. Each model has its own licence — check it before you use or redistribute it. The installer, window, web service, Omega Code and search modes are by [ahmad-el-abdallah](https://github.com/ahmad-el-abdallah).
