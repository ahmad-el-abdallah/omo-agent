# Project Overview

**Omega Agent** is a dependency-light local LLM engine written in C with a Python launcher (`c/omega`). It is a complete "batteries-included" experience for running a 35-billion-parameter model on consumer hardware (8 GB VRAM).

## What it includes

| Component | Path | Purpose |
|-----------|------|---------|
| **Installer** | `install.sh` | One-command setup on Arch/Omarchy or Debian/Ubuntu (packages, CUDA check, build, model download, app install) |
| **Desktop window** | `omarchy/omega_agent.py` | GTK3 + WebKit window; starts `omega web`, shows chat/Models page, stops engine on close |
| **Web service** | `omarchy/omega_web.py` | `omega-web` — serves the same page on `http://127.0.0.1:8090` with no window; works headless, on servers, in containers |
| **Omega Code** | `ui/agent/` | A coding agent built into the UI server: reads/edits files, runs commands, approvals, sessions, skills, project notes |
| **Model & measurements** | `docs/DEVELOPMENT.md`, `docs/ARCHITECTURE.md` | Tested on ASUS TUF A15 (RTX 4060 8 GB, 16 GB RAM): IQ2_XS ~31 tok/s (fast), IQ3_S ~11 tok/s (quality) |

## Quick start

```sh
# Arch / Omarchy / Debian / Ubuntu (desktop)
curl -fsSL https://raw.githubusercontent.com/ahmad-el-abdallah/omega-agent/main/install.sh | bash
# → pick Fast (24 GB, ~31 tok/s) or Quality (31 GB, ~11 tok/s), installs `omega-agent` menu entry

# Server / headless (no window)
curl -fsSL https://raw.githubusercontent.com/ahmad-el-abdallah/omega-agent/main/install.sh | bash -s -- --mode web --yes
omega-web start
# → open http://127.0.0.1:8090
```

Close the desktop window or run `omega-web stop` — the engine stops and memory is freed.

## Model choice

Both are AtomicChat's **Qwen4-35B-A3B Uncensored** (Mixture-of-Experts, ~3B active params):

| Variant | Quant | Download | Write speed | Prompt read | Use when |
|---------|-------|----------|-------------|-------------|----------|
| **Fast (default)** | IQ2_XS | 24 GB | **~31 tok/s** | 160 tok/s | Quick answers, agent steps |
| **Quality** | IQ3_S | 31 GB | ~11 tok/s | 168 tok/s | Best quality, can wait |

Fast fits ~3,700 experts on the 8 GB GPU (vs ~1,900 for Quality), so the SSD is barely read. A smaller quantization can be a little less accurate — judge on your own work.

## Context window

Choose per model from the Models page: **8k, 16k, 32k, 64k**. Each size shows what `omega plan --json` reports it costs on your machine.

| Window | 16k (default) | 32k | 64k |
|--------|---------------|-----|-----|
| Write speed (IQ2_XS) | 31.5 tok/s | 22.7 tok/s (−29%) | 15.9 tok/s (−50%) |
| RAM for the conversation | 5.6 GB | 6.4 GB | not measured |
| Warm experts in RAM | 0.2 GB (3 per layer) | none | none |

A bigger window keeps more history but takes RAM from experts → slower decoding. Omega Code compacts old steps automatically, so 16k is enough for most work.

The same page renames a downloaded model (pencil, display name only) and deletes it (trash, after a confirmation): deleting removes the model folder and omega's own copy of the weights, and leaves GGUFs imported from your own folders where they are.

## Omega Code (the coding agent)

Second item in the left rail. Works on one folder of yours with your local model.

- **Three modes** (color-coded): Plan (blue, read-only), Build (teal, asks), Auto (amber, default, unattended inside workspace).
- **Think** with effort: Low / High (default) / Max — really sent to the model.
- **Online search** (off by default): `web_search` + `web_fetch`: Build asks before each call, Plan and Auto run them. The Search control chooses **Web**, **Onion** (hidden `.onion` sites through Tor, found with Ahmia, OnionLand, Torch and Tor66) or **Both**; the chat's `+` menu has the same choice. Tor is installed by `install.sh --tor` or the Install Tor button.
- **Skills** (two kinds): Always-on (read by every new session) and On-request (attach with `/skills`).
- **Project notes**: `.omega/PROJECT.md` rewritten after each task, read by every new session.
- **Sessions** saved to disk, reopen to carry on.
- **Undo** for every edit/write/delete (SHA-256 verified).
- **Sandbox** (bubblewrap) for unattended commands: folder writable, rest read-only, no network.
- **Route hardening**: token in `X-Omega-Agent`, Host/Origin checks, no CORS.

## Documentation index

| File | Purpose |
|------|---------|
| `docs/DEVELOPMENT.md` | Install, run, update, uninstall, build commands, test commands |
| `docs/ARCHITECTURE.md` | Component diagram, data flow, window lifecycle, web service, config |
| `docs/AGENT.md` | Omega Code full reference: architecture, tools, safety, skills, notes, routes |
| `docs/COOLPILOT.md` | coolpilot integration |
| `docs/TROUBLESHOOTING.md` | Common issues, testing traps, WebKit vs Chromium, browser crash |

---

**Engine**: 13 model families (GLM-5.2/5.3, Qwen3.6/3.8, DeepSeek V4, MiMo, Kimi K3, Inkling, OLMoE, Qwen-Image, Laya, GLiNER2.5-Decide, Clef). See the model guides under `docs/`.

**License**: Apache-2.0 (see `NOTICE` for required attribution). Models: Qwen4 by Qwen team, uncensored quantizations by AtomicChat (check their licenses).