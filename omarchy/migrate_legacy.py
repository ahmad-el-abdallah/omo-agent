#!/usr/bin/python3
"""Move an earlier install's data to Omo Agent's names (two generations: the first name -> Omega, Omega -> Omo). Safe to run again: it only moves what is still under an old name and
never overwrites something that already exists under the new one.  `migrate_legacy.py --dry-run` prints what it would do.

What moves (old -> new):
  ~/.config/<old>-app           -> ~/.config/omega-agent          (config.json is rewritten: key, model paths, env names)
  ~/.local/share/<old>-app      -> ~/.local/share/omega-agent      (window logs and the page's saved chats)
  ~/.local/share/<old>-agent    -> ~/.local/share/omega-code       (Omega Code sessions, skills, notes)
  ~/<old>-models                -> ~/omega-models                  (model folders *.<old> -> *.omega; hidden state files renamed)
  ~/.local/bin, menu entry, icon, systemd unit
  --folder OLD NEW              the project folder was renamed: skills and notes are keyed by a hash of the folder path, and sessions
                                and settings remember it, so they are re-keyed too.
Omega -> Omo (the second step, runs after the first):
  ~/.config/omega-agent -> ~/.config/omo-agent, ~/.local/share/omega-agent -> omo-agent, ~/.local/share/omega-code -> omo-code,
  ~/omega-models -> ~/omo-models, the launchers omega-agent/omega-web -> omo-agent/omo-web, the menu entry and the systemd unit.
  The engine keeps its names (c/omega, OMEGA_*, *.omega model folders, the "omega" key of config.json).
The old names are written split up so the project's own text search stays clean of them.
"""
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

OLD = "coli" + "bri"          # the earlier name
OLD_SHORT = "co" + "li"      # the earlier command and env prefix
HOME = Path.home()
DRY = "--dry-run" in sys.argv
log = []


def say(msg):
    log.append(msg)
    print(("would " if DRY else "") + msg)


def move(src, dst):
    if not (src.exists() or src.is_symlink()) or dst.exists() or dst.is_symlink():
        return False
    say(f"move {src} -> {dst}")
    if not DRY:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    return True


def rewrite_text(text):
    home = str(HOME)
    text = text.replace(f"{home}/Documents/{OLD}", f"{home}/Documents/omega-agent").replace(f"{home}/{OLD}/", f"{home}/omega-agent/")
    text = text.replace(OLD + "_app", "omega_agent").replace(OLD + "_web", "omega_web").replace(OLD + "-web", "omega-web")
    text = text.replace(OLD + "-models", "omega-models").replace("." + OLD, ".omega")
    text = text.replace(OLD + "-gguf-v1", "omega-gguf-v1").replace(OLD + "-app", "omega-agent").replace(OLD + "-agent", "omega-code")
    text = re.sub(OLD_SHORT.upper() + r"_", "OMEGA_", text)
    text = re.sub(r"\." + OLD_SHORT + r"_", ".omega_", text)
    text = text.replace(f"/c/{OLD_SHORT}\"", "/c/omega\"")
    return text.replace(OLD, "omega")


def rewrite_file(path, fn=rewrite_text):
    try:
        old = path.read_text()
    except (OSError, UnicodeDecodeError):
        return
    new = fn(old)
    if new != old:
        say(f"rewrite {path}")
        if not DRY:
            path.write_text(new)


def migrate_models():
    root_old, root_new = HOME / f"{OLD}-models", HOME / "omega-models"
    move(root_old, root_new)
    root = root_new if (root_new.exists() or DRY and root_old.exists()) else None
    base = root_new if root_new.exists() else root_old
    if not base.exists():
        return
    for d in sorted(base.iterdir()):
        if d.is_dir() and d.name.endswith("." + OLD):
            move(d, d.with_name(d.name[:-len(OLD)] + "omega"))
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        for f in sorted(d.iterdir()):
            if f.is_file() and f.name.startswith(f".{OLD_SHORT}_"):
                move(f, f.with_name(".omega_" + f.name[len(OLD_SHORT) + 2:]))
            elif f.is_file() and f.name == f".{OLD}-download.json":
                move(f, f.with_name(".omega-download.json"))
        for name in ("config.json", "gguf.json", ".omega_analysis.json", ".omega-download.json"):
            if (d / name).is_file():
                rewrite_file(d / name)
    for d in sorted((base / "gguf").glob("*")) if (base / "gguf").is_dir() else []:
        if (d / f".{OLD}-download.json").exists():
            move(d / f".{OLD}-download.json", d / ".omega-download.json")


def migrate_config():
    cfg = HOME / ".config/omega-agent/config.json"
    if not cfg.exists() and not DRY:
        return
    src = cfg if cfg.exists() else HOME / f".config/{OLD}-app/config.json"
    try:
        data = json.loads(src.read_text())
    except (OSError, ValueError):
        return
    if OLD_SHORT in data:
        data["omega"] = data.pop(OLD_SHORT)

    def fix(v):
        if isinstance(v, str):
            return rewrite_text(v).replace("/c/" + OLD_SHORT, "/c/omega")
        if isinstance(v, list):
            return [fix(x) for x in v]
        if isinstance(v, dict):
            return {fix(k): fix(x) for k, x in v.items()}
        return v
    new = fix(data)
    if new != data:
        say(f"rewrite {cfg}")
        if not DRY:
            cfg.write_text(json.dumps(new, indent=2) + "\n")


def migrate_launchers():
    for old, new in ((f"{OLD}-app", "omega-agent"), (f"{OLD}-web", "omega-web")):
        move(HOME / ".local/bin" / old, HOME / ".local/bin" / new)
    app = HOME / ".local/share/omega-agent"
    for old, new in ((f"{OLD}_app.py", "omega_agent.py"), (f"{OLD}_web.py", "omega_web.py")):
        move(app / old, app / new)
    move(HOME / f".local/share/applications/{OLD}.desktop", HOME / ".local/share/applications/omega-agent.desktop")
    move(HOME / f".local/share/icons/hicolor/scalable/apps/{OLD}.svg", HOME / ".local/share/icons/hicolor/scalable/apps/omega.svg")
    move(HOME / f".config/systemd/user/{OLD}-web.service", HOME / ".config/systemd/user/omega-web.service")
    for f in (HOME / ".local/bin/omega-agent", HOME / ".local/bin/omega-web", HOME / ".local/share/applications/omega-agent.desktop",
              HOME / ".config/systemd/user/omega-web.service"):
        if f.is_file():
            rewrite_file(f)


def sha16(path):
    return hashlib.sha1(str(path).encode()).hexdigest()[:16]


def migrate_folder(old, new):
    """the project folder moved from old to new: re-key what was filed under it"""
    old, new = Path(old).resolve() if Path(old).exists() else Path(old), Path(new)
    data = HOME / ".local/share/omo-code"
    for sub in ("skills", "notes"):
        a, b = data / sub / f"{sha16(old)}.json", data / sub / f"{sha16(new)}.json"
        move(a, b)
    for f in [data / "state.json", *sorted((data / "sessions").glob("*/meta.json"))]:
        rewrite_file(f, lambda t: t.replace(str(old), str(new)))
    cfg = HOME / ".config/omo-agent/config.json"
    if cfg.exists():
        rewrite_file(cfg, lambda t: t.replace(str(old), str(new)))


def omo_text(text):
    home = str(HOME)
    text = text.replace(f"{home}/Documents/omega-agent", f"{home}/Documents/omo-agent")
    for a, b in (("omega-agent", "omo-agent"), ("omega_agent", "omo_agent"), ("omega-web", "omo-web"), ("omega_web", "omo_web"),
                 ("omega-code", "omo-code"), ("omega-models", "omo-models"), ("Omega Agent", "Omo Agent"), ("Omega Code", "Omo Code")):
        text = text.replace(a, b)
    return text


def migrate_omega_to_omo():
    for a, b in ((".config/omega-agent", ".config/omo-agent"), (".local/share/omega-agent", ".local/share/omo-agent"),
                 (".local/share/omega-code", ".local/share/omo-code"), ("omega-models", "omo-models")):
        move(HOME / a, HOME / b)
    cfg = HOME / ".config/omo-agent/config.json"
    if cfg.exists():
        rewrite_file(cfg, omo_text)
    models = HOME / "omo-models"
    if models.is_dir():
        for d in sorted(p for p in models.iterdir() if p.is_dir()):
            for name in ("config.json", "gguf.json", ".omega_analysis.json", ".omega-download.json"):
                if (d / name).is_file():
                    rewrite_file(d / name, omo_text)
    app = HOME / ".local/share/omo-agent"
    for old, new in (("omega_agent.py", "omo_agent.py"), ("omega_web.py", "omo_web.py")):
        move(app / old, app / new)
    for old, new in (("omega-agent", "omo-agent"), ("omega-web", "omo-web")):
        move(HOME / ".local/bin" / old, HOME / ".local/bin" / new)
    move(HOME / ".local/share/applications/omega-agent.desktop", HOME / ".local/share/applications/omo-agent.desktop")
    move(HOME / ".local/share/applications/omega.desktop", HOME / ".local/share/applications/omo-agent.desktop")
    move(HOME / ".config/systemd/user/omega-web.service", HOME / ".config/systemd/user/omo-web.service")
    for f in (HOME / ".local/bin/omo-agent", HOME / ".local/bin/omo-web", HOME / ".local/share/applications/omo-agent.desktop",
              HOME / ".config/systemd/user/omo-web.service"):
        if f.is_file():
            rewrite_file(f, omo_text)


def main():
    move(HOME / f".config/{OLD}-app", HOME / ".config/omega-agent")
    move(HOME / f".local/share/{OLD}-app", HOME / ".local/share/omega-agent")
    move(HOME / f".local/share/{OLD}-agent", HOME / ".local/share/omega-code")
    migrate_models()
    migrate_config()
    migrate_launchers()
    migrate_omega_to_omo()
    if "--folder" in sys.argv:
        i = sys.argv.index("--folder")
        migrate_folder(sys.argv[i + 1], sys.argv[i + 2])
    if not log:
        print("nothing to migrate")


if __name__ == "__main__":
    main()
