#!/usr/bin/env python3
"""omega-web: run Omega Agent as a web service on localhost (no window, no GTK, standard library only), for a server, a cloud machine, or a desktop.

    omega-web start [--port 8090] [--no-wait]   start in the background; prints the address when it answers
    omega-web run   [--port 8090]               the same, in the foreground (for systemd or a container); Ctrl+C / SIGTERM stops it
    omega-web stop | status | logs [-n 50]

It reads the SAME settings as the desktop window, ~/.config/omega-agent/config.json (model, vram, ctx, ram, api_port, env, extra_args, and the
per-model profile of ui/model_profiles.py), so one setup serves both ways. The page is served on 127.0.0.1:8090 (key web_port in that file, or --port);
the engine's API stays on 127.0.0.1:<api_port>. Nothing here ever binds another address: to reach a remote machine, forward the port yourself
(for example ssh -L 8090:127.0.0.1:8090 host: use the same number on both ends, the page answers only to Host 127.0.0.1:8090 or localhost:8090).

If an engine already answers on the API port (the desktop window's, or one you started) it is used as it is: only the page's server is started,
and `stop` stops only what this command started, never the engine it attached to. Log: ~/.local/share/omega-agent/web.log.
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

WEB_PORT = 8090


def home():
    return Path(os.environ.get("HOME") or Path.home())


def paths():
    h = home()
    data = h / ".local/share/omega-agent"
    return {"conf": Path(os.environ.get("OMEGA_CONFIG") or os.environ.get("OMEGA_APP_CONFIG") or h / ".config/omega-agent/config.json"), "data": data, "log": data / "web.log", "state": data / "web.json"}


def find_omega():
    for p in (home() / "omega/c/omega", home() / "Documents/omega-agent/c/omega", Path(__file__).resolve().parent.parent / "c/omega"):
        if p.exists():
            return str(p)
    return str(home() / "omega/c/omega")


def defaults():
    # the same defaults as the desktop window (omarchy/omega_agent.py), so one config file serves both
    env = {"OMEGA_CUDA_CHAIN_POOL_GB": "1.5"}
    if Path("/opt/cuda").exists():
        env["CUDA_HOME"] = "/opt/cuda"
    return {"omega": find_omega(), "model": str(home() / "omega-models/qwen4-uncensored.omega"), "vram": 8, "ctx": 16384, "ram": 9,
            "api_port": 8100, "web_port": WEB_PORT, "env": env, "extra_args": [], "models": {}}


def load_config():
    cfg = defaults()
    try:
        user = json.loads(paths()["conf"].read_text())
        env = user.pop("env", {})
        cfg.update(user)
        cfg["env"].update(env)
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as e:
        print("omega-web: ignoring bad config %s: %s" % (paths()["conf"], e), file=sys.stderr)
    return cfg


def port_free(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) != 0


def health(port):
    """'ok', 'loading' or None"""
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2) as r:
            return "ok" if json.load(r).get("status") == "ok" else "loading"
    except urllib.error.HTTPError as e:
        return "loading" if e.code == 503 else None
    except Exception:
        return None


def page_up(port):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/" % port, timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def read_state():
    try:
        return json.loads(paths()["state"].read_text())
    except (OSError, ValueError):
        return None


def alive(pid):
    """running (a finished child that has not been collected yet, a zombie, does not count)"""
    try:
        os.kill(pid, 0)
    except (OSError, TypeError):
        return False
    try:
        with open("/proc/%d/stat" % pid) as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def running():
    st = read_state()
    return st if st and alive(st.get("pid")) else None


def missing(cfg):
    gone = []
    if not Path(cfg["omega"]).exists():
        gone.append("the engine launcher %s" % cfg["omega"])
    if not (Path(cfg["model"]) / "config.json").exists():
        gone.append("the model %s" % cfg["model"])
    return gone


def with_profile(cmd, env, cfg):
    """cmd and env with the configured model's profile (ui/model_profiles.py of the same tree); unchanged if unavailable"""
    try:
        import importlib.util
        path = Path(cfg["omega"]).resolve().parent.parent / "ui" / "model_profiles.py"
        spec = importlib.util.spec_from_file_location("model_profiles", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.apply(cmd, env, cfg["model"], cfg=cfg)
    except Exception:   # noqa: BLE001 - starting must not depend on it
        return cmd, env


def build_command(cfg, api, web, attach):
    """the command and environment: `omega web` (engine + page), or just the page's server when an engine already answers"""
    env = dict(os.environ, **{k: str(v) for k, v in cfg["env"].items()})
    if attach:
        server = Path(cfg["omega"]).resolve().parent.parent / "ui" / "server.py"
        if not server.exists():
            raise OSError("%s is missing: cannot start the page's server" % server)
        return [sys.executable, str(server), "--host", "127.0.0.1", "--port", str(web), "--backend", "http://127.0.0.1:%d" % api], env
    cmd = [cfg["omega"], "web", "--model", cfg["model"], "--vram", str(cfg["vram"]), "--ctx", str(cfg["ctx"]), "--ram", str(cfg["ram"]),
           "--host", "127.0.0.1", "--port", str(api), "--ui-port", str(web), "--no-browser", *map(str, cfg["extra_args"])]
    return with_profile(cmd, env, cfg)


def launch(args, foreground=False):
    p = paths()
    cfg = load_config()
    web = args.port or int(cfg.get("web_port") or WEB_PORT)
    api = int(cfg["api_port"])
    st = running()
    if st:
        print("omega-web is already running: http://127.0.0.1:%d (pid %d, %s)" % (st["web_port"], st["pid"], st["mode"]))
        return 0
    gone = missing(cfg)
    if gone:
        print("Omega Agent is not set up here. Missing:\n  " + "\n  ".join(gone) + "\nRun the installer (./install.sh --mode web), then try again.", file=sys.stderr)
        return 3
    if not port_free(web):
        print("port %d is already in use: stop what uses it, or choose another with --port (or web_port in %s)" % (web, p["conf"]), file=sys.stderr)
        return 4
    attach = health(api) == "ok"
    if not attach and not port_free(api):
        api += 1
        while not port_free(api):
            api += 1
        print("the API port %s is busy: using %d" % (cfg["api_port"], api))
    try:
        cmd, env = build_command(cfg, api, web, attach)
    except OSError as e:
        print("omega-web:", e, file=sys.stderr)
        return 3
    p["data"].mkdir(parents=True, exist_ok=True)
    log = open(p["log"], "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    p["state"].write_text(json.dumps({"pid": proc.pid, "mode": "attached" if attach else "started", "web_port": web, "api_port": api, "model": cfg["model"], "started": int(time.time())}))
    print("%s the engine on port %d; the page will be at http://127.0.0.1:%d" % ("Using the running engine" if attach else "Starting", api, web), flush=True)
    stopping = []

    def stop_now(*_):
        stopping.append(1)
        stop()
    if foreground:
        signal.signal(signal.SIGTERM, stop_now)
        signal.signal(signal.SIGINT, stop_now)
    if getattr(args, "no_wait", False) and not foreground:
        return 0
    t0, limit = time.time(), 1500
    while time.time() - t0 < limit:
        if stopping:
            return 0
        if proc.poll() is not None:
            print("omega stopped while starting (exit %s). Last log lines:" % proc.returncode, file=sys.stderr)
            tail(25)
            try:
                p["state"].unlink()
            except OSError:
                pass
            return 1
        if health(api) == "ok" and page_up(web):
            print("READY  http://127.0.0.1:%d" % web, flush=True)
            break
        time.sleep(0.5)
    else:
        print("it did not answer within %d s: see `omega-web logs`" % limit, file=sys.stderr)
        return 1
    if foreground:
        while proc.poll() is None and not stopping:
            time.sleep(1)
        if not stopping:
            print("omega exited (code %s)" % proc.returncode, file=sys.stderr)
            return proc.returncode or 1
    return 0


def stop():
    st = read_state()
    if not st:
        print("omega-web is not running")
        return 0
    pid = st.get("pid")
    if alive(pid):
        for sig in (signal.SIGTERM,):
            try:
                os.killpg(pid, sig)
            except OSError:
                try:
                    os.kill(pid, sig)
                except OSError:
                    pass
        for _ in range(40):
            if not alive(pid):
                break
            time.sleep(0.25)
        if alive(pid):
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                pass
    if st.get("mode") == "started":                         # only an engine this command started: omega stop frees its port and memory
        cfg = load_config()
        try:
            subprocess.run([cfg["omega"], "stop", "--port", str(st.get("api_port") or cfg["api_port"])], capture_output=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            pass
    try:
        paths()["state"].unlink()
    except OSError:
        pass
    print("stopped (%s)" % {"started": "engine and page"}.get(st.get("mode"), "page only: the engine it attached to is untouched"))
    return 0


def status():
    st = running()
    cfg = load_config()
    if not st:
        print("omega-web: not running")
        gone = missing(cfg)
        if gone:
            print("not set up: missing " + "; ".join(gone))
        return 1
    api, web = st["api_port"], st["web_port"]
    print("omega-web: running (pid %d, %s) since %s" % (st["pid"], st["mode"], time.strftime("%H:%M:%S", time.localtime(st["started"]))))
    print("  page   http://127.0.0.1:%d  %s" % (web, "answers" if page_up(web) else "not answering yet"))
    print("  engine port %d  %s" % (api, {"ok": "ready", "loading": "loading the model", None: "not answering"}[health(api)]))
    print("  model  %s" % st.get("model"))
    print("  log    %s" % paths()["log"])
    return 0


def tail(n):
    try:
        lines = paths()["log"].read_text(errors="replace").splitlines()
    except OSError:
        print("no log yet (%s)" % paths()["log"])
        return 1
    print("\n".join(lines[-n:]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="omega-web", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("start", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("--port", type=int, default=0, help="the page's port (default 8090)")
        sp.add_argument("--no-wait", action="store_true", help="start returns at once, without waiting for the page")
    sub.add_parser("stop")
    sub.add_parser("status")
    lp = sub.add_parser("logs")
    lp.add_argument("-n", type=int, default=50)
    a = ap.parse_args(argv)
    if a.cmd == "start":
        return launch(a)
    if a.cmd == "run":
        return launch(a, foreground=True)
    if a.cmd == "stop":
        return stop()
    if a.cmd == "status":
        return status()
    return tail(a.n)


if __name__ == "__main__":
    sys.exit(main())
