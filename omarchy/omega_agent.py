#!/usr/bin/python3
"""omega-agent: a small native window around omega's chat UI.

Starts `omega web` (or attaches to one already running), shows the chat in a
WebKit window, and stops the service it started when the window closes.
Config: ~/.config/omega-agent/config.json (created on first run).
"""
import atexit
import base64
import ctypes
import html
import json
import os
import signal
import socket
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("WEBKIT_DISABLE_DMABUF_RENDERER", "1")  # Wayland protocol error otherwise

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("WebKit2", "4.1")
from gi.repository import GLib, Gtk, WebKit2  # noqa: E402

HOME = Path.home()
CONF = Path(os.environ.get("OMEGA_CONFIG") or os.environ.get("OMEGA_APP_CONFIG") or HOME / ".config/omega-agent/config.json")
DATA = HOME / ".local/share/omega-agent"
LOG = DATA / "server.log"
SETUP_STATUS = DATA / "setup.status"   # install.sh writes: running | ok | failed
SETUP_URL = "https://raw.githubusercontent.com/ahmad-el-abdallah/omega-agent/main/install.sh"


def find_omega():
    for p in (HOME / "omega/c/omega", HOME / "Documents/omega-agent/c/omega", Path(__file__).resolve().parent.parent / "c/omega"):
        if p.exists():
            return str(p)
    return str(HOME / "omega/c/omega")


DEFAULTS = {
    "omega": find_omega(),
    "model": str(HOME / "omega-models/qwen4-uncensored.omega"),
    # what "Repair install" and the welcome page's model cards run; $@ carries --model fast|quality (in a terminal, so sudo can ask for a password)
    "setup_cmd": ('for d in "$HOME/omega-agent" "$HOME/Documents/omega-agent"; do '
                  'if [ -x "$d/install.sh" ]; then exec "$d/install.sh" "$@"; fi; done; '
                  f'curl -fsSL {SETUP_URL} | bash -s -- "$@"'),
    "vram": 8,
    "ctx": 16384,
    "ram": 9,
    "api_port": 8100,
    "ui_port": 8890,
    "env": {
        "CUDA_HOME": "/opt/cuda",
        "OMEGA_CUDA_CHAIN_POOL_GB": "1.5",
    },
    "extra_args": [],
    # per-model settings over the defaults above, e.g. {"/home/me/omega-models/big": {"vram": 7, "ctx": 8192, "ram": 8,
    # "env": {"OMEGA_CUDA_CHAIN_POOL_GB": "1.0"}}}; the model picker (a model switch) uses them too (ui/model_profiles.py)
    "models": {},
}

ICON_PATHS = (HOME / ".local/share/icons/hicolor/scalable/apps/omega.svg",
              Path(__file__).resolve().parent.parent / "assets/omega-icon.svg")

# (what the user reads, a line of the engine's log that shows the step is done); the log is the only progress the engine offers
STAGES = (("Reading the model files", "[gguf]"),
          ("Finding the GPU", "[CUDA] device"),
          ("Placing experts in GPU memory", "[place]"),
          ("Warming up", "warm start"))

CSS = """
*{box-sizing:border-box}
body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#0b0e11;color:#e6e8eb;
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{width:min(560px,92vw);padding:32px 0;text-align:center}
img.logo{display:block;width:72px;height:72px;border-radius:16px;margin:0 auto 20px}
h1{font-size:22px;font-weight:600;margin:0 0 8px;letter-spacing:-.01em}
p{margin:0 auto 18px;color:#9aa4ae;max-width:46ch}
pre{text-align:left;background:#12161b;border:1px solid #232a32;border-radius:10px;padding:12px 14px;color:#9aa4ae;
font:12px/1.5 ui-monospace,"JetBrains Mono",Menlo,monospace;white-space:pre-wrap;word-break:break-word;max-height:220px;overflow:auto;margin:0 0 20px}
.spin{width:18px;height:18px;border:2px solid #2a323b;border-top-color:#8b7bff;border-radius:50%;animation:r .8s linear infinite;display:inline-block;vertical-align:middle}
@keyframes r{to{transform:rotate(360deg)}}
.big{display:block;width:34px;height:34px;border-width:3px;margin:0 auto 18px}
.badge{display:table;margin:0 auto 14px;font-size:12px;padding:2px 10px;border-radius:99px;background:#2a1215;color:#ff8d8d}
.row{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;margin-top:6px}
a.btn{display:inline-block;padding:9px 18px;border-radius:9px;text-decoration:none;font-weight:500;border:1px solid #2a323b;color:#e6e8eb;background:#161b21}
a.btn:hover{background:#1d242c}
a.btn.primary{background:#8b7bff;border-color:#8b7bff;color:#0b0a1a}
a.btn.primary:hover{background:#9d8fff}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:10px 0 18px}
a.card{display:block;text-align:left;text-decoration:none;color:inherit;background:#12161b;border:1px solid #232a32;border-radius:12px;padding:16px}
a.card:hover{border-color:#8b7bff;background:#161b21}
a.card b{display:block;font-size:16px;margin-bottom:2px}
a.card span{display:block;color:#9aa4ae;font-size:13px}
a.card em{display:inline-block;font-style:normal;font-size:12px;color:#8b7bff;margin-bottom:8px}
ol{list-style:none;margin:0 auto 14px;padding:0;text-align:left;width:max-content;max-width:100%}
li{padding:5px 0 5px 30px;position:relative;color:#5d6873}
li:before{content:"";position:absolute;left:5px;top:11px;width:8px;height:8px;border-radius:50%;background:#2a323b}
li.done{color:#9aa4ae}li.done:before{content:"\\2713";background:none;color:#3fb950;top:4px;left:3px;width:auto;height:auto;font-size:14px}
li.now{color:#e6e8eb}li.now:before{width:12px;height:12px;left:3px;top:10px;background:none;border:2px solid #2a323b;border-top-color:#8b7bff;animation:r .8s linear infinite}
small{color:#5d6873;display:block;margin-top:6px}
"""

JS = """
function setStage(n){document.querySelectorAll('li').forEach(function(e,i){e.className=i<n?'done':(i==n?'now':'')})}
var t0=Date.now();setInterval(function(){var e=document.getElementById('el');if(e)e.textContent=Math.floor((Date.now()-t0)/1000)+' s'},1000);
"""


def icon_uri():
    for p in ICON_PATHS:
        try:
            return "data:image/svg+xml;base64," + base64.b64encode(p.read_bytes()).decode()
        except OSError:
            pass
    return ""


def render_page(kind, title, body="", actions=(), cards=(), steps=False, detail=""):
    """The window's own pages (starting, loading, errors, welcome) as one self-contained HTML string.
    kind: 'busy' (spinner), 'loading' (spinner + the engine's steps), 'error', 'info'.
    actions: [(label, action, primary)]; cards: [(badge, name, description, action)]; an action is run by App.do_action
    when its link (omega:<action>) is clicked. All text is escaped."""
    e = html.escape
    out = ["<!doctype html><html><head><meta charset=utf-8><style>", CSS, "</style></head><body><main>"]
    icon = icon_uri()
    if icon and kind != "busy":
        out.append(f'<img class=logo src="{icon}" alt="">')
    if kind == "busy":
        out.append('<div class="spin big"></div>')
    if kind == "error":
        out.append('<div class=badge>Something stopped</div>')
    out.append(f"<h1>{e(title)}</h1>")
    if body and kind != "error":
        out.append(f"<p>{e(body)}</p>")
    if steps:
        out.append("<ol>" + "".join(f"<li>{e(label)}</li>" for label, _ in STAGES) + "</ol>")
        out.append('<small>Elapsed <span id=el>0 s</span> · the first start reads about 8 GB</small>')
    if cards:
        out.append('<div class=cards>' + "".join(
            f'<a class=card href="omega:{e(a)}"><em>{e(badge)}</em><b>{e(name)}</b><span>{e(desc)}</span></a>'
            for badge, name, desc, a in cards) + "</div>")
    if kind == "error" and body:
        out.append(f"<pre>{e(body)}</pre>")
    if detail:
        out.append(f"<p>{e(detail)}</p>")
    if actions:
        out.append('<div class=row>' + "".join(
            f'<a class="btn{" primary" if prim else ""}" href="omega:{e(a)}">{e(label)}</a>' for label, a, prim in actions) + "</div>")
    out.append(f"</main><script>{JS}</script></body></html>")
    return "".join(out)


def log_stage(text):
    """how many of STAGES the engine's log shows as done"""
    done = 0
    for i, (_, marker) in enumerate(STAGES):
        if marker in text:
            done = i + 1
    return done


def read_tail(path, n=65536):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - n))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def xdg_open(target):
    try:
        subprocess.Popen(["xdg-open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    except OSError as e:
        print(f"omega-agent: cannot open {target}: {e}")


CHIP = {"ok": "#3fb950", "busy": "#e3b341", "bad": "#f85149", "idle": "#6e7681"}


def load_config():
    cfg = json.loads(json.dumps(DEFAULTS))
    try:
        user = json.loads(CONF.read_text())
        env = user.pop("env", {})
        cfg.update(user)
        cfg["env"].update(env)
    except FileNotFoundError:
        CONF.parent.mkdir(parents=True, exist_ok=True)
        CONF.write_text(json.dumps(DEFAULTS, indent=2) + "\n")
    except (OSError, ValueError) as e:
        print(f"omega-agent: ignoring bad config {CONF}: {e}")
    return cfg


def die_with_parent():
    """Child gets SIGTERM if this app dies (even kill -9), so no orphaned engine."""
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


def port_free(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def next_free(port):
    while not port_free(port):
        port += 1
    return port


def health(port):
    """'ok', 'loading' or None (nothing answering)."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
            return "ok" if json.load(r).get("status") == "ok" else "loading"
    except urllib.error.HTTPError as e:
        return "loading" if e.code == 503 else None
    except Exception:
        return None


def with_profile(cmd, env, cfg):
    """cmd and env with the settings of the configured model's profile (ui/model_profiles.py of the same tree); unchanged if unavailable"""
    try:
        import importlib.util
        path = Path(cfg["omega"]).resolve().parent.parent / "ui" / "model_profiles.py"
        spec = importlib.util.spec_from_file_location("model_profiles", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.apply(cmd, env, cfg["model"], cfg=cfg)
    except Exception as e:   # noqa: BLE001 - starting must not depend on it
        print(f"omega-agent: no per-model settings applied: {e}")
        return cmd, env


def ui_up(port):
    """the chat page answers on this port"""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1) as r:
            return r.status == 200
    except Exception:
        return False


def ui_server_path(omega):
    """ui/server.py of the tree the configured omega belongs to (omega is <tree>/c/omega), or None"""
    p = Path(omega).resolve().parent.parent / "ui" / "server.py"
    return p if p.exists() else None


def start_ui(omega, api, ui, env, log, parent_pid=None):
    """Start the chat page's server by hand, as a child of this app (which it follows: --exit-with-parent). Needed when the engine is up
    but its chat page is not: a model switch made from the page can end it, and then the window only shows "connection refused".
    Returns the Popen, or None when there is no ui/server.py to start."""
    server = ui_server_path(omega)
    if server is None:
        return None
    return subprocess.Popen(["/usr/bin/python3", str(server), "--host", "127.0.0.1", "--port", str(ui), "--backend", f"http://127.0.0.1:{api}",
                             "--exit-with-parent", str(parent_pid or os.getpid())],
                            env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, preexec_fn=die_with_parent)


class App:
    def __init__(self):
        self.cfg = load_config()
        self.proc = None
        self.api = self.cfg["api_port"]
        self.ui = self.cfg["ui_port"]
        self.stopping = False
        self.started_by_us = False
        self.ui_proc = None                  # a chat-page server this app started itself (see start_ui)
        self.ui_tries = 0
        self.env = dict(os.environ)
        self.env.update({k: str(v) for k, v in self.cfg["env"].items()})
        cuda = self.env.get("CUDA_HOME")
        if cuda:
            self.env["PATH"] = f"{cuda}/bin:{self.env.get('PATH', '')}"

        self.win = Gtk.Window(title="Omega Agent")
        self.win.set_default_size(1100, 760)
        # Persistent storage: chats, settings and dismissed dialogs live in localStorage,
        # which a default WebView would drop at every launch.
        web = DATA / "webdata"
        mgr = WebKit2.WebsiteDataManager(base_data_directory=str(web / "data"),
                                         base_cache_directory=str(web / "cache"))
        self.view = WebKit2.WebView.new_with_context(WebKit2.WebContext.new_with_website_data_manager(mgr))
        self.view.connect("load-failed", self.on_load_failed)
        self.view.connect("decide-policy", self.on_policy)
        self.win.add(self.view)
        self.win.connect("delete-event", self.on_close)
        self.win.set_icon_name("omega")
        self.page_kind = None
        self.poll_id = None
        self.stage = -1
        self.ready = False
        bar = Gtk.HeaderBar(show_close_button=True, title="Omega Agent")
        self.chip = Gtk.Label()
        bar.pack_start(self.chip)
        bar.pack_end(self.build_menu())
        self.win.set_titlebar(bar)
        self.set_chip("busy", "Starting")
        self.show("Starting Omega Agent", kind="busy")
        self.win.show_all()

        try:
            from gi.repository import GLibUnix  # newer PyGObject; unix_signal_add is deprecated
            add_signal = GLibUnix.signal_add
        except ImportError:
            add_signal = GLib.unix_signal_add
        for sig in (signal.SIGINT, signal.SIGTERM):
            add_signal(GLib.PRIORITY_HIGH, int(sig), self.on_signal)
        atexit.register(self.kill_group)

        self.start_service()
        self.arm_poll()
        GLib.timeout_add(3000, self.tick_chip)

    # --- header: status chip and menu -----------------------------------
    def build_menu(self):
        menu = Gtk.Menu()

        def item(label, action, sep_before=False):
            if sep_before:
                menu.append(Gtk.SeparatorMenuItem())
            it = Gtk.MenuItem(label=label)
            it.connect("activate", lambda *_: self.do_action(action))
            menu.append(it)
            return it

        self.restart_item = item("Restart engine", "restart")
        item("Open in browser", "browser")
        item("Show log", "log", True)
        item("Open data folder", "folder")
        self.repair_item = item("Repair install…", "setup", True)
        item("About Omega Agent", "about", True)
        menu.show_all()
        btn = Gtk.MenuButton()
        btn.set_popup(menu)
        btn.set_image(Gtk.Image.new_from_icon_name("open-menu-symbolic", Gtk.IconSize.BUTTON))
        btn.set_tooltip_text("Menu")
        return btn

    def set_chip(self, level, text):
        self.chip.set_markup(f'<span foreground="{CHIP[level]}">●</span>  {GLib.markup_escape_text(text)}')

    def model_name(self):
        return Path(self.cfg["model"]).name.removesuffix(".omega")

    def tick_chip(self):
        if self.stopping:
            return False
        if self.ready:
            h = health(self.api)
            self.misses = 0 if h else getattr(self, "misses", 0) + 1
            if h == "ok":
                self.set_chip("ok", f"Ready · {self.model_name()}")
            elif h == "loading":
                self.set_chip("busy", "Switching model")      # /health answers 503 while the page switches models
            elif self.misses >= 2:                            # one slow answer (a long prompt) is not an outage
                self.set_chip("bad", "Engine not answering")
        self.restart_item.set_sensitive(self.started_by_us and not self.stopping and not getattr(self, "setting_up", False))
        return True

    def on_policy(self, view, decision, ptype):
        """links on the window's own pages are omega:<action>; nothing else is ever navigated away from"""
        if ptype != WebKit2.PolicyDecisionType.NAVIGATION_ACTION:
            return False
        uri = decision.get_navigation_action().get_request().get_uri() or ""
        if uri.startswith("omega:"):
            decision.ignore()
            if self.page_kind != "app":                       # the chat page shows model output: its links must not run actions
                self.do_action(uri[len("omega:"):])
            return True
        return False

    def do_action(self, name):
        if name == "setup":
            self.run_setup()
        elif name in ("fast", "quality"):
            self.run_setup(["--model", name])
        elif name == "retry":
            self.retry()
        elif name == "restart":
            self.restart_engine()
        elif name == "log":
            xdg_open(LOG)
        elif name == "installlog":
            xdg_open(DATA / "install.log")
        elif name == "folder":
            DATA.mkdir(parents=True, exist_ok=True)
            xdg_open(DATA)
        elif name == "browser":
            xdg_open(f"http://127.0.0.1:{self.ui}/")
        elif name == "about":
            self.about()

    def about(self):
        d = Gtk.AboutDialog(transient_for=self.win, modal=True, program_name="Omega Agent", logo_icon_name="omega",
                            comments="A local LLM engine, chat and coding agent.\nThe model runs on this machine.",
                            website="https://github.com/ahmad-el-abdallah/omega-agent", website_label="github.com/ahmad-el-abdallah/omega-agent",
                            license_type=Gtk.License.APACHE_2_0)
        d.run()
        d.destroy()

    def arm_poll(self):
        if self.poll_id is None:
            self.poll_id = GLib.timeout_add(1000, self._poll_tick)

    def _poll_tick(self):
        again = self.poll()
        if not again:
            self.poll_id = None
        return again

    def retry(self):
        self.ui_tries = 0
        self.ready = False
        if self.proc is not None and self.proc.poll() is not None:
            self.proc = None
        self.start_service()
        self.arm_poll()

    def restart_engine(self):
        if not self.started_by_us or self.stopping or getattr(self, "setting_up", False):
            return
        self.ready = False
        self.set_chip("busy", "Restarting")
        self.show("Restarting the engine…", "Freeing memory, then loading the model again.", kind="busy")

        def work():
            try:
                subprocess.run([self.cfg["omega"], "stop", "--port", str(self.api)], env=self.env, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=45)
            except (OSError, subprocess.TimeoutExpired):
                pass
            self.kill_group()
            GLib.idle_add(self._restarted)
        threading.Thread(target=work, daemon=True).start()

    def _restarted(self):
        self.proc = None
        self.started_by_us = False
        self.retry()
        return False

    # --- page helpers ---------------------------------------------------
    def show(self, title, body="", kind="info", actions=(), cards=(), steps=False, detail=""):
        self.page_kind = "loading" if steps else kind
        self.stage = -1
        self.view.load_html(render_page(kind, title, body, actions, cards, steps, detail), "about:blank")

    def update_stage(self):
        """move the loading page's checklist along from the engine's log (run from poll, only while that page is shown)"""
        n = log_stage(read_tail(LOG))
        if n != self.stage:
            self.stage = n
            self.view.run_javascript(f"setStage({n})", None, None, None)

    # --- service lifecycle ----------------------------------------------
    def missing(self):
        c = self.cfg
        gone = [p for p in (c["omega"], c["model"]) if not os.path.exists(p)]
        return gone

    def run_setup(self, args=()):
        """Run the installer in a terminal (sudo needs a password), then start omega. args (e.g. --model fast) go to install.sh."""
        if getattr(self, "setting_up", False):
            return
        self.setting_up = True
        self.repair_item.set_sensitive(False)
        self.set_chip("busy", "Setting up")
        DATA.mkdir(parents=True, exist_ok=True)
        SETUP_STATUS.write_text("running\n")
        self.show("Setting up Omega Agent…", "A terminal window opened: follow it there (it may ask for your password to install CUDA). "
                  "This page continues by itself when it finishes.", kind="busy")
        # The wrapper always leaves ok/failed in the status file: pipefail so a failed `curl | bash`
        # counts, and a trap so closing the terminal mid-run counts as failed too.
        st = str(SETUP_STATUS)
        setup_cmd = self.cfg["setup_cmd"]
        if "$@" not in setup_cmd and "|" not in setup_cmd:   # a plain path from an older config: let it receive --model too
            setup_cmd += ' "$@"'
        wrapper = (f'trap \'echo failed > "{st}"\' HUP TERM; set -o pipefail; ( {setup_cmd} ); rc=$?; '
                   f'[ "$(cat "{st}" 2>/dev/null)" = running ] && {{ [ $rc -eq 0 ] && echo ok > "{st}" || echo failed > "{st}"; }}; '
                   'echo; read -rp "Press Enter to close. "')
        try:
            self.setup_proc = subprocess.Popen(["xdg-terminal-exec", "bash", "-lc", wrapper, "omega-setup", *args],
                                               start_new_session=True)
        except OSError as e:
            self.setting_up = False
            self.repair_item.set_sensitive(True)
            self.set_chip("bad", "Setup failed")
            self.show("Could not open a terminal", str(e), kind="error", actions=[("Try again", "setup", True)])
            return
        GLib.timeout_add(2000, self.poll_setup)

    def poll_setup(self):
        if self.stopping:
            return False
        try:
            state = SETUP_STATUS.read_text().strip()
        except OSError:
            state = "running"
        proc = getattr(self, "setup_proc", None)
        if state == "running" and proc is not None and proc.poll() not in (None, 0):
            state = "failed"   # the terminal itself failed or was killed before the installer wrote a result
        if state == "running":
            return True
        self.setting_up = False
        self.repair_item.set_sensitive(True)
        self.cfg = load_config()
        if state == "ok":
            self.start_service()
            self.arm_poll()
        else:
            self.set_chip("bad", "Setup failed")
            self.show("Setup did not finish", "Look at the terminal output for the reason, then try again.\n"
                      f"Log: {DATA / 'install.log'}", kind="error",
                      actions=[("Try again", "setup", True), ("Show setup log", "installlog", False)])
        return False

    def start_service(self):
        gone = self.missing()
        if gone:
            self.set_chip("idle", "Not set up")
            self.show("Welcome to Omega Agent", "A large language model that runs on your own computer. "
                      "Pick a model to download; the installer builds the engine and sets everything up.",
                      cards=[("Recommended", "Fast", "IQ2_XS · 24 GB download · about 31 tokens/s", "fast"),
                             ("Best answers", "Quality", "IQ3_S · 31 GB download · about 11 tokens/s", "quality")],
                      actions=[("Choose in the terminal", "setup", False)],
                      detail="Not found yet: " + ", ".join(gone))
            return
        if health(self.api):
            self.show("Attaching to the running Omega Agent…", kind="busy")
            return  # attach: never stop what we did not start
        self.api = next_free(self.api)
        self.ui = next_free(self.ui)
        c = self.cfg
        cmd = [c["omega"], "web", "--model", c["model"], "--vram", str(c["vram"]),
               "--ctx", str(c["ctx"]), "--ram", str(c["ram"]),
               "--port", str(self.api), "--ui-port", str(self.ui),
               "--no-browser", *map(str, c["extra_args"])]
        DATA.mkdir(parents=True, exist_ok=True)
        self.log = open(LOG, "w")
        cmd, run_env = with_profile(cmd, self.env, c)
        try:
            self.proc = subprocess.Popen(cmd, env=run_env, stdout=self.log,
                                         stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL,
                                         start_new_session=True,
                                         preexec_fn=die_with_parent)
        except OSError as e:
            self.set_chip("bad", "Could not start")
            self.show("Could not start Omega Agent", f"{e}\n\n{' '.join(cmd)}", kind="error",
                      actions=[("Try again", "retry", True), ("Repair install…", "setup", False)])
            return
        self.started_by_us = True
        self.set_chip("busy", "Loading the model")
        self.show("Loading the model", "Omega Agent is moving the model into GPU and system memory.", steps=True)

    def poll(self):
        if self.stopping:
            return False
        if self.proc is not None and self.proc.poll() is not None:
            tail = ""
            try:
                tail = "".join(LOG.read_text(errors="replace").splitlines(True)[-12:])
            except OSError:
                pass
            self.ready = False
            self.set_chip("bad", "Engine stopped")
            self.show(f"The engine stopped (exit {self.proc.returncode})", tail or "No output in the log.", kind="error",
                      actions=[("Restart", "retry", True), ("Show log", "log", False), ("Repair install…", "setup", False)])
            return False
        if self.page_kind == "loading":
            self.update_stage()
        if health(self.api) == "ok":
            if not ui_up(self.ui):
                self.revive_ui()
                return self.ui_tries <= 5    # asked again a second later until the page answers; after giving up, stop redrawing the message
            self.ui_tries = 0
            self.view.load_uri(f"http://127.0.0.1:{self.ui}/")
            self.page_kind = "app"
            self.ready = True
            self.set_chip("ok", f"Ready · {self.model_name()}")
            return False
        return True

    def revive_ui(self):
        """the engine is up and its chat page is not: start the page's server (a few tries), say so meanwhile"""
        if self.ui_proc is not None and self.ui_proc.poll() is None:
            return                           # started, still coming up
        self.ui_tries += 1
        if self.ui_tries > 5:
            self.set_chip("bad", "Chat page down")
            self.show("The chat page does not start",
                      f"The engine answers on port {self.api}, but nothing answers on port {self.ui} and starting the page's server did not help.\n"
                      f"Log: {LOG}", kind="error",
                      actions=[("Try again", "retry", True), ("Show log", "log", False), ("Repair install…", "setup", False)])
            return
        self.show("Starting the chat page…", "The engine is running; its chat page was not.", kind="busy")
        try:
            DATA.mkdir(parents=True, exist_ok=True)
            self.ui_proc = start_ui(self.cfg["omega"], self.api, self.ui, self.env, open(DATA / "ui.log", "w"))
        except OSError as e:
            self.ui_proc = None
            print(f"omega-agent: cannot start the chat page: {e}")

    def on_load_failed(self, view, event, uri, error):
        """the page itself could not be loaded (connection refused): bring it back and try again"""
        if not self.stopping and uri.startswith(f"http://127.0.0.1:{self.ui}"):
            GLib.timeout_add(1500, self.poll_again)
        return False

    def poll_again(self):
        self.ui_tries = 0
        self.arm_poll()
        return False

    def kill_group(self):
        if self.ui_proc is not None and self.ui_proc.poll() is None:
            self.ui_proc.terminate()
        p = self.proc
        if p is None or p.poll() is not None:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                return
            try:
                p.wait(timeout=5)
                return
            except subprocess.TimeoutExpired:
                pass

    def stop_service(self):
        if self.started_by_us:
            try:
                subprocess.run([self.cfg["omega"], "stop", "--port", str(self.api)],
                               env=self.env, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=45)
            except (OSError, subprocess.TimeoutExpired):
                pass
            self.kill_group()
        GLib.idle_add(Gtk.main_quit)

    # --- closing ---------------------------------------------------------
    def on_close(self, *_):
        if self.stopping:
            return True
        self.stopping = True
        self.win.set_title("Omega Agent: stopping…")
        self.show("Stopping Omega Agent…", "Freeing the model's memory.", kind="busy")
        threading.Thread(target=self.stop_service, daemon=True).start()
        return True  # keep the window until the service is down

    def on_signal(self):
        self.on_close()
        return False


if __name__ == "__main__":
    App()
    Gtk.main()
