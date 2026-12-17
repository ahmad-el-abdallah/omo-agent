"""Tor for the search modes: finding a running Tor, a SOCKS5 client that lets Tor resolve the names, and the command that
installs Tor on this Linux. Standard library only (urllib cannot speak SOCKS, and PySocks is not a dependency).

Rules this file keeps:
- the proxy is always 127.0.0.1 on a port from PORTS, never taken from the environment or a request;
- a name is never resolved on this machine (SOCKS5 "domain name" address type): `.onion` names do not exist in DNS and
  resolving anything else here would leak what is looked up;
- no Tor answering means an error, never a fall back to a direct connection;
- the install command is chosen from a fixed table, never built from request data, and never run by this server: it is
  shown, or opened in a terminal where the user types the sudo password."""
import http.client
import os
import shutil
import socket
import ssl
import subprocess
import threading
import time
import urllib.parse

PORTS = (9050, 9150)                 # the tor daemon, then Tor Browser
KIND = {9050: "daemon", 9150: "browser"}
HOST = "127.0.0.1"


class TorUnavailable(OSError):
    """Tor does not answer (or the SOCKS server refused the connection)"""


_cache = {"at": 0.0, "val": None}
_lock = threading.Lock()


def _recv(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise TorUnavailable("the SOCKS proxy closed the connection")
        buf += chunk
    return buf


def _greet(sock):
    sock.sendall(b"\x05\x01\x00")                      # SOCKS5, one method: no authentication
    if _recv(sock, 2) != b"\x05\x00":
        raise TorUnavailable("not a SOCKS5 proxy without authentication")


def probe(port, timeout=1.0):
    """does a SOCKS5 server answer a real greeting on 127.0.0.1:port"""
    try:
        with socket.create_connection((HOST, port), timeout=timeout) as s:
            s.settimeout(timeout)
            _greet(s)
        return True
    except OSError:
        return False


def detect(force=False, ttl=10.0):
    """{"ok", "port", "kind"}: the first of PORTS that speaks SOCKS5 (cached for ttl seconds)"""
    with _lock:
        now = time.time()
        if not force and _cache["val"] is not None and now - _cache["at"] < ttl:
            return _cache["val"]
    found = next((p for p in PORTS if probe(p)), None)
    val = {"ok": found is not None, "port": found, "kind": KIND.get(found)}
    with _lock:
        _cache["at"], _cache["val"] = time.time(), val
    return val


_REPLY = {1: "general SOCKS failure", 2: "not allowed by the proxy", 3: "network unreachable", 4: "host unreachable",
          5: "connection refused", 6: "TTL expired", 7: "command not supported", 8: "address type not supported",
          0xF0: "onion service descriptor not found (the service is offline or the address is wrong)",
          0xF1: "onion service descriptor invalid", 0xF2: "onion service introduction failed (probably offline)",
          0xF3: "onion service rendezvous failed", 0xF4: "onion service needs client authorization",
          0xF5: "onion service client authorization wrong", 0xF6: "invalid onion address",
          0xF7: "onion service introduction timed out"}


def connect(host, port, timeout=45.0, proxy_port=None):
    """a socket to host:port through Tor, the name resolved by Tor (SOCKS5h)"""
    if proxy_port is None:
        found = detect()
        if not found["ok"]:
            raise TorUnavailable("Tor is not running (nothing answers on 127.0.0.1:9050 or :9150)")
        proxy_port = found["port"]
    name = host.encode("ascii") if isinstance(host, str) else host
    if not 0 < len(name) < 256 or not 0 < int(port) < 65536:
        raise ValueError("bad host or port")
    sock = socket.create_connection((HOST, proxy_port), timeout=timeout)
    try:
        sock.settimeout(timeout)
        _greet(sock)
        sock.sendall(b"\x05\x01\x00\x03" + bytes([len(name)]) + name + int(port).to_bytes(2, "big"))
        head = _recv(sock, 4)
        if head[0] != 5:
            raise TorUnavailable("bad SOCKS reply")
        if head[1] != 0:
            raise OSError(_REPLY.get(head[1], "SOCKS error %d" % head[1]))
        skip = {1: 4, 4: 16}.get(head[3])
        if skip is None:
            skip = _recv(sock, 1)[0] if head[3] == 3 else 0
        _recv(sock, skip + 2)                          # the bound address and port: not used
        return sock
    except BaseException:
        sock.close()
        raise


class _HTTP(http.client.HTTPConnection):
    def connect(self):
        self.sock = connect(self.host, self.port, self.timeout or 45.0)


class _HTTPS(http.client.HTTPSConnection):
    def connect(self):
        raw = connect(self.host, self.port, self.timeout or 45.0)
        self.sock = ssl.create_default_context().wrap_socket(raw, server_hostname=self.host)


_REDIRECT = (301, 302, 303, 307, 308)


def request(url, *, data=None, headers=None, timeout=45.0, max_bytes=3 << 20, allow=None, max_redirects=4):
    """GET (or POST with `data`) of an http(s) URL through Tor: (status, headers, body, final url). `allow(url)` is asked for
    the first address and for every redirect target and must return True (a False is a ValueError); the caller decides what
    may be reached, this function only reaches it through Tor."""
    method = "POST" if data is not None else "GET"
    for _ in range(max_redirects + 1):
        u = urllib.parse.urlsplit(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError("http and https links only")
        if allow is not None and not allow(url):
            raise ValueError("this address is not allowed here: %s" % (u.hostname or url))
        cls = _HTTPS if u.scheme == "https" else _HTTP
        conn = cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=timeout)
        try:
            conn.request(method, (u.path or "/") + ("?" + u.query if u.query else ""), body=data, headers=headers or {})
            resp = conn.getresponse()
            where = resp.getheader("Location")
            if resp.status in _REDIRECT and where:
                url = urllib.parse.urljoin(url, where)
                if resp.status in (301, 302, 303):
                    method, data = "GET", None
                continue
            body = resp.read(max_bytes)
            return resp.status, resp.headers, body, url
        finally:
            conn.close()
    raise ValueError("too many redirects")


def run_async(fn, *args):
    """fn(*args) on a daemon thread: a function result(timeout=None) that returns its value, re-raises its error, or raises TimeoutError.
    A daemon thread (not a pool): a slow Tor request still running when the server is told to stop must not hold the process up."""
    box, done = {}, threading.Event()

    def work():
        try:
            box["value"] = fn(*args)
        except BaseException as e:   # noqa: BLE001 - handed to whoever asks for the result
            box["error"] = e
        finally:
            done.set()
    threading.Thread(target=work, daemon=True).start()

    def result(timeout=None):
        if not done.wait(timeout):
            raise TimeoutError("timed out")
        if "error" in box:
            raise box["error"]
        return box["value"]
    return result


# ------------------------------------------------------------------------------------------ installing Tor

def _systemd():
    return os.path.isdir("/run/systemd/system")


def install_command():
    """{"manager", "command", "note"}: how to install and start Tor here. The text comes from this table only."""
    start = " && sudo systemctl enable --now tor" if _systemd() else ""
    table = (("pacman", "sudo pacman -S --needed --noconfirm tor"),
             ("apt-get", "sudo apt-get update && sudo apt-get install -y tor"),
             ("dnf", "sudo dnf install -y tor"),
             ("zypper", "sudo zypper --non-interactive install tor"))
    for manager, cmd in table:
        if shutil.which(manager):
            note = "" if start else "No systemd here: start Tor yourself afterwards (for example: tor &)."
            return {"manager": manager, "command": cmd + start, "note": note}
    return {"manager": None, "command": "",
            "note": "Install the `tor` package with your distribution's package manager, start it (it listens on 127.0.0.1:9050), "
                    "or open Tor Browser (it listens on 127.0.0.1:9150)."}


_TERMINALS = (("xdg-terminal-exec", []), ("kitty", ["-e"]), ("alacritty", ["-e"]), ("foot", []), ("gnome-terminal", ["--"]),
              ("konsole", ["-e"]), ("xterm", ["-e"]))


def open_terminal(command):
    """run `command` (from install_command, never from a request) in a terminal window; False when there is no display or terminal"""
    if not command or not (os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")):
        return False
    script = command + "; echo; read -r -n1 -p 'Press any key to close '"
    for name, flag in _TERMINALS:
        path = shutil.which(name)
        if path:
            try:
                subprocess.Popen([path] + flag + ["bash", "-lc", script], start_new_session=True,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
            except OSError:
                continue
    return False


def status():
    """what the pages show: whether Tor answers, and how to get it when it does not"""
    found = detect()
    out = {"ok": found["ok"], "port": found["port"], "kind": found["kind"]}
    if not found["ok"]:
        info = install_command()
        out.update({"can_install": bool(info["command"]), "install_command": info["command"], "install_note": info["note"]})
    return out
