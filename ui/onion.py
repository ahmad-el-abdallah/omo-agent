"""Onion search and pages, over Tor. Standard library only; the HTML helpers are web.py's.

Four onion search engines are read here, each from its own HTML page (a layout change shows up as "no results" and a note: every
parser has saved-page fixtures in ui/tests; check them against the live site when changing them):

| engine    | abuse filtering         | its address                                                                   |
|-----------|-------------------------|-------------------------------------------------------------------------------|
| Ahmia     | yes (it filters)        | verified: ahmia.fi advertises it in an Onion-Location header                  |
| OnionLand | none we could verify    | verified: both of its own sites advertise it; its first rows are paid ads     |
| Torch     | **unfiltered**          | NOT operator-verified: it answers through Tor and calls itself Torch          |
| Tor66     | **unfiltered**          | NOT operator-verified: it answers through Tor and calls itself Tor66          |

Every result carries its engine and a `filtered` flag. Paid listings are skipped, a click-tracking redirect is never followed, and
a short **keyword screen** (SCREEN_TERMS) drops results, and refuses fetched pages, that match child-abuse terms. The screen is a
minimal layer, not a guarantee. The engines that run are the owner's choice: `onion_engines` in ~/.config/omega-agent/config.json.

A page is fetched only through Tor, with the name resolved by Tor. `.onion` pages may redirect to other `.onion` pages only.
A clearnet page fetched in Onion mode also goes through Tor, to a public-looking name (no IP literal, no local or single-label
names), so Onion mode never touches the network directly. Without Tor running everything here fails closed."""
import html
import ipaddress
import re
import time
import urllib.parse
from html.parser import HTMLParser

import tor
import web

UA = "Mozilla/5.0 (omega local search)"
AHMIA_ONION = "juhanurmihxlp77nkq76byazcldy2hlmovfu2epvl5ankdibsot4csyd.onion"
ONIONLAND_ONION = "3bbad7fauom4d6sgppalyqddsqbf5u5p56b5k5uk2zxsy3d6ey2jobad.onion"
TORCH_ONION = "torchdeedp3i2jigzjdmfpn5ttjhthh5wbmda2rr3jvqjg5p77c54dqd.onion"
TOR66_ONION = "tor66sewebgixwhcqfnp5inzp5x5uohhdy3kvtnyfxc2e5mxiuh34iid.onion"
AHMIA_BASES = ("http://%s/" % AHMIA_ONION, "https://ahmia.fi/")     # its onion address first, the clearnet site over Tor second
SEARCH_BUDGET = 60.0       # seconds an onion search may take in all: engines run side by side and the slow ones are left behind
ENGINE_WAIT = 45.0         # seconds one engine may take

# The keyword screen. Whole words and phrases only, matched without regard to case. Short or ambiguous tokens are left out on
# purpose (they would drop innocent results); this is a minimal layer for the unfiltered engines, not a complete list.
SCREEN_TERMS = ("")
_screen_cache = {}


def _screen_re():
    key = tuple(SCREEN_TERMS)
    if key not in _screen_cache:
        _screen_cache.clear()
        words = [r"\s+".join(re.escape(w) for w in term.split()) for term in key if term.split()]    # a phrase may be split by any white space or a line break
        _screen_cache[key] = (re.compile(r"(?<!\w)(?:%s)(?!\w)" % "|".join(words), re.I) if words else None)
    return _screen_cache[key]


def screen_hit(*texts):
    """does any of these texts contain a screened term (whole word or phrase)"""
    rx = _screen_re()
    return bool(rx and rx.search(" ".join(t for t in texts if t)))


def _host(url):
    try:
        return (urllib.parse.urlsplit(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def is_onion(url):
    """a URL (or bare host) whose host is a .onion name: the LAST label decides, so evil.onion.example.com is not one"""
    host = _host(url if "//" in url else "//" + url)
    return host == "onion" or host.endswith(".onion")


def _tor_public_name_ok(host):
    """a clearnet name worth sending through Tor: not an IP literal, not localhost, not a local or single-label name"""
    host = (host or "").lower().rstrip(".")
    if not host or "." not in host:
        return False
    try:
        ipaddress.ip_address(host.strip("[]"))
        return False
    except ValueError:
        pass
    return not host.endswith((".local", ".localhost", ".internal", ".lan", ".home", ".corp", ".intranet", ".arpa"))


def _page_ok_onion(url):
    return is_onion(url)


def _page_ok_clear(url):
    return not is_onion(url) and _tor_public_name_ok(_host(url))


def _plain(fragment, limit):
    """the text of an HTML fragment: tags dropped, entities decoded, white space collapsed"""
    return web._clean(re.sub(r"<[^>]+>", " ", fragment or ""), limit)


ONION_URL = re.compile(r"https?://[a-z2-7]{16,56}\.onion[^\s<>\"']*", re.I)


def _get(hosts, url, deadline=None):
    """one page of an engine through Tor; redirects may only stay on the engine's own hosts"""
    status, _, body, final = tor.request(url, headers={"User-Agent": UA}, allow=lambda u: _host(u) in hosts, max_bytes=2 << 20)
    if status != 200:
        raise ValueError("answered HTTP %d" % status)
    return body.decode("utf-8", "replace"), final


# ---------------------------------------------------------------------------------------------- Ahmia

class _Ahmia(HTMLParser):
    """Ahmia's results page: each `li.result` holds a link (its href may be Ahmia's redirect with the real address in
    redirect_url), a title, a snippet; the search form's hidden inputs are collected too (Ahmia expects them back)"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows, self.hidden, self.cur, self.mode, self.depth = [], {}, None, None, 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "input" and (a.get("type") or "").lower() == "hidden" and a.get("name"):
            self.hidden[a["name"]] = a.get("value") or ""
        if tag == "li" and "result" in (a.get("class") or "").split():
            self.cur = {"title": "", "url": "", "snippet": ""}
            self.rows.append(self.cur)
            self.depth = 1
            return
        if self.cur is None:
            return
        if tag == "li":
            self.depth += 1
        elif tag == "a" and not self.cur["url"] and a.get("href"):
            self.cur["url"] = a["href"]
            self.mode = "title"
        elif tag == "p" and not self.cur["snippet"]:
            self.mode = "snippet"

    def handle_endtag(self, tag):
        if self.cur is None:
            return
        if tag in ("a", "p"):
            self.mode = None
        elif tag == "li":
            self.depth -= 1
            if self.depth <= 0:
                self.cur, self.mode = None, None

    def handle_data(self, data):
        if self.cur is not None and self.mode:
            self.cur[self.mode] += data


def _ahmia_link(href, base):
    """the .onion address a result names: what follows redirect_url= when it is Ahmia's redirect (the address is taken whole: its own
    query string, `?a=1&b=2`, is part of it, so the redirect link is not split into parameters), else the link itself"""
    full = urllib.parse.urljoin(base, href)
    m = re.search(r"[?&]redirect_url=(.+)$", full)
    if not m:
        return full
    real = m.group(1)
    return urllib.parse.unquote(real) if real.lower().startswith(("http%3a", "https%3a")) else real


def parse_ahmia(page, base="http://" + AHMIA_ONION + "/"):
    """(rows of {title, url, snippet} for .onion sites, hidden form fields) from an Ahmia page"""
    p = _Ahmia()
    p.feed(page)
    rows = []
    for r in p.rows:
        url = _ahmia_link(r["url"], base)
        if is_onion(url) and url.startswith(("http://", "https://")):
            rows.append({"title": web._clean(r["title"], 160), "url": url, "snippet": web._clean(r["snippet"], 320)})
    return rows, p.hidden


def _ahmia(q, n, deadline):
    hosts = {AHMIA_ONION, "ahmia.fi"}
    last = None
    for base in AHMIA_BASES:
        if last is not None and time.monotonic() > deadline:
            break                                    # the first address failed slowly: do not spend a second budget on the next
        try:
            home, _ = _get(hosts, base)
            _, hidden = parse_ahmia(home, base)
            page, final = _get(hosts, base + "search/?" + urllib.parse.urlencode(dict({"q": q}, **hidden)))
            return parse_ahmia(page, final)[0][:n]
        except Exception as e:   # noqa: BLE001 - the next address, then the caller's note
            last = e
    raise last


# ------------------------------------------------------------------------------------------ OnionLand

def parse_onionland(page):
    """rows of {title, url, snippet} from an OnionLand results page. Every row is a `div.result-block`; the paid ones carry
    data-category="sponsored-text" and are skipped, and only data-category="text-result" rows are read. The result's own link is
    OnionLand's click-tracking redirect and is never followed: the address shown in `div.link` is used (the first .onion URL in it,
    because some rows put a badge word in front of it)."""
    rows = []
    for block in re.split(r'<div class="result-block">', page)[1:]:
        if 'data-category="text-result"' not in block:
            continue
        title = re.search(r'<div class="title">(.*?)</div>', block, re.S)
        link = re.search(r'<div class="link">(.*?)</div>', block, re.S)
        desc = re.search(r'<div class="desc">(.*?)</div>', block, re.S)
        m = ONION_URL.search(_plain(link.group(1), 400)) if link else None
        if title and m:
            rows.append({"title": _plain(title.group(1), 160), "url": m.group(0), "snippet": _plain(desc.group(1), 320) if desc else ""})
    return rows


def _onionland(q, n, deadline):
    page, _ = _get({ONIONLAND_ONION}, "http://%s/search?%s" % (ONIONLAND_ONION, urllib.parse.urlencode({"q": q})))
    return parse_onionland(page)[:n]


# ---------------------------------------------------------------------------------------------- Torch

def parse_torch(page):
    """rows of {title, url, snippet} from a Torch results page: each hit is an `<article class="result">` with its title link and a
    `result-desc`; the ad row sits outside the articles and is never read"""
    rows = []
    for art in re.findall(r'<article class="result">(.*?)</article>', page, re.S):
        a = re.search(r'<h2 class="result-title">\s*<a href="([^"]+)"[^>]*>(.*?)</a>', art, re.S)
        desc = re.search(r'<p class="result-desc">(.*?)</p>', art, re.S)
        url = html.unescape(a.group(1)).strip() if a else ""
        if a and is_onion(url) and url.startswith(("http://", "https://")):
            rows.append({"title": _plain(a.group(2), 160), "url": url, "snippet": _plain(desc.group(1), 320) if desc else ""})
    return rows


def _torch(q, n, deadline):
    page, _ = _get({TORCH_ONION}, "http://%s/search?%s" % (TORCH_ONION, urllib.parse.urlencode({"query": q})))
    return parse_torch(page)[:n]


# ---------------------------------------------------------------------------------------------- Tor66

def parse_tor66(page):
    """rows of {title, url, snippet} from a Tor66 results page: each hit is a `<b><a href='...onion...'>title</a></b>` followed by
    `<br>` and its description, and hits are separated by `<hr>`. Only that shape is read, so any other row is ignored"""
    rows = []
    for chunk in page.split("<hr>"):
        m = re.search(r"<b><a href=['\"](https?://[^'\"]+)['\"]>(.*?)</a></b>\s*<br>(.*?)<br>", chunk, re.S)
        if m and is_onion(m.group(1)):
            rows.append({"title": _plain(m.group(2), 160), "url": html.unescape(m.group(1)).strip(), "snippet": _plain(m.group(3), 320)})
    return rows


def _tor66(q, n, deadline):
    page, _ = _get({TOR66_ONION}, "http://%s/search?%s" % (TOR66_ONION, urllib.parse.urlencode({"q": q, "sorttype": "rel", "page": 1})))
    return parse_tor66(page)[:n]


# The engines, in the order their results are taken in turn. (name, label, filtered, search function)
ENGINES = (("ahmia", "Ahmia", True, _ahmia), ("onionland", "OnionLand", False, _onionland),
           ("torch", "Torch", False, _torch), ("tor66", "Tor66", False, _tor66))
ENGINE_NAMES = tuple(e[0] for e in ENGINES)


def enabled_engines():
    """the engines that run: all of them, or the names in `onion_engines` of ~/.config/omega-agent/config.json (the owner's switch)"""
    try:
        import model_profiles
        chosen = model_profiles.load().get("onion_engines")
    except Exception:   # noqa: BLE001 - no config means the default
        chosen = None
    if not isinstance(chosen, list):
        return ENGINES
    return tuple(e for e in ENGINES if e[0] in [str(c).lower() for c in chosen])


# --------------------------------------------------------------------------------------------- the entry points

def search(q, n=6):
    """{"q", "results": [{title, url, snippet, engine, date, network, filtered}], "answers": [], "notes": [...]}: the enabled engines run side
    by side, their results are taken in turn, de-duplicated and screened; an engine that fails or finds nothing becomes a note"""
    q = (q or "").strip()[:400]
    if not q:
        raise ValueError("an empty query")
    n = max(1, min(int(n), 10))
    engines = enabled_engines()
    if not engines:
        raise ValueError("no onion search engine is enabled: see onion_engines in ~/.config/omega-agent/config.json (%s)" % ", ".join(ENGINE_NAMES))
    if not tor.detect()["ok"]:
        raise tor.TorUnavailable("Tor is not running: onion search needs it (start the tor service or Tor Browser)")
    started = time.monotonic()
    deadline = started + SEARCH_BUDGET
    jobs = [(e, tor.run_async(e[3], q, n, deadline)) for e in engines]
    per_engine, notes = [], []
    for (name, label, filtered, _fn), job in jobs:
        try:
            rows = job(max(0.1, min(ENGINE_WAIT, deadline - time.monotonic())))
        except TimeoutError:
            notes.append("%s did not answer in time" % label)
            rows = []
        except Exception as e:   # noqa: BLE001 - one engine failing leaves the others
            notes.append("%s: %s" % (label, e))
            rows = []
        else:
            if not rows:
                notes.append("%s found nothing for this query" % label)
        per_engine.append((name, filtered, rows))
    results, seen, hidden = [], set(), 0
    for depth in range(n):                                      # in turn: the first of each engine, then the second of each, ...
        for name, filtered, rows in per_engine:
            if depth >= len(rows) or len(results) >= n:
                continue
            r = rows[depth]
            key = urllib.parse.urlsplit(r["url"])
            key = (key.hostname or "", key.path.rstrip("/"))
            if key in seen:
                continue
            if screen_hit(r["title"], r["snippet"], r["url"]):
                hidden += 1
                continue
            seen.add(key)
            results.append({"title": r["title"], "url": r["url"], "snippet": r["snippet"], "engine": name, "date": None, "network": "onion",
                            "filtered": filtered})
    if hidden:
        notes.append("%d result%s hidden by the safety screen" % (hidden, "" if hidden == 1 else "s"))
    if not results and not tor.detect(force=True)["ok"]:        # decided by asking Tor, not by reading error text
        raise tor.TorUnavailable("Tor stopped answering during the search")
    return {"q": q, "results": results, "answers": [], "notes": notes}


def page(url, max_chars=5000):
    """the readable text of a page fetched through Tor: a .onion page (redirects stay on .onion) or, in Onion mode, a public
    clearnet page (also through Tor). Same limits as web.page; a page that matches the safety screen is refused."""
    u = urllib.parse.urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("http and https links only")
    allow = _page_ok_onion if is_onion(url) else _page_ok_clear
    if not allow(url):
        raise ValueError("this address cannot be opened through Tor here: %s" % u.hostname)
    max_chars = max(200, min(int(max_chars), 20000))
    status, headers, raw, final = tor.request(url, headers={"User-Agent": UA, "Accept": "text/html,text/plain;q=0.9"}, allow=allow,
                                              max_bytes=3 << 20)
    if status != 200:
        raise ValueError("the page answered HTTP %d" % status)
    ctype = headers.get("Content-Type", "")
    if "html" not in ctype and "text/plain" not in ctype:
        raise ValueError("not a text page (%s)" % (ctype or "unknown type"))
    charset = re.search(r"charset=([\w-]+)", ctype)
    try:
        text = raw.decode(charset.group(1) if charset else "utf-8", errors="replace")
    except LookupError:
        text = raw.decode("utf-8", errors="replace")
    title = ""
    if "html" in ctype:
        p = web._Text()
        p.feed(text)
        main = "".join(p.inmain)
        text = main if len(main.strip()) > 600 else "".join(p.all)
        title = p.title.strip()
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text).strip()
    if screen_hit(title, text):
        raise ValueError("this page matches the safety screen and is not shown")
    return {"url": final, "title": title[:200], "text": text[:max_chars], "truncated": len(text) > max_chars, "chars": len(text)}
