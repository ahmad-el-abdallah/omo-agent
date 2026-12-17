"""The search mode: off, web, onion or both. One place decides which network a search or a page may use, so the chat page and
Omega Code behave the same.

- web   ordinary search and pages, direct (web.py, its address guard untouched)
- onion everything through Tor: the onion search engines (onion.py), pages through Tor, no direct connection at all
- both  web results and onion results together, each result labelled with its network

A .onion page is opened only in onion or both mode. Without a running Tor the onion side fails with a plain message and never
falls back to a direct connection. Standard library only."""
import time

import onion
import tor
import web

MODES = ("off", "web", "onion", "both")
ONION_WAIT = 45.0          # seconds Both waits for the onion side; the web results are returned without it after that


def check(mode, default="web"):
    """the mode as a string from MODES; ValueError for anything else (a missing mode means `default`)"""
    if mode is None or mode == "":
        return default
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("mode must be one of: %s" % ", ".join(MODES))
    return mode


def from_legacy(value):
    """an old saved `search: true/false` as a mode"""
    return "web" if value else "off"


def narrow(allowed, asked):
    """the network a single call may use: what the model asked for, never wider than what the user allowed.
    ('both' allows web, onion or both; 'web' and 'onion' allow only themselves; asking for nothing means the allowed mode)"""
    allowed, asked = check(allowed), check(asked, allowed)
    if allowed == "off":
        return "off"
    if allowed == "both" or asked == allowed:
        return asked
    return allowed


def status():
    """web.status() plus Tor: what the pages need to draw the mode menu"""
    out = dict(web.status())
    out["tor"] = tor.status()
    out["modes"] = list(MODES)
    return out


def _tag(res, network):
    for r in res.get("results", []):
        r.setdefault("network", network)
    return res


def search(q, n=6, mode="web"):
    """{"q", "results", "answers", "notes"?}: results from the networks `mode` allows, each carrying "network" """
    mode = check(mode)
    if mode == "off":
        raise ValueError("search is off")
    if mode == "web":
        return _tag(web.search(q, n), "web")
    if mode == "onion":
        return onion.search(q, n)
    jobs, errors = {}, []
    jobs["web"] = tor.run_async(web.search, q, n)                   # Tor is slow: both sides start together, neither waits for the other
    jobs["onion"] = tor.run_async(onion.search, q, n)
    merged = {"q": (q or "").strip()[:400], "results": [], "answers": [], "notes": []}
    started = time.monotonic()
    for name in ("web", "onion"):
        try:
            wait = None if name == "web" else max(0.1, ONION_WAIT - (time.monotonic() - started))
            res = jobs[name](wait)
        except TimeoutError as e:
            if name == "onion" and str(e) == "timed out" and wait is not None:
                errors.append(e)
                merged["notes"].append("Onion search timed out after %d s: these are the web results only" % ONION_WAIT)
                continue
            errors.append(e)
            merged["notes"].append("%s search failed: %s" % ("Web" if name == "web" else "Onion", e))
            continue
        except Exception as e:   # noqa: BLE001 - one side failing leaves the other
            errors.append(e)
            merged["notes"].append("%s search failed: %s" % ("Web" if name == "web" else "Onion", e))
            continue
        merged["answers"] += res.get("answers", [])
        merged["notes"] += res.get("notes", [])
        merged["results"] += _tag(res, name)["results"]
    if len(errors) == 2:
        raise RuntimeError("; ".join(merged["notes"]))
    return merged


def page(url, max_chars=5000, mode="web"):
    """the readable text of one page, fetched the way `mode` allows"""
    mode = check(mode)
    if mode == "off":
        raise ValueError("search is off")
    if onion.is_onion(url):
        if mode not in ("onion", "both"):
            raise ValueError(".onion pages need the Onion or Both search mode")
        return onion.page(url, max_chars)
    if mode == "onion":
        return onion.page(url, max_chars)               # through Tor as well: Onion mode never connects directly
    return web.page(url, max_chars)
