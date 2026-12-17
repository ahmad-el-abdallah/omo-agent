"""Search modes (off / web / onion / both): the SOCKS5 client, Tor detection, onion address rules, the Ahmia
parsers, the page fetch through Tor, and which network each mode may use. A fake SOCKS5 server stands in for Tor, so nothing
here needs Tor or the internet.

    python3 -m unittest discover -s ui/tests
"""
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import model_profiles   # noqa: E402
import onion        # noqa: E402
import tor          # noqa: E402
import web          # noqa: E402
import webmodes     # noqa: E402


class FakeSocks:
    """a SOCKS5 server that records every (host, port, address type) it is asked for and answers each host from `sites`:
    {host: raw HTTP response bytes}, or {host: int} for a SOCKS error reply code"""

    def __init__(self, sites):
        self.sites, self.asked, self.requests = sites, [], []
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(8)
        self.port = self.srv.getsockname()[1]
        self.stop = False
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while not self.stop:
            try:
                c, _ = self.srv.accept()
            except OSError:
                return
            threading.Thread(target=self.serve, args=(c,), daemon=True).start()

    def serve(self, c):
        def need(n):
            b = b""
            while len(b) < n:
                d = c.recv(n - len(b))
                if not d:
                    raise EOFError
                b += d
            return b
        try:
            c.settimeout(5)
            if need(3) != b"\x05\x01\x00":
                return
            c.sendall(b"\x05\x00")
            head = need(4)
            atyp = head[3]
            host = need(need(1)[0]).decode() if atyp == 3 else "?"
            port = int.from_bytes(need(2), "big")
            self.asked.append((host, port, atyp))
            site = self.sites.get(host)
            if isinstance(site, int):
                c.sendall(bytes([5, site, 0, 1]) + b"\x00" * 6)
                return
            if site is None:
                c.sendall(b"\x05\x04\x00\x01" + b"\x00" * 6)
                return
            c.sendall(b"\x05\x00\x00\x01" + b"\x00" * 6)
            req = b""
            while b"\r\n\r\n" not in req:
                d = c.recv(4096)
                if not d:
                    break
                req += d
            self.requests.append(req)
            body = site(req) if callable(site) else site
            c.sendall(body)
        except (EOFError, OSError):
            pass
        finally:
            c.close()

    def close(self):
        self.stop = True
        self.srv.close()


def http(body, ctype="text/html; charset=utf-8", status="200 OK", extra=""):
    b = body.encode() if isinstance(body, str) else body
    return ("HTTP/1.1 %s\r\nContent-Type: %s\r\nContent-Length: %d\r\n%sConnection: close\r\n\r\n" % (status, ctype, len(b), extra)).encode() + b


ARTICLE = "<html><head><title>Hidden wiki</title></head><body><main>" + ("<p>Real article text about gardening. </p>" * 40) + "</main></body></html>"

FIXTURES = os.path.join(HERE, "fixtures")      # trimmed copies of the real ahmia.fi pages (home form with its hidden field; three results for "debian")
AHMIA_HOME = open(os.path.join(FIXTURES, "ahmia_home.html")).read()
AHMIA_RESULTS = open(os.path.join(FIXTURES, "ahmia_results.html")).read()
ONIONLAND_RESULTS = open(os.path.join(FIXTURES, "onionland_results.html")).read()      # one paid row (placeholder), three organic rows, one with a badge word
TORCH_RESULTS = open(os.path.join(FIXTURES, "torch_results.html")).read()               # an ad row (placeholder) and three articles
TOR66_RESULTS = open(os.path.join(FIXTURES, "tor66_results.html")).read()
class TorCase(unittest.TestCase):
    def setUp(self):
        self.saved = (tor.PORTS, dict(tor.KIND), dict(tor._cache), model_profiles.CONFIG, list(onion.SCREEN_TERMS))
        tor._cache.update(at=0.0, val=None)
        self._cfgdir = tempfile.mkdtemp(prefix="onion-cfg-")
        model_profiles.CONFIG = os.path.join(self._cfgdir, "config.json")           # never the owner's ~/.config/omega-agent/config.json

    def tearDown(self):
        tor.PORTS, tor.KIND = self.saved[0], self.saved[1]
        tor._cache.update(self.saved[2])
        model_profiles.CONFIG = self.saved[3]
        onion.SCREEN_TERMS = tuple(self.saved[4])

    def config(self, **values):
        with open(model_profiles.CONFIG, "w") as f:
            json.dump(values, f)

    def fake(self, sites):
        s = FakeSocks(sites)
        self.addCleanup(s.close)
        tor.PORTS, tor.KIND = (s.port,), {s.port: "daemon"}
        tor._cache.update(at=0.0, val=None)
        return s


class OnionNames(unittest.TestCase):
    def test_the_last_label_decides(self):
        yes = ("http://abc.onion/x", "http://ABC.ONION:8080/", "abc.onion", "onion", "http://a.b.onion./p")
        no = ("http://evil.onion.example.com/", "http://onion.example.com", "http://example.com/x.onion", "http://notonion/")
        for u in yes:
            self.assertTrue(onion.is_onion(u), u)
        for u in no:
            self.assertFalse(onion.is_onion(u), u)

    def test_clearnet_names_through_tor_must_look_public(self):
        for h in ("example.com", "en.wikipedia.org"):
            self.assertTrue(onion._tor_public_name_ok(h), h)
        for h in ("localhost", "10.0.0.1", "127.0.0.1", "[::1]", "printer", "nas.local", "router.lan", "x.internal", "", "1.arpa"):
            self.assertFalse(onion._tor_public_name_ok(h), h)


class Socks(TorCase):
    def test_detect_needs_a_real_socks_greeting(self):
        s = self.fake({})
        self.assertEqual(tor.detect(force=True), {"ok": True, "port": s.port, "kind": "daemon"})
        dead = socket.socket()
        dead.bind(("127.0.0.1", 0))
        port = dead.getsockname()[1]
        dead.close()
        tor.PORTS = (port,)
        self.assertFalse(tor.detect(force=True)["ok"])

    def test_the_name_goes_to_tor_unresolved(self):
        s = self.fake({"abcdefghij.onion": http("hello", "text/plain")})
        status, headers, body, final = tor.request("http://abcdefghij.onion/x?y=1")
        self.assertEqual((status, body), (200, b"hello"))
        self.assertEqual(s.asked, [("abcdefghij.onion", 80, 3)])                # address type 3: a domain name, never a local lookup
        self.assertIn(b"GET /x?y=1 HTTP/1.1", s.requests[0])

    def test_socks_error_codes_are_explained(self):
        self.fake({"gone.onion": 0xF0})
        with self.assertRaises(OSError) as ctx:
            tor.request("http://gone.onion/")
        self.assertIn("descriptor not found", str(ctx.exception))

    def test_no_tor_is_an_error_never_a_direct_connection(self):
        tor.PORTS = ()
        tor._cache.update(at=0.0, val=None)
        with self.assertRaises(tor.TorUnavailable):
            tor.connect("abc.onion", 80)

    def test_redirects_are_checked_by_the_caller(self):
        s = self.fake({"a.onion": http("", status="302 Found", extra="Location: http://b.onion/next\r\n"),
                       "b.onion": http("arrived", "text/plain")})
        status, _, body, final = tor.request("http://a.onion/", allow=onion._page_ok_onion)
        self.assertEqual((status, body, final), (200, b"arrived", "http://b.onion/next"))
        s.sites["a.onion"] = http("", status="302 Found", extra="Location: http://example.com/\r\n")
        with self.assertRaises(ValueError):
            tor.request("http://a.onion/", allow=onion._page_ok_onion)
        self.assertNotIn("example.com", [h for h, _, _ in s.asked])             # the refused hop was never contacted


class Parsers(unittest.TestCase):
    def test_ahmia_results_hidden_field_and_redirect_link(self):
        rows, hidden = onion.parse_ahmia(AHMIA_RESULTS)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(onion.is_onion(r["url"]) for r in rows))
        self.assertEqual(rows[0]["title"], "Index of /debian Debian Archive")
        self.assertEqual(rows[0]["snippet"], "No description provided")
        self.assertTrue(rows[0]["url"].startswith("http://2s4yqjx5ul6okpp3f2gaunr2syex5jgbfpfvhxxbbjwnrsvbk5v3qbid.onion/debian/"))
        self.assertTrue(rows[0]["url"].endswith("?C=N&O=D"))                              # the address's own query string stays whole
        self.assertEqual(onion.parse_ahmia(AHMIA_HOME)[1], {"d38146": "353c81"})          # the hidden field the real form carries

    def test_a_redirect_link_with_a_percent_encoded_address_is_decoded(self):
        link = onion._ahmia_link("/search/redirect?search_term=x&redirect_url=http%3A%2F%2Fabc.onion%2Fp%3Fa%3D1", "https://ahmia.fi/")
        self.assertEqual(link, "http://abc.onion/p?a=1")
        self.assertEqual(onion._ahmia_link("http://x.onion/y", "https://ahmia.fi/"), "http://x.onion/y")

    def test_onionland_skips_paid_rows_and_never_uses_the_tracking_link(self):
        rows = onion.parse_onionland(ONIONLAND_RESULTS)
        titles = [r["title"] for r in rows]
        self.assertEqual(len(rows), 4)
        self.assertNotIn("Sponsored listing (placeholder)", titles)                        # data-category="sponsored-text"
        self.assertNotIn("http://sponsoredplaceholder.onion/", [r["url"] for r in rows])  # (its address looks like any onion address: only the paid marker excludes it)
        self.assertEqual(titles[0], "Lintian Tag: debian-watch-mangles-debian-version-improperly")
        self.assertTrue(rows[0]["url"].startswith("http://4ynqnnkbfkq327lqr4kfj2udaki224h4isbpjwj5tagxqcgzu7rv6oqd.onion/tags/"))
        self.assertTrue(all("/r?s=" not in r["url"] and onion.is_onion(r["url"]) for r in rows))   # the address shown, not OnionLand's redirect
        self.assertIn("Debian Reunion Hamburg 2023", rows[1]["snippet"])                   # <strong> tags are stripped from the text
        self.assertNotIn("<", rows[1]["snippet"])

    def test_onionland_takes_the_address_when_a_badge_word_stands_in_front_of_it(self):
        rows = onion.parse_onionland(ONIONLAND_RESULTS)
        self.assertEqual(rows[-1]["url"], "http://ftpfaudev4triw2vxiwzf4334e3mynz7osqgtozhbc77fixncqzbyoyd.onion/debian/")

    def test_a_result_without_an_onion_address_is_skipped(self):
        page = '<div class="result-block"><div class="title"><a data-category="text-result" href="/r?s=T">T</a></div><div class="link">no address here</div></div>'
        self.assertEqual(onion.parse_onionland(page), [])

    def test_torch_reads_articles_and_never_the_ad_row(self):
        rows = onion.parse_torch(TORCH_RESULTS)
        self.assertEqual([r["title"] for r in rows], ["Debian LEMP stack", "Cybersecurity: why Tails is usually a first choice / Blog / DeepWeb",
                                                      "View source for Main Page - Tor wiki"])
        self.assertTrue(rows[0]["url"].startswith("https://reycdxyc24gf7jrnwutzdn3smmweizedy7uojsa7ols6sflwu25ijoyd.onion/2018/"))
        self.assertIn("Nginx, MariaDB and PHP", rows[0]["snippet"])
        self.assertTrue(all("placeholder" not in r["url"] and "&#" not in r["url"] for r in rows))        # entities decoded, the ad row never read
        self.assertIn("action=edit", rows[2]["url"])

    def test_tor66_reads_only_the_title_rows_and_ignores_the_rest(self):
        rows = onion.parse_tor66(TOR66_RESULTS)
        self.assertEqual([r["title"] for r in rows], ["Debian Project Timeline - a timeline of the Debian Project", "Debian Reunion Hamburg 2023",
                                                      "Debian Reunion Hamburg 2022"])
        self.assertTrue(rows[0]["url"].startswith("http://ck2b4sppxizlsdj5cuwan6gdiee3fzrw6jlxep7htgy7euxa4m6uukid.onion"))
        self.assertEqual(rows[1]["snippet"], "Debian Reunion Hamburg 2023")
        stray = "<b><a href='https://example.com/'>Not onion</a></b><br>x<br><hr><b><a href='http://abc.onion/'>Fine</a></b><br>y<br>"
        self.assertEqual([r["title"] for r in onion.parse_tor66(stray)], ["Fine"])                       # a non-onion row cannot get in

    def test_every_parser_returns_nothing_for_an_unexpected_page(self):
        for fn in (onion.parse_onionland, onion.parse_torch, onion.parse_tor66):
            self.assertEqual(fn("<html><body>This browser is not supported.</body></html>"), [])


class OnionSearchAndPages(TorCase):
    ARTICLE_HOST = "abcdefghijklmnopqrstuvwxyz234567abcdefghijklmnopqrstuvwx.onion"

    def setUp(self):
        super().setUp()
        self.engines = {onion.AHMIA_ONION: lambda req: http(AHMIA_RESULTS if b"/search/?" in req else AHMIA_HOME),
                        onion.ONIONLAND_ONION: http(ONIONLAND_RESULTS), onion.TORCH_ONION: http(TORCH_RESULTS), onion.TOR66_ONION: http(TOR66_RESULTS),
                        self.ARTICLE_HOST: http(ARTICLE)}
        self.socks = self.fake(self.engines)

    def asked_hosts(self):
        return {h for h, _, _ in self.socks.asked}

    def test_every_engine_runs_and_their_results_are_taken_in_turn(self):
        res = onion.search("garden", 6)
        self.assertEqual([r["engine"] for r in res["results"]], ["ahmia", "onionland", "torch", "tor66", "ahmia", "onionland"])
        self.assertTrue(all(r["network"] == "onion" for r in res["results"]))
        self.assertEqual({r["engine"]: r["filtered"] for r in res["results"]}, {"ahmia": True, "onionland": False, "torch": False, "tor66": False})
        self.assertEqual(self.asked_hosts() & {onion.ONIONLAND_ONION, onion.TORCH_ONION, onion.TOR66_ONION, onion.AHMIA_ONION},
                         {onion.ONIONLAND_ONION, onion.TORCH_ONION, onion.TOR66_ONION, onion.AHMIA_ONION})

    def test_each_engine_gets_its_own_request_shape(self):
        onion.search("garden", 6)
        asked = b"\n".join(self.socks.requests)
        self.assertIn(b"GET /search?q=garden HTTP/1.1", asked)                              # OnionLand
        self.assertIn(b"GET /search?query=garden HTTP/1.1", asked)                         # Torch
        self.assertIn(b"GET /search?q=garden&sorttype=rel&page=1 HTTP/1.1", asked)         # Tor66
        self.assertIn(b"d38146=353c81", asked)                                             # Ahmia: its hidden form field goes back
        self.assertNotIn(b"/r?s=", asked)                                                   # OnionLand's click tracker is never followed
        self.assertNotIn(b"/ads/click", asked)

    def test_the_same_address_from_two_engines_is_listed_once(self):
        res = onion.search("garden", 10)
        urls = [r["url"].rstrip("/") for r in res["results"]]
        self.assertEqual(urls.count("http://ftpfaudev4triw2vxiwzf4334e3mynz7osqgtozhbc77fixncqzbyoyd.onion/debian"), 1)   # Ahmia and OnionLand both list it
        self.assertEqual(len(urls), len(set(urls)))

    def test_one_engine_failing_leaves_the_others(self):
        self.socks.sites[onion.TORCH_ONION] = 0x04                                         # "host unreachable" from the proxy
        res = onion.search("garden", 10)
        self.assertNotIn("torch", {r["engine"] for r in res["results"]})
        self.assertEqual({"ahmia", "onionland", "tor66"}, {r["engine"] for r in res["results"]})
        self.assertTrue(any(n.startswith("Torch:") for n in res["notes"]))

    def test_an_engine_that_returns_a_page_we_cannot_read_is_a_note(self):
        self.socks.sites[onion.TOR66_ONION] = http("<html><body>Sorry, your browser is not supported.</body></html>")
        res = onion.search("garden", 10)
        self.assertNotIn("tor66", {r["engine"] for r in res["results"]})
        self.assertIn("Tor66 found nothing for this query", res["notes"])

    def test_the_owner_chooses_the_engines_in_the_config(self):
        self.config(onion_engines=["ahmia", "TOR66"])                                      # names are not case sensitive
        res = onion.search("garden", 10)
        self.assertEqual({r["engine"] for r in res["results"]}, {"ahmia", "tor66"})
        self.assertFalse(self.asked_hosts() & {onion.ONIONLAND_ONION, onion.TORCH_ONION})  # the others were never contacted

    def test_all_engines_off_is_a_clear_error_and_junk_in_the_config_means_the_default(self):
        self.config(onion_engines=[])
        with self.assertRaises(ValueError) as ctx:
            onion.search("garden")
        self.assertIn("onion_engines", str(ctx.exception))
        for junk in ("ahmia", 7, None, {"a": 1}):
            self.config(onion_engines=junk)
            self.assertEqual(len(onion.enabled_engines()), 4, junk)
        self.config(onion_engines=["nonsense"])
        self.assertEqual(onion.enabled_engines(), ())

    def test_the_screen_drops_matching_results_and_says_how_many(self):
        onion.SCREEN_TERMS = ("zzplaceholder",)                                            # a neutral word: the real list is never used in tests
        self.config(onion_engines=["tor66"])
        self.socks.sites[onion.TOR66_ONION] = http(
            "<hr><b><a href='http://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.onion/'>A ZZPlaceholder page</a></b><br>fine<br>"
            "<hr><b><a href='http://bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.onion/'>Harmless</a></b><br>about zzplaceholdering words<br>"
            "<hr><b><a href='http://cccccccccccccccccccccccccccccccccccccccccccccccccccccccc.onion/zzplaceholder'>Url only</a></b><br>fine<br><hr>")
        res = onion.search("garden", 10)
        self.assertEqual([r["title"] for r in res["results"]], ["Harmless"])                # whole words only: "zzplaceholdering" is not a match
        self.assertIn("2 results hidden by the safety screen", res["notes"])               # title match and address match

    def test_the_screen_matches_whole_words_and_the_default_list_is_not_empty(self):
        onion.SCREEN_TERMS = ("zzplaceholder", "two words")
        self.assertTrue(onion.screen_hit("A ZZPLACEHOLDER."))
        self.assertTrue(onion.screen_hit("about Two  Words here"))                          # any white space between the words
        self.assertTrue(onion.screen_hit("a page that says two\nwords across a line break"))    # page text keeps its line breaks
        self.assertFalse(onion.screen_hit("zzplaceholders", "xzzplaceholder", "zz placeholder"))
        onion.SCREEN_TERMS = ()
        self.assertFalse(onion.screen_hit("anything"))
        onion.SCREEN_TERMS = tuple(self.saved[4])
        self.assertTrue(len(onion.SCREEN_TERMS) >= 5)
        self.assertFalse(onion.screen_hit("Debian Reunion Hamburg 2023", "Lintian Tag", "Tor wiki Main Page"))    # the real fixtures pass

    def test_a_page_that_matches_the_screen_is_refused(self):
        onion.SCREEN_TERMS = ("zzplaceholder",)
        self.socks.sites[self.ARTICLE_HOST] = http("<html><title>x</title><body><main>" + ("<p>A page with zzplaceholder inside. </p>" * 40) + "</main></body></html>")
        with self.assertRaises(ValueError) as ctx:
            onion.page("http://%s/" % self.ARTICLE_HOST, 500)
        self.assertIn("safety screen", str(ctx.exception))

    def test_tor_up_but_the_engines_failing_is_not_called_a_tor_problem(self):
        self.socks.sites.clear()                                                           # every host: "host unreachable" from the proxy
        res = onion.search("garden")
        self.assertEqual(res["results"], [])
        self.assertTrue(any(n.startswith("Ahmia:") for n in res["notes"]))                 # said plainly, as notes, not as "Tor is not running"
        self.assertTrue(any(n.startswith("OnionLand:") for n in res["notes"]))

    def test_search_without_tor_fails_closed(self):
        tor.PORTS = ()
        tor._cache.update(at=0.0, val=None)
        with self.assertRaises(tor.TorUnavailable):
            onion.search("garden")

    def test_an_onion_page_is_read_as_text(self):
        res = onion.page("http://%s/" % self.ARTICLE_HOST, 500)
        self.assertEqual(res["title"], "Hidden wiki")
        self.assertIn("Real article text", res["text"])
        self.assertTrue(res["truncated"])

    def test_downloads_and_error_pages_are_refused(self):
        host = "files.onion"
        self.socks.sites[host] = http(b"\x00\x01", "application/zip")
        with self.assertRaises(ValueError):
            onion.page("http://%s/a.zip" % host)
        self.socks.sites[host] = http("nope", "text/html", status="404 Not Found")
        with self.assertRaises(ValueError):
            onion.page("http://%s/" % host)

    def test_a_private_or_local_address_is_never_sent_to_tor(self):
        for u in ("http://127.0.0.1:8100/health", "http://localhost/", "http://10.0.0.5/", "http://nas.local/", "ftp://x.onion/"):
            with self.assertRaises(ValueError):
                onion.page(u)
        self.assertEqual(self.socks.asked, [])


class Modes(unittest.TestCase):
    def test_mode_validation_and_legacy_values(self):
        self.assertEqual([webmodes.check(m) for m in webmodes.MODES], list(webmodes.MODES))
        self.assertEqual(webmodes.check(None), "web")
        for bad in ("tor", "ONION", 1, ["web"], "web "):
            with self.assertRaises(ValueError):
                webmodes.check(bad)
        self.assertEqual((webmodes.from_legacy(True), webmodes.from_legacy(False)), ("web", "off"))

    def test_a_call_can_narrow_the_users_mode_but_never_widen_it(self):
        n = webmodes.narrow
        self.assertEqual(n("both", "onion"), "onion")
        self.assertEqual(n("both", None), "both")
        self.assertEqual(n("web", "onion"), "web")
        self.assertEqual(n("web", "both"), "web")
        self.assertEqual(n("onion", "web"), "onion")
        self.assertEqual(n("off", "both"), "off")

    def test_off_refuses_everything(self):
        with self.assertRaises(ValueError):
            webmodes.search("x", 3, "off")
        with self.assertRaises(ValueError):
            webmodes.page("https://example.com/", 500, "off")

    def test_onion_pages_need_onion_or_both(self):
        with mock.patch.object(onion, "page", return_value={"url": "u"}) as page:
            with self.assertRaises(ValueError):
                webmodes.page("http://abc.onion/", 500, "web")
            self.assertFalse(page.called)
            self.assertEqual(webmodes.page("http://abc.onion/", 500, "both"), {"url": "u"})
            self.assertEqual(webmodes.page("http://abc.onion/", 500, "onion"), {"url": "u"})

    def test_clearnet_pages_go_direct_in_web_and_both_and_through_tor_in_onion(self):
        with mock.patch.object(web, "page", return_value={"via": "direct"}), mock.patch.object(onion, "page", return_value={"via": "tor"}):
            self.assertEqual(webmodes.page("https://example.com/", 500, "web")["via"], "direct")
            self.assertEqual(webmodes.page("https://example.com/", 500, "both")["via"], "direct")
            self.assertEqual(webmodes.page("https://example.com/", 500, "onion")["via"], "tor")

    def test_both_merges_labelled_results_and_survives_one_side_failing(self):
        w = {"q": "q", "results": [{"title": "W", "url": "https://w.example/", "snippet": "", "engine": "duckduckgo"}], "answers": []}
        o = {"q": "q", "results": [{"title": "O", "url": "http://o.onion/", "snippet": "", "engine": "ahmia", "network": "onion"}],
             "answers": [], "notes": []}
        with mock.patch.object(web, "search", return_value=w), mock.patch.object(onion, "search", return_value=o):
            res = webmodes.search("q", 6, "both")
            self.assertEqual([(r["title"], r["network"]) for r in res["results"]], [("W", "web"), ("O", "onion")])
        with mock.patch.object(web, "search", return_value=w), mock.patch.object(onion, "search", side_effect=tor.TorUnavailable("Tor is not running")):
            res = webmodes.search("q", 6, "both")
            self.assertEqual([r["network"] for r in res["results"]], ["web"])
            self.assertIn("Tor is not running", " ".join(res["notes"]))
        with mock.patch.object(web, "search", side_effect=OSError("offline")), mock.patch.object(onion, "search", side_effect=tor.TorUnavailable("no tor")):
            with self.assertRaises(RuntimeError):
                webmodes.search("q", 6, "both")

    def test_both_returns_the_web_results_when_the_onion_side_is_slow(self):
        import time
        w = {"q": "q", "results": [{"title": "W", "url": "https://w.example/", "snippet": "", "engine": "ddg"}], "answers": []}
        with mock.patch.object(web, "search", return_value=w), mock.patch.object(onion, "search", side_effect=lambda *a: time.sleep(3)), \
                mock.patch.object(webmodes, "ONION_WAIT", 0.3):
            t0 = time.time()
            res = webmodes.search("q", 6, "both")
        self.assertLess(time.time() - t0, 1.5)                                     # did not wait for the slow Tor request
        self.assertEqual([r["network"] for r in res["results"]], ["web"])
        self.assertIn("timed out", " ".join(res["notes"]))

    def test_web_mode_never_reaches_tor(self):
        with mock.patch.object(web, "search", return_value={"q": "q", "results": [], "answers": []}), \
                mock.patch.object(onion, "search", side_effect=AssertionError("tor used")):
            webmodes.search("q", 3, "web")


class Installing(unittest.TestCase):
    def test_commands_come_from_the_table_only(self):
        for manager, word in (("pacman", "pacman -S"), ("apt-get", "apt-get install"), ("dnf", "dnf install"), ("zypper", "zypper")):
            with mock.patch("tor.shutil.which", side_effect=lambda x, m=manager: "/usr/bin/" + x if x == m else None), \
                    mock.patch("tor._systemd", return_value=True):
                info = tor.install_command()
                self.assertEqual(info["manager"], manager)
                self.assertIn(word, info["command"])
                self.assertTrue(info["command"].endswith("sudo systemctl enable --now tor"))

    def test_no_systemd_and_unknown_distributions_are_said_plainly(self):
        with mock.patch("tor.shutil.which", side_effect=lambda x: "/usr/bin/pacman" if x == "pacman" else None), mock.patch("tor._systemd", return_value=False):
            info = tor.install_command()
            self.assertNotIn("systemctl", info["command"])
            self.assertIn("start Tor yourself", info["note"])
        with mock.patch("tor.shutil.which", return_value=None):
            info = tor.install_command()
            self.assertEqual(info["command"], "")
            self.assertIn("9150", info["note"])

    def test_no_terminal_without_a_display(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(tor.open_terminal("sudo true"))
        self.assertFalse(tor.open_terminal(""))


if __name__ == "__main__":
    unittest.main()
