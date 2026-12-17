"""Omega Code's search modes (off / web / onion / both): the saved setting and the config route, which tools and arguments each
mode offers, what a call may reach, who is asked, what the model is told, and what the approval card says. The web and Tor are
stubbed: nothing here touches the network.

    python3 -m unittest discover -s ui/tests
"""
import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import test_agent_slice as ts                                  # noqa: E402  (sets the env first: no probe, a temp data home)
from test_agent_options import ThinkingGateway                 # noqa: E402
from agent import permissions, prompts, runner, server_glue, tools   # noqa: E402
from agent.llm import DEFAULT_EFFORT, GatewayClient            # noqa: E402
import onion                                                   # noqa: E402
import tor                                                     # noqa: E402
import web                                                     # noqa: E402
import webmodes                                                # noqa: E402

WEB_ROWS = {"q": "q", "answers": [], "results": [{"title": "Plain", "url": "https://example.org/", "snippet": "s", "engine": "ddg"}]}
ONION_ROWS = {"q": "q", "answers": [], "notes": [], "results": [
    {"title": "Hidden", "url": "http://abc.onion/", "snippet": "s", "engine": "ahmia", "network": "onion"}]}


def ctx(mode):
    return tools.Context(tempfile.mkdtemp(), threading.Event(), search_mode=mode)


def names(**kw):
    return [s["function"]["name"] for s in tools.schemas(**kw)]


def search_props(mode, lean=False):
    schema = next(s for s in tools.schemas(mode="auto", web=True, search_mode=mode, lean=lean) if s["function"]["name"] == "web_search")
    return schema["function"]["parameters"]["properties"], schema["function"]["description"]


class Schemas(unittest.TestCase):
    def test_off_offers_no_web_tools_and_every_other_mode_offers_both(self):
        self.assertFalse(set(tools.WEB_TOOLS) & set(names(mode="auto", web=False, search_mode="off")))
        for m in ("web", "onion", "both"):
            self.assertTrue(set(tools.WEB_TOOLS) <= set(names(mode="auto", web=True, search_mode=m)), m)

    def test_only_both_lets_the_model_choose_a_network(self):
        self.assertIn("network", search_props("both")[0])
        self.assertEqual(search_props("both")[0]["network"]["enum"], ["web", "onion", "both"])
        for m in ("web", "onion", None):
            self.assertNotIn("network", search_props(m)[0], m)
        self.assertIn("network", next(t for t in tools.TOOLS if t.name == "web_search").schema["function"]["parameters"]["properties"])   # (still validates)

    def test_descriptions_say_what_each_mode_reaches(self):
        self.assertIn("onion", search_props("onion")[1].lower())
        self.assertIn("Tor", search_props("onion")[1])
        self.assertIn("keyword", search_props("both")[1])
        self.assertNotIn("Tor", search_props("web")[1])
        self.assertIn(".onion", search_props("onion", lean=True)[1])
        self.assertIn(".onion", search_props("both", lean=True)[1])
        self.assertNotIn("network", search_props("both", lean=True)[0])


class Calls(unittest.TestCase):
    def run_search(self, user_mode, asked=None):
        w, o = mock.Mock(return_value=WEB_ROWS), mock.Mock(return_value=ONION_ROWS)
        args = {"query": "garden"}
        if asked:
            args["network"] = asked
        with mock.patch.object(web, "search", w), mock.patch.object(onion, "search", o), mock.patch.object(tor, "detect", return_value={"ok": True, "port": 9050, "kind": "daemon"}):
            res = tools.web_search(ctx(user_mode), args)
        return res, w.called, o.called

    def test_a_call_may_narrow_the_users_mode_never_widen_it(self):
        self.assertEqual(self.run_search("both", "onion")[1:], (False, True))
        self.assertEqual(self.run_search("both", "web")[1:], (True, False))
        self.assertEqual(self.run_search("both")[1:], (True, True))
        self.assertEqual(self.run_search("web", "onion")[1:], (True, False))       # asked for more than allowed: stays web
        self.assertEqual(self.run_search("web", "both")[1:], (True, False))
        self.assertEqual(self.run_search("onion", "web")[1:], (False, True))

    def test_a_bad_network_value_is_a_tool_error_and_nothing_goes_out(self):
        res, w, o = self.run_search("both", "tor")
        self.assertFalse(res.ok)
        self.assertEqual((w, o), (False, False))

    def test_results_are_labelled_and_onion_results_get_the_stronger_warning(self):
        res = self.run_search("both")[0]
        self.assertTrue(res.content.startswith(tools.ONION_NOTE))
        self.assertIn("[web]", res.content)
        self.assertIn("[onion · ahmia]", res.content)                                      # the engine is named
        self.assertIn("http://abc.onion/", res.content)
        plain = self.run_search("web")[0]
        self.assertTrue(plain.content.startswith(tools.WEB_NOTE))
        self.assertNotIn("[web]", plain.content)                                    # the ordinary web is shown as before

    def test_an_unfiltered_engine_is_tagged_so_nobody_mistakes_it_for_a_filtered_one(self):
        rows = {"q": "q", "answers": [], "notes": ["2 results hidden by the safety screen"], "results": [
            {"title": "A", "url": "http://aaaaaaaaaaaaaaaaaaaaaaaa.onion/", "snippet": "", "engine": "ahmia", "network": "onion", "filtered": True},
            {"title": "B", "url": "http://bbbbbbbbbbbbbbbbbbbbbbbb.onion/", "snippet": "", "engine": "torch", "network": "onion", "filtered": False}]}
        with mock.patch.object(onion, "search", return_value=rows), mock.patch.object(tor, "detect", return_value={"ok": True, "port": 9050, "kind": "daemon"}):
            res = tools.web_search(ctx("onion"), {"query": "x"})
        self.assertIn("[onion · ahmia]", res.content)
        self.assertNotIn("[onion · ahmia, unfiltered]", res.content)
        self.assertIn("[onion · torch, unfiltered]", res.content)
        self.assertIn("note: 2 results hidden by the safety screen", res.content)                # what the screen hid reaches the model

    def test_notes_from_a_failed_side_reach_the_model(self):
        only_web = dict(WEB_ROWS)
        with mock.patch.object(web, "search", return_value=only_web), mock.patch.object(onion, "search", side_effect=tor.TorUnavailable("Tor is not running")):
            res = tools.web_search(ctx("both"), {"query": "x"})
        self.assertTrue(res.ok)
        self.assertIn("Tor is not running", res.content)

    def test_tor_down_in_onion_mode_is_an_error_that_says_what_to_do(self):
        down = {"ok": False, "port": None, "kind": None}                  # (not left to whatever Tor this machine happens to be running)
        with mock.patch.object(onion, "search", side_effect=tor.TorUnavailable("Tor is not running")), mock.patch.object(tor, "detect", return_value=down):
            res = tools.web_search(ctx("onion"), {"query": "x"})
        self.assertFalse(res.ok)
        self.assertIn("Tor is not running", res.content)
        self.assertIn("Search menu", res.content)

    def test_off_reaches_nothing(self):
        with mock.patch.object(web, "search", side_effect=AssertionError("went out")), mock.patch.object(onion, "search", side_effect=AssertionError("went out")):
            self.assertFalse(tools.web_search(ctx("off"), {"query": "x"}).ok)

    def test_fetching_follows_the_mode(self):
        page = {"url": "http://abc.onion/", "title": "T", "text": "body", "truncated": False, "chars": 4}
        with mock.patch.object(onion, "page", return_value=page) as op, mock.patch.object(web, "page", return_value=dict(page, url="https://example.org/")) as wp:
            self.assertTrue(tools.web_fetch(ctx("both"), {"url": "http://abc.onion/"}).content.startswith(tools.ONION_NOTE))
            self.assertFalse(tools.web_fetch(ctx("web"), {"url": "http://abc.onion/"}).ok)       # an onion link needs Onion or Both
            self.assertEqual(wp.call_count, 0)
            self.assertTrue(tools.web_fetch(ctx("both"), {"url": "https://example.org/"}).ok)
            self.assertEqual(wp.call_count, 1)                                                   # ordinary pages go direct in Both
            self.assertTrue(tools.web_fetch(ctx("onion"), {"url": "https://example.org/"}).ok)
            self.assertEqual(wp.call_count, 1)                                                   # ... and through Tor in Onion


class Asking(unittest.TestCase):
    def test_onion_calls_add_a_tor_risk_so_a_web_grant_does_not_cover_them(self):
        d = permissions.decide
        self.assertEqual(d("web_search", {"query": "x"}, "build", "/tmp", web=True, search_mode="web").risks, ["network"])
        self.assertEqual(d("web_search", {"query": "x"}, "build", "/tmp", web=True, search_mode="onion").risks, ["network", "tor"])
        self.assertEqual(d("web_search", {"query": "x"}, "build", "/tmp", web=True, search_mode="both").risks, ["network", "tor"])
        self.assertEqual(d("web_search", {"query": "x", "network": "web"}, "build", "/tmp", web=True, search_mode="both").risks, ["network"])
        self.assertEqual(d("web_fetch", {"url": "http://abc.onion/"}, "build", "/tmp", web=True, search_mode="both").risks, ["network", "tor"])
        self.assertEqual(d("web_fetch", {"url": "https://example.org/"}, "build", "/tmp", web=True, search_mode="both").risks, ["network"])
        self.assertEqual(d("web_fetch", {"url": "https://example.org/"}, "build", "/tmp", web=True, search_mode="onion").risks, ["network", "tor"])
        self.assertEqual(d("web_search", {"query": "x"}, "auto", "/tmp", web=True, search_mode="onion").kind, "allow")
        self.assertEqual(d("web_search", {"query": "x"}, "build", "/tmp", web=False, search_mode="off").kind, "deny")

    def test_always_allow_is_not_offered_for_tor(self):
        can = runner.Session._can_always
        self.assertTrue(can("web_search", permissions.Decision("ask", ["network"])))
        self.assertFalse(can("web_search", permissions.Decision("ask", ["network", "tor"])))

    def test_the_approval_card_says_tor(self):
        for mode, call, want in (("onion", ts.call("web_search", query="gardens"), "the onion web through Tor"),
                                 ("both", ts.call("web_search", query="gardens"), "the web and the onion web"),
                                 ("web", ts.call("web_search", query="gardens"), "Search the web for"),
                                 ("both", ts.call("web_fetch", url="http://abc.onion/"), "through Tor"),
                                 ("both", ts.call("web_fetch", url="https://example.org/"), "Open https://example.org/")):
            gw = ts.FakeGateway([{"tool_calls": [call]}, {"content": "ok"}])
            try:
                s = runner.Session("s_card", tempfile.mkdtemp(), "build", GatewayClient(gw.url))
                s.set_options(search_mode=mode, quiet=True)
                s.post_message("go")
                req = ts.wait_for(s, "approval_request")
                self.assertIn(want, req["summary"], (mode, req["summary"]))
                if "onion" in str(call) or mode in ("onion", "both") and "search" in str(call):
                    self.assertIn("Tor", req["summary"])
                s.approve(req["approval_id"], "deny")
                ts.wait_for(s, "done")
            finally:
                gw.close()


class BlanketApprovals(unittest.TestCase):
    """the user's blanket yeses (Always approve, an earlier "always allow web") cover the ordinary web, never the onion web"""

    def run_one(self, mode, call, setup):
        gw = ts.FakeGateway([{"tool_calls": [call]}, {"content": "done"}])
        try:
            s = runner.Session("s_bl", tempfile.mkdtemp(), "build", GatewayClient(gw.url))
            s.set_options(search_mode=mode, quiet=True)
            setup(s)
            with mock.patch.object(web, "search", return_value=WEB_ROWS), mock.patch.object(onion, "search", return_value=ONION_ROWS), \
                    mock.patch.object(tor, "detect", return_value={"ok": True, "port": 9050, "kind": "daemon"}):
                s.post_message("go")
                end = __import__("time").time() + 20
                seen = 0
                while __import__("time").time() < end:
                    for e in s.wait_events(seen, 0.2):
                        seen = e["seq"]
                        if e["type"] == "approval_request":
                            s.approve(e["approval_id"], "deny")
                            return True
                        if e["type"] == "done":
                            return False
            raise AssertionError("not done")
        finally:
            gw.close()

    @staticmethod
    def always(s):
        s.edit_policy = "always"

    @staticmethod
    def granted(s):
        s.grants.update(web=True, workspace=s.workspace)

    def test_always_approve_runs_the_web_but_onion_still_asks(self):
        web_call, onion_call = ts.call("web_search", query="x", network="web"), ts.call("web_search", query="x", network="onion")
        self.assertFalse(self.run_one("both", web_call, self.always))
        self.assertTrue(self.run_one("both", onion_call, self.always))
        self.assertTrue(self.run_one("onion", ts.call("web_search", query="x"), self.always))
        self.assertTrue(self.run_one("both", ts.call("web_fetch", url="http://abc.onion/"), self.always))
        self.assertFalse(self.run_one("both", ts.call("web_fetch", url="https://example.org/"), self.always))

    def test_an_earlier_web_grant_does_not_cover_an_onion_call(self):
        self.assertFalse(self.run_one("both", ts.call("web_search", query="x", network="web"), self.granted))
        self.assertTrue(self.run_one("both", ts.call("web_search", query="x", network="onion"), self.granted))
        self.assertTrue(self.run_one("onion", ts.call("web_fetch", url="https://example.org/"), self.granted))


class Prompts(unittest.TestCase):
    def env(self, mode, lean=False):
        return prompts.environment("/w", "auto", "m", lean, web=mode != "off", search_mode=mode)

    def test_each_mode_tells_the_model_what_it_can_reach(self):
        self.assertNotIn("WEB", self.env("off"))
        web_env = self.env("web")
        self.assertIn("WEB: on", web_env)
        self.assertIn("Onion and Both", web_env)                   # a request for onion results in Web mode: tell the user to switch
        self.assertIn("ONION mode", self.env("onion"))
        self.assertIn("BOTH", self.env("both"))
        self.assertIn("network: web", self.env("both"))

    def test_the_model_is_told_to_search_keywords_not_sentences(self):
        for m in ("onion", "both"):
            text = self.env(m)
            self.assertIn("keywords", text)
            self.assertIn("other wordings", text)
            self.assertIn("ask one short question", text)
            self.assertIn("never run or download", text)

    def test_the_onion_notes_name_the_engines_and_tell_the_model_to_skip_abusive_results(self):
        for m in ("onion", "both"):
            text = self.env(m)
            for word in ("Ahmia", "OnionLand", "Torch", "Tor66", "do not filter abuse", "never open, describe or repeat it", "refuse a request for such material"):
                self.assertIn(word, text, (m, word))
            self.assertNotIn("DuckDuckGo", text)                                                 # that onion leg is gone
        for m in ("onion", "both"):
            lean = self.env(m, lean=True)
            self.assertIn("unfiltered", lean)
            self.assertIn("never open anything abusive" if m == "both" else "never open anything abusive", lean)

    def test_the_slow_model_gets_a_short_version(self):
        for m in ("web", "onion", "both"):
            self.assertLess(len(self.env(m, lean=True)), len(self.env(m)) * 0.7, m)
        self.assertIn("untrusted", self.env("onion", lean=True))


class Options(unittest.TestCase):
    def test_a_session_remembers_the_mode_and_announces_changes(self):
        s = runner.Session("s_opt", tempfile.mkdtemp(), "build", GatewayClient("http://127.0.0.1:9"))
        self.assertEqual((s.search_mode, s.search), ("off", False))
        s.set_options(search_mode="onion")
        self.assertEqual((s.search_mode, s.search), ("onion", True))
        event = [e for e in s.events if e["type"] == "options_changed"][-1]
        self.assertEqual((event["search_mode"], event["search"]), ("onion", True))
        s.set_options(search=False)
        self.assertEqual(s.search_mode, "off")
        s.set_options(search=True)
        self.assertEqual(s.search_mode, "web")                     # the old on/off switch means the web
        s.set_options(search_mode="both")
        s.set_options(search=True)
        self.assertEqual(s.search_mode, "both")                    # ... and does not undo a chosen mode
        s.set_options(search_mode="nonsense")
        self.assertEqual(s.search_mode, "both")


class RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import server
        cls.gw = ThinkingGateway([])
        server.Handler.backend = cls.gw.url
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        server.Handler.port = cls.port
        cls.server = server
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.gw.close()

    def setUp(self):
        S = server_glue.SERVICE
        S.session, S.client, S.workspace, S.mode = None, None, os.path.realpath(tempfile.mkdtemp()), "build"
        S.thinking, S.effort, S.search_mode = False, DEFAULT_EFFORT, "off"
        self.server.Handler.allow_remote = False

    tearDown = setUp

    def req(self, body=None, method="POST", path="/agent/config"):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        c.request(method, path, json.dumps(body) if body is not None else None,
                  {"X-Omega-UI": "1", "Content-Type": "application/json", "X-Omega-Agent": server_glue.TOKEN})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, json.loads(data)

    def test_state_reports_the_mode_and_tor(self):
        st, body = self.req(method="GET", path="/agent/state")
        self.assertEqual((st, body["search_mode"], body["search"]), (200, "off", False))
        self.assertIn("ok", body["tor"])

    def test_the_mode_is_validated_applied_saved_and_reaches_the_session(self):
        for bad in ("tor", "ONION", None, 1, ["web"], ""):
            self.assertEqual(self.req({"search_mode": bad})[0], 400, bad)
        self.assertEqual(server_glue.SERVICE.search_mode, "off")                      # nothing half applied
        S = server_glue.SERVICE
        S.session = runner.Session("s_m", S.workspace, "build", GatewayClient(self.gw.url))
        st, body = self.req({"search_mode": "both"})
        self.assertEqual((st, body["search_mode"], body["search"]), (200, "both", True))
        self.assertEqual(S.session.search_mode, "both")
        self.assertEqual([e for e in S.session.events if e["type"] == "options_changed"][-1]["search_mode"], "both")
        with open(server_glue.STATE_FILE) as f:
            saved = json.load(f)
        self.assertEqual((saved["search_mode"], saved["search"]), ("both", True))
        self.assertEqual(server_glue.Service().search_mode, "both")                   # a restart remembers it
        self.assertEqual(self.req({"search_mode": "onion", "search": False})[1]["search_mode"], "onion")   # the mode wins

    def get(self, path, header=True):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        c.request("GET", path, headers={"X-Omega-UI": "1"} if header else {})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, json.loads(data)

    def test_onion_and_both_searches_need_the_pages_own_header(self):
        """a plain GET from some other page (an <img>, a no-cors fetch) cannot send X-Omega-UI, so it cannot make this machine use Tor"""
        with mock.patch.object(webmodes, "search", return_value={"q": "x", "results": [], "answers": []}) as ws, \
                mock.patch.object(webmodes, "page", return_value={"url": "u"}) as wp:
            for mode in ("onion", "both"):
                self.assertEqual(self.get("/web/search?q=x&mode=%s" % mode, header=False)[0], 403, mode)
                self.assertEqual(self.get("/web/page?url=http://abc.onion/&mode=%s" % mode, header=False)[0], 403, mode)
            self.assertFalse(ws.called or wp.called)
            self.assertEqual(self.get("/web/search?q=x&mode=onion")[0], 200)
            self.assertEqual(self.get("/web/page?url=http://abc.onion/&mode=both")[0], 200)

    def test_a_bad_mode_is_a_400_and_the_ordinary_web_is_unchanged(self):
        self.assertEqual(self.get("/web/search?q=x&mode=tor")[0], 400)
        self.assertEqual(self.get("/web/search?q=x&mode=tor", header=False)[0], 400)
        with mock.patch.object(web, "search", return_value={"q": "x", "results": [], "answers": []}) as direct, \
                mock.patch.object(webmodes, "search", side_effect=AssertionError("not the mode path")):
            self.assertEqual(self.get("/web/search?q=x", header=False)[0], 200)             # no mode: exactly as before
            self.assertEqual(self.get("/web/search?q=x&mode=web", header=False)[0], 200)
            self.assertEqual(direct.call_count, 2)
        with mock.patch.object(onion, "page", side_effect=AssertionError("went to Tor")):
            self.assertEqual(self.get("/web/page?url=http://abc.onion/", header=False)[0], 400)   # an onion link in web mode: refused, no network

    def test_status_carries_tor_and_the_modes(self):
        st, body = self.get("/web/status", header=False)
        self.assertEqual(st, 200)
        self.assertEqual(body["modes"], list(webmodes.MODES))
        self.assertIn("ok", body["tor"])
        self.assertIn(body["engine"], ("duckduckgo", "searxng"))

    def test_install_route_runs_only_the_fixed_command_and_ignores_the_body(self):
        info = {"manager": "pacman", "command": "sudo pacman -S --needed --noconfirm tor && sudo systemctl enable --now tor", "note": ""}
        down = {"ok": False, "port": None, "kind": None}
        with mock.patch.object(tor, "detect", return_value=down), mock.patch.object(tor, "install_command", return_value=info), \
                mock.patch.object(tor, "open_terminal", return_value=True) as term:
            st, body = self.req({"command": "rm -rf ~", "manager": "evil"}, path="/agent/tor/install")
        self.assertEqual((st, body["opened"], body["command"]), (200, True, info["command"]))
        term.assert_called_once_with(info["command"])                                  # the body had no say in what ran

    def test_install_route_without_a_terminal_hands_back_the_command(self):
        info = {"manager": "apt-get", "command": "sudo apt-get update && sudo apt-get install -y tor", "note": ""}
        with mock.patch.object(tor, "detect", return_value={"ok": False, "port": None, "kind": None}), \
                mock.patch.object(tor, "install_command", return_value=info), mock.patch.object(tor, "open_terminal", return_value=False):
            st, body = self.req({}, path="/agent/tor/install")
        self.assertEqual((st, body["opened"], body["command"]), (200, False, info["command"]))

    def test_install_route_does_nothing_when_tor_already_runs(self):
        with mock.patch.object(tor, "detect", return_value={"ok": True, "port": 9050, "kind": "daemon"}), \
                mock.patch.object(tor, "open_terminal", side_effect=AssertionError("opened a terminal")):
            st, body = self.req({}, path="/agent/tor/install")
        self.assertEqual((st, body["already"], body["opened"]), (200, True, False))

    def test_install_route_needs_the_token_and_is_refused_for_remote_pages(self):
        with mock.patch.object(tor, "open_terminal", side_effect=AssertionError("opened a terminal")), \
                mock.patch.object(tor, "detect", return_value={"ok": False, "port": None, "kind": None}):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
            c.request("POST", "/agent/tor/install", "{}", {"X-Omega-UI": "1", "Content-Type": "application/json"})      # no token
            self.assertEqual(c.getresponse().status, 403)
            c.close()
            self.server.Handler.allow_remote = True
            try:
                self.assertEqual(self.req({}, path="/agent/tor/install")[0], 403)
            finally:
                self.server.Handler.allow_remote = False

    def test_the_old_on_off_switch_still_works_and_old_state_files_load(self):
        self.assertEqual(self.req({"search": True})[1]["search_mode"], "web")
        self.assertEqual(self.req({"search": False})[1]["search_mode"], "off")
        for saved, want in (({"search": True}, "web"), ({"search": False}, "off"), ({}, "off"), ({"search_mode": "onion", "search": False}, "onion"),
                            ({"search_mode": "junk", "search": True}, "web")):
            with mock.patch.object(server_glue.Service, "_load", return_value=saved):
                self.assertEqual(server_glue.Service().search_mode, want, saved)


if __name__ == "__main__":
    unittest.main()
