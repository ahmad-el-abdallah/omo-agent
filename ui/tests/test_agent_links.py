"""A shortened .onion address in the model's text is put back whole, when exactly one known address fits."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tempfile  # noqa: E402
from agent import links, runner  # noqa: E402
from agent.llm import GatewayClient  # noqa: E402
from test_agent_slice import FakeGateway, call, wait_for  # noqa: E402

HOST_A = "fjdslfks" + "a" * 40 + "xxfj" + ".onion"            # 8 + 40 + 4 = 52 label characters
HOST_B = "fjdslfks" + "b" * 40 + "yyzz" + ".onion"
assert len(HOST_A) - 6 == 52


def msgs(*hosts):
    return [{"role": "tool", "content": "results\n" + "\n".join("http://%s/x" % h for h in hosts)}]


class Expand(unittest.TestCase):
    def test_dots_are_replaced_by_the_whole_address(self):
        out = links.expand("see http://fjdslfks.....xxfj.onion/page now", msgs(HOST_A))
        self.assertEqual(out, "see http://%s/page now" % HOST_A)

    def test_an_ellipsis_character_works_too(self):
        self.assertEqual(links.expand("fjdslfks…xxfj.onion", msgs(HOST_A)), HOST_A)

    def test_two_addresses_that_fit_are_left_alone(self):
        text = "fjdslfks.....fj.onion"
        both = msgs(HOST_A, HOST_B.replace("zz.onion", "fj.onion"))
        self.assertEqual(links.expand(text, both), text)

    def test_an_unknown_address_is_left_alone(self):
        text = "zzzzzz.....yyyy.onion"
        self.assertEqual(links.expand(text, msgs(HOST_A)), text)

    def test_a_whole_address_and_other_text_are_untouched(self):
        text = "http://%s and a sentence... that ends.onion" % HOST_A
        self.assertEqual(links.expand(text, msgs(HOST_A)), text)

    def test_only_tool_results_count(self):
        user = [{"role": "user", "content": "http://%s/" % HOST_A}]
        self.assertEqual(links.expand("fjdslfks.....xxfj.onion", user), "fjdslfks.....xxfj.onion")

    def test_none_and_empty_pass_through(self):
        self.assertIsNone(links.expand(None, msgs(HOST_A)))
        self.assertEqual(links.expand("", msgs(HOST_A)), "")

    def test_a_json_argument_keeps_valid_json(self):
        import json
        out = links.expand('{"url": "http://fjdslfks.....xxfj.onion/a"}', msgs(HOST_A))
        self.assertEqual(json.loads(out)["url"], "http://%s/a" % HOST_A)


class InTheLoop(unittest.TestCase):
    def test_the_answer_and_the_saved_conversation_carry_the_whole_address(self):
        ws = os.path.realpath(tempfile.mkdtemp(prefix="agent-links-"))
        with open(os.path.join(ws, "r.txt"), "w") as f:
            f.write("found: http://%s/\n" % HOST_A)
        gw = FakeGateway([{"tool_calls": [call("read_file", path="r.txt")]},
                          {"content": "The site is at http://fjdslfks.....xxfj.onion/ ."}])
        try:
            s = runner.Session("s_links", ws, "build", GatewayClient(gw.url))
            s.post_message("where is it?")
            self.assertEqual(wait_for(s, "done")["reason"], "end_turn")
            texts = [e.get("text") for e in s.events if e["type"] == "assistant_message"]
            self.assertIn("The site is at http://%s/ ." % HOST_A, texts)
            self.assertEqual(s.messages[-1]["content"], "The site is at http://%s/ ." % HOST_A)
        finally:
            gw.close()


if __name__ == "__main__":
    unittest.main()
