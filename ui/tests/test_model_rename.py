"""Renaming a downloaded model from the Models page: the name is kept in the window's config (ui/model_profiles.py), shown by the
installed list (ui/models.py) and set through POST /models/rename. The folder, the path and the other settings never change.

    python3 -m unittest discover -s ui/tests
"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import model_profiles                       # noqa: E402


class ProfileNameTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.mkdtemp(prefix="ren-")
        self.cfg = os.path.join(d, "config", "config.json")
        self.model = os.path.join(d, "models", "m1")
        os.makedirs(self.model)

    def test_set_name_keeps_the_rest_of_the_entry_and_the_config(self):
        os.makedirs(os.path.dirname(self.cfg))
        real = os.path.realpath(self.model)
        json.dump({"vram": 8, "ctx": 16384, "models": {real: {"ctx": 32768, "env": {"A": "1"}}, "/x": {"name": "other"}}}, open(self.cfg, "w"))
        self.assertEqual(model_profiles.set_name(self.model, "  My   coder  ", self.cfg), "My coder")          # trimmed, spaces collapsed
        cfg = json.load(open(self.cfg))
        self.assertEqual(cfg["models"][real], {"ctx": 32768, "env": {"A": "1"}, "name": "My coder"})
        self.assertEqual((cfg["vram"], cfg["models"]["/x"]), (8, {"name": "other"}))
        self.assertEqual(model_profiles.name_for(cfg, self.model), "My coder")
        self.assertEqual(model_profiles.name_for(cfg, "/another"), "")
        argv, _env = model_profiles.apply(["omega", "serve", "--ctx", "1"], {}, self.model, cfg)                 # a name is not an engine setting
        self.assertEqual(argv, ["omega", "serve", "--vram", "8", "--ctx", "32768"])

    def test_an_empty_name_goes_back_to_the_original(self):
        model_profiles.set_name(self.model, "Mine", self.cfg)
        model_profiles.set_ctx(self.model, 8192, self.cfg)
        self.assertEqual(model_profiles.set_name(self.model, "   ", self.cfg), "")
        self.assertEqual(json.load(open(self.cfg))["models"][os.path.realpath(self.model)], {"ctx": 8192})
        self.assertEqual(model_profiles.name_for(json.load(open(self.cfg)), self.model), "")

    def test_set_ctx_keeps_the_name(self):
        model_profiles.set_name(self.model, "Mine", self.cfg)
        model_profiles.set_ctx(self.model, 65536, self.cfg)
        self.assertEqual(json.load(open(self.cfg))["models"][os.path.realpath(self.model)], {"name": "Mine", "ctx": 65536})

    def test_bad_names_are_refused_and_nothing_is_written(self):
        for bad in ("x" * (model_profiles.NAME_MAX + 1), "a\x00b", "a\x1bb", None, 5, ["a"]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                model_profiles.set_name(self.model, bad, self.cfg)
        self.assertFalse(os.path.exists(self.cfg))
        model_profiles.set_name(self.model, "x" * model_profiles.NAME_MAX, self.cfg)                           # the limit itself is fine

    def test_line_breaks_and_tabs_become_single_spaces(self):
        self.assertEqual(model_profiles.clean_name("a\n\tb  c"), "a b c")

    def test_a_non_text_name_in_the_config_is_ignored(self):
        self.assertEqual(model_profiles.name_for({"models": {self.model: {"name": 5}}}, self.model), "")


class RenameRouteTests(unittest.TestCase):
    def setUp(self):
        import models
        self.models = models
        self.root = os.path.realpath(tempfile.mkdtemp(prefix="ren-models-"))
        self.model = os.path.join(self.root, "m1")
        os.makedirs(self.model)
        json.dump({"architectures": ["Qwen3MoeForCausalLM"]}, open(os.path.join(self.model, "config.json"), "w"))
        self.saved = (models.roots, model_profiles.CONFIG, dict(models._inst))
        models.roots = lambda: [self.root]
        models._inst["at"] = 0
        model_profiles.CONFIG = os.path.join(self.root, "config.json")

    def tearDown(self):
        m = self.models
        m.roots, model_profiles.CONFIG = self.saved[0], self.saved[1]
        m._inst.clear()
        m._inst.update(self.saved[2])

    def names(self):
        return {r["path"]: r["name"] for r in self.models.installed()}

    def test_rename_shows_in_the_installed_list_at_once_and_back(self):
        self.assertEqual(self.names(), {self.model: "m1"})
        code, body = self.models.handle("POST", "/models/rename", "", json.dumps({"path": self.model, "name": "My model"}).encode())
        self.assertEqual((code, body["name"], body["renamed"]), (200, "My model", True))
        self.assertEqual(self.names(), {self.model: "My model"})                       # no wait for the 30 s cache
        row = self.models.installed()[0]
        self.assertEqual((row["original_name"], row["renamed"], row["path"]), ("m1", True, self.model))
        self.assertTrue(os.path.isdir(self.model))                                      # the folder is untouched
        code, body = self.models.handle("POST", "/models/rename", "", json.dumps({"path": self.model, "name": ""}).encode())
        self.assertEqual((code, body["name"], body["renamed"]), (200, "m1", False))
        self.assertEqual(self.names(), {self.model: "m1"})

    def test_the_name_is_found_through_a_symlink_to_the_folder(self):
        link = os.path.join(tempfile.mkdtemp(prefix="ren-link-"), "alias")
        os.symlink(self.model, link)
        self.models.handle("POST", "/models/rename", "", json.dumps({"path": link, "name": "Via link"}).encode())
        self.assertEqual(self.names(), {self.model: "Via link"})

    def test_only_installed_models_and_good_names(self):
        for body in ({"path": "/etc", "name": "x"}, {"path": self.root, "name": "x"}, {"path": self.model, "name": "x" * 500},
                     {"path": self.model, "name": "a\x00b"}, {"path": self.model, "name": 3}):
            code, out = self.models.handle("POST", "/models/rename", "", json.dumps(body).encode())
            self.assertEqual(code, 400, body)
            self.assertIn("error", out)
        self.assertEqual(self.models.handle("POST", "/models/rename", "", b"{}")[0], 400)           # no path
        self.assertFalse(os.path.exists(model_profiles.CONFIG))


if __name__ == "__main__":
    unittest.main()
