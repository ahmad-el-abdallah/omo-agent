"""Deleting a downloaded model from the Models page: the folder, omega's own copy of the weights (the `gguf/<name>`
folder a download created) and the window's config entry; weights elsewhere are left. POST /models/delete. The engine
and the jobs are stubbed, so no model runs and no download starts.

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


class DeleteTests(unittest.TestCase):
    def setUp(self):
        import models
        self.models = models
        self.root = os.path.realpath(tempfile.mkdtemp(prefix="del-models-"))
        self.model = os.path.join(self.root, "m1")
        self.other = os.path.join(self.root, "m2")
        for d in (self.model, self.other):
            os.makedirs(d)
            json.dump({"architectures": ["Qwen3MoeForCausalLM"]}, open(os.path.join(d, "config.json"), "w"))
        self.saved = (models.roots, models.under_roots, models.gateway_model_dir, model_profiles.CONFIG,
                      dict(models._inst), dict(models.MEASURED), models.CFG.state, dict(models.JOBS))
        models.roots = lambda: [self.root]
        models.under_roots = lambda p: p.startswith(self.root + os.sep)
        models.gateway_model_dir = lambda: None
        model_profiles.CONFIG = os.path.join(self.root, "config.json")
        models.CFG.state = os.path.join(self.root, "state")
        os.makedirs(models.CFG.state)
        models._inst["at"] = 0
        models.MEASURED.clear()

    def tearDown(self):
        m = self.models
        (m.roots, m.under_roots, m.gateway_model_dir, model_profiles.CONFIG) = self.saved[:4]
        m._inst.clear()
        m._inst.update(self.saved[4])
        m.MEASURED.clear()
        m.MEASURED.update(self.saved[5])
        m.CFG.state = self.saved[6]
        m.JOBS.clear()
        m.JOBS.update(self.saved[7])

    def staged(self, name="m1.gguf"):
        """a model imported in link mode from omega's own download folder: the weights live in `gguf/<name>`"""
        stage = os.path.join(self.root, "gguf", "m1")
        os.makedirs(stage, exist_ok=True)
        path = os.path.join(stage, name)
        with open(path, "wb") as f:
            f.write(b"x" * 2048)
        json.dump({"format": "omega-gguf-v1", "gguf": path, "mode": "link", "arch": "qwen4exp", "parts": 1},
                  open(os.path.join(self.model, "gguf.json"), "w"))
        return path, stage

    def delete(self, path):
        return self.models.handle("POST", "/models/delete", "", json.dumps({"path": path}).encode())

    def names(self):
        return sorted(os.path.basename(r["path"]) for r in self.models.installed())

    def test_delete_removes_the_folder_and_omega_s_own_weights(self):
        path, stage = self.staged()
        self.models.MEASURED[self.model] = {"turns": [], "last_seq": 0, "pid": 1}
        code, body = self.delete(self.model)
        self.assertEqual(code, 200)
        self.assertEqual(body["name"], "m1")
        self.assertGreaterEqual(body["bytes"], 2048)
        self.assertEqual(body["kept"], [])
        self.assertFalse(os.path.exists(self.model))
        self.assertFalse(os.path.exists(stage))
        self.assertEqual(self.names(), ["m2"])                        # no wait for the 30 s cache
        self.assertNotIn(self.model, self.models.MEASURED)
        self.assertNotIn(self.model, json.load(open(os.path.join(self.models.CFG.state, "measured.json"))))

    def test_weights_outside_omega_s_folder_stay(self):
        elsewhere = os.path.realpath(tempfile.mkdtemp(prefix="del-own-"))
        path = os.path.join(elsewhere, "mine.gguf")
        with open(path, "wb") as f:
            f.write(b"x" * 1024)
        json.dump({"gguf": path, "mode": "link", "parts": 1}, open(os.path.join(self.model, "gguf.json"), "w"))
        code, body = self.delete(self.model)
        self.assertEqual(code, 200)
        self.assertTrue(os.path.exists(path))                         # the user's own GGUF: not omega's to delete
        self.assertEqual(body["kept"], [elsewhere])
        self.assertFalse(os.path.exists(self.model))

    def test_weights_another_model_still_points_at_are_kept(self):
        path, stage = self.staged()
        json.dump({"gguf": path, "mode": "link", "parts": 1}, open(os.path.join(self.other, "gguf.json"), "w"))
        code, _body = self.delete(self.model)
        self.assertEqual(code, 200)
        self.assertTrue(os.path.exists(path))                         # m2 still needs it
        self.assertFalse(os.path.exists(self.model))

    def test_the_running_model_is_not_deleted(self):
        self.models.gateway_model_dir = lambda: self.model
        code, body = self.delete(self.model)
        self.assertEqual(code, 409)
        self.assertIn("in uso", body["error"])
        self.assertTrue(os.path.isdir(self.model))

    def test_a_download_writing_it_stops_the_delete(self):
        job = self.models.new_job("download", "m1", dest=self.model)
        job.update(state="downloading")
        code, body = self.delete(self.model)
        self.assertEqual(code, 409)
        self.assertIn("download", body["error"])
        self.assertTrue(os.path.isdir(self.model))
        job.update(state="done")
        self.assertEqual(self.delete(self.model)[0], 200)

    def test_only_installed_models_are_deleted(self):
        for path in ("/etc", self.root, os.path.join(self.root, "nope")):
            code, body = self.delete(path)
            self.assertEqual(code, 400, path)
            self.assertIn("error", body)
        self.assertEqual(self.models.handle("POST", "/models/delete", "", b"{}")[0], 400)
        self.assertEqual(self.names(), ["m1", "m2"])

    def test_the_config_entry_goes_and_the_default_model_moves(self):
        json.dump({"model": self.model, "vram": 8,
                   "models": {self.model: {"name": "Mine", "ctx": 8192}, self.other: {"ctx": 4096}}},
                  open(model_profiles.CONFIG, "w"))
        code, body = self.delete(self.model)
        self.assertEqual(code, 200)
        cfg = json.load(open(model_profiles.CONFIG))
        self.assertEqual(cfg["model"], self.other)                    # the window still has a model to start
        self.assertEqual(cfg["models"], {self.other: {"ctx": 4096}})
        self.assertEqual((cfg["vram"], body["default"]), (8, self.other))

    def test_the_last_model_leaves_the_default_empty(self):
        json.dump({"model": self.model, "models": {self.model: {"name": "Mine"}}}, open(model_profiles.CONFIG, "w"))
        self.delete(self.other)
        self.delete(self.model)
        cfg = json.load(open(model_profiles.CONFIG))
        self.assertEqual((cfg["model"], cfg["models"]), ("", {}))

    def test_an_empty_search_box_lists_nothing(self):
        real = self.models.hf_search
        self.models.hf_search = lambda q, limit=40: self.fail("an empty query reaches Hugging Face")
        try:
            code, body = self.models.handle("GET", "/models/search", "q=%20", b"")
        finally:
            self.models.hf_search = real
        self.assertEqual((code, body["results"], body["q"]), (200, [], ""))


if __name__ == "__main__":
    unittest.main()
