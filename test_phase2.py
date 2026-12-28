"""Exercise the actual notebook in its offline default mode, with no model weights."""
import base64
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

from baseline import HERE, load_cases


class IntegratedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads((HERE / "EviSlot_Phase_II.ipynb").read_text())
        cls.cells = {c["id"]: "".join(c["source"]) for c in notebook["cells"]
                     if c["cell_type"] == "code"}
        if not cls.cells["settings"].startswith('MODE = "mock"'):
            raise AssertionError("Tests require the offline default")
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.env = {}
        cwd = Path.cwd()
        try:
            os.chdir(temp.name)
            with redirect_stdout(io.StringIO()):
                for name, code in cls.cells.items():
                    exec(compile(code, name, "exec"), cls.env)
        finally:
            os.chdir(cwd)
        cls.root = Path(temp.name) / cls.env["root"]

    def test_unchanged_pilot_and_baseline(self):
        self.assertEqual(self.env["CASES"], load_cases(HERE / "pilot/cases.json"))
        for name, data in self.env["PNGS"].items():
            self.assertEqual(base64.b64decode(data), (HERE / "pilot" / name).read_bytes())
        source = (HERE / "baseline.py").read_text()
        self.assertIn(source[source.index("def normalize"):source.index("def main")].strip(),
                      self.cells["baseline"])

    def test_archive(self):
        with zipfile.ZipFile(self.root.with_suffix(".zip")) as z:
            self.assertIsNone(z.testzip())
            report = json.loads(z.read("report.json"))
            self.assertTrue(report["simulated"])
            self.assertFalse(report["models"])
            for i in range(6):
                for name in ["concept-map.json", "trace.json", "case.png", "heatmap.png",
                             "original.png", "selected.png", "random.png", "recovery.png",
                             "random_retry.png", "comparison.png"]:
                    self.assertGreater(len(z.read(f"{i}/{name}")), 0)
            for counts in report["metrics"].values():
                self.assertEqual(counts["cases"], 6)

    def test_post_hoc_overlap(self):
        maps = [dict(m, selected=list(range(16)), random=[]) for m in self.env["maps"]]
        coverage = self.env["paired_coverage"](self.env["samples"], maps)
        self.assertEqual(len(coverage), 3)
        for row in coverage:
            self.assertEqual(row["selected"], 1.0)
            self.assertEqual(row["random"], 0.0)

    def test_question_scope_and_ranking(self):
        image, q = self.env["samples"][0]
        evidence = self.env["evidence"]
        with self.assertRaises(ValueError):
            evidence(image, "Is there a cat behind the sofa?", self.env["mock_scores"])
        with self.assertRaises(ValueError):
            evidence(image, q, lambda crops, word: [float("nan")] * 16)
        fixed = evidence(image, q, lambda crops, word: [0.0] * 16)
        self.assertEqual(fixed["ranked"], list(range(16)))
        self.assertEqual(fixed["regions"][5]["box"], [96, 96, 192, 192])
        self.assertEqual(fixed["regions"][5]["context"], [48, 48, 240, 240])
        other = evidence(image, "Is there a ball?", self.env["mock_scores"])
        self.assertNotEqual(other["ranked"], self.env["maps"][0]["ranked"])

    def test_equal_area_and_restoration(self):
        for (im, _), ev, t in zip(self.env["samples"], self.env["maps"], self.env["traces"]):
            for key in ("selected", "random"):
                view = self.env["masked"](im, ev, ev[key])
                self.assertEqual(view.size, im.size)
                gray = dict((rgb, n) for n, rgb in view.getcolors())[(128, 128, 128)]
                self.assertEqual(gray, 12 * 96**2)
            self.assertEqual(len(t["added"]["recovery"]), len(t["added"]["random_retry"]))
            for extra in t["added"].values():
                self.assertEqual(len(set(extra)), 4 if t["flag"] else 0)
                self.assertTrue(set(extra).isdisjoint(ev["selected"]))
            if t["flag"]:
                self.assertEqual(t["added"]["recovery"], ev["ranked"][4:8])

    def test_probe_and_invalid_reply(self):
        check = self.env["check"]
        ev = self.env["maps"][0]
        strong = {"score": 0.9, "box": [100, 100, 170, 170]}
        self.assertIsNone(check("yes", strong, ev, [5]))
        self.assertTrue(check("yes", strong, ev, [1]))
        self.assertTrue(check("no", strong, ev, [5]))
        self.assertIsNone(check("no", {"score": 0.01}, ev, [5]))
        im, q = self.env["samples"][0]
        calls = []
        def invalid(image, question):
            calls.append(question)
            return "maybe"
        trace = self.env["infer"](im, q, ev, strong, invalid)
        self.assertEqual(calls, [q] * 5)
        self.assertEqual(trace["flag"], "invalid reply")
        self.assertEqual(trace["answers"]["recovery"]["remaining_flag"], "invalid reply")
        self.assertIsNone(trace["answers"]["recovery"]["prediction"])

    def test_no_retry_and_label_isolation(self):
        im, q = self.env["samples"][2]
        calls = []
        def yes(image, question):
            calls.append(question)
            return "Yes!"
        trace = self.env["infer"](im, q, self.env["maps"][2], self.env["mock_probe"](im, "chair"), yes)
        self.assertEqual(calls, [q] * 3)
        self.assertIsNone(trace["flag"])
        for key in ("id", "image", "expected"):
            self.assertNotIn(key, trace)
        before = json.dumps(self.env["traces"])
        flipped = [{"expected": "no" if case["expected"] == "yes" else "yes"}
                   for case in self.env["CASES"]]
        self.env["evaluate"](self.env["traces"], flipped)
        self.assertEqual(before, json.dumps(self.env["traces"]))
        counts = self.env["report"]["metrics"]["recovery"]
        self.assertEqual([counts[k] for k in ("retries", "fixed", "harmed", "unresolved")],
                         [4, 2, 2, 2])


if __name__ == "__main__":
    unittest.main()
