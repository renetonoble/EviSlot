"""Mechanics only. No real labels, pretrained weights or network required."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from PIL import Image

from .__main__ import main, restore
from .backbone import Backbone, pack
from .concepts import extract
from .core import Budget, contrast
from .decode import decode, lesion
from .evaluate import summarize
from .training import Example, label, losses, trainable


class Mechanics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.image = Image.open("pilot/cat-yes.png").convert("RGB")
        cls.question = "Is there a cat?"

    def setUp(self):
        torch.manual_seed(17)
        self.b = Backbone()
        self.s = self.b.scene(self.image, self.question)
        self.r = self.b.slots(self.s.bank, self.s.words, Budget(fixed=150))

    def test_full_matches_native_llava(self):
        b = self.b
        pixels, ids, _ = b.prepare(self.image, self.question)
        b.phase, b.past = "native", 0
        with torch.no_grad():
            native = b.model(input_ids=ids, pixel_values=pixels, use_cache=False).logits[0, -1]
            manual = b.forward(pack(self.s, None, "full")[0], "manual")[0]
        torch.testing.assert_close(manual, native, atol=1e-6, rtol=1e-5)
        self.assertEqual(self.s.bank.shape, (576, 64))

    def test_question_and_null(self):
        self.assertEqual(
            extract("How many dogs are there, and what colour is the leash?"), ["dogs", "leash"]
        )
        self.assertEqual(extract("Is there a red car near a chair?"), ["red car", "chair"])
        self.assertEqual(len(extract(" and ".join(f"item{i}" for i in range(15)))), 8)
        self.assertEqual(self.r.A.shape, (5, 577))
        torch.testing.assert_close(self.r.A.sum(1), torch.ones(5))
        empty = self.b.slots(self.s.bank, self.s.words[:0])
        self.assertEqual(len(empty.T), 4)
        self.assertTrue(64 <= len(empty.keep) <= 288)
        for bad in (Budget(fixed=289), Budget(low=0), Budget(high=577)):
            with self.assertRaises(ValueError):
                self.b.slots(self.s.bank, self.s.words, bad)

    def test_real_layer_zero_compaction(self):
        x, p = pack(self.s, self.r)
        start = len(self.s.before)
        torch.testing.assert_close(x[start : start + 150], self.s.bank[self.r.keep])
        torch.testing.assert_close(x[p], self.r.T)
        self.assertTrue(torch.all(self.r.keep.diff() > 0))
        for variant, n in (("full", 576), ("selection", 150), ("slots", 155)):
            trace = decode(
                self.b,
                self.image,
                self.question,
                variant=variant,
                budget=Budget(fixed=150),
                steps=1,
                claim_mode="all",
            )
            counts = trace["counts"]
            self.assertEqual(trace["calls"][0]["layer0_rows"], counts["text"] + n)
            self.assertEqual(counts["vision_calls"], 1)
            self.assertEqual(counts["initial_visual"], n)

    def test_lesion_blocks_information(self):
        x, p = pack(self.s, self.r)
        altered = x.clone()
        altered[p[0]] = torch.randn_like(x[0])
        z = lesion(self.b, x, [p[0]])
        torch.testing.assert_close(z, lesion(self.b, altered, [p[0]]))
        self.assertFalse(
            torch.allclose(self.b.forward(x, "normal")[0], self.b.forward(altered, "altered")[0])
        )

    def test_refresh_limit_reuses_bank_and_cache(self):
        # Explicitly force a branch for a routing test only.
        b = self.b
        with torch.no_grad():
            b.slots.verifier[-1].weight.zero_()
            b.slots.verifier[-1].bias.copy_(torch.tensor([0.0, 5.0, 0.0]))
        trace = decode(
            b,
            self.image,
            self.question,
            steps=2,
            refresh_size=2,
            claim_mode="all",
            policy="experimental",
        )
        counts = trace["counts"]
        self.assertEqual(counts["refresh_tokens"], 4)
        self.assertEqual(counts["vision_calls"], 1)
        self.assertEqual(counts["final_cache"], counts["prefill"] + 4 + counts["generated"])
        calls = [c for c in trace["calls"] if c["phase"] == "refresh"]
        self.assertEqual([c["layer0_rows"] for c in calls], [2, 2])
        self.assertEqual(
            [c["cached_rows"] for c in calls], [counts["prefill"], counts["prefill"] + 2]
        )
        rows = torch.tensor(trace["A"])
        for e in trace["claims"]:
            self.assertAlmostEqual(sum(e["alpha"]), 1.0, places=5)
            torch.testing.assert_close(torch.tensor(e["alpha"]) @ rows, torch.tensor(e["evidence"]))
            if e["action"] == "reread":
                a = torch.tensor(e["refresh_A"])
                self.assertEqual(a.shape, (2, 577))
                dropped = sorted(set(range(576)) - set(trace["kept"]))
                self.assertGreater(a[:, dropped].sum().item(), 0.0)
                rows = torch.cat((rows, a))
        self.assertEqual(trace["claims"][-1]["action"], "refresh_limit")
        self.assertGreater(trace["layer0_rows_total"], counts["final_cache"])

    def test_crop_then_refresh_matches_fresh_causal_forward(self):
        x, _ = pack(self.s, self.r)
        _, _, cache = self.b.forward(x, "prefill", use_cache=True)
        word = self.b.tokens([10])
        self.b.forward(word, "candidate", cache, True)
        cache.crop(len(x))
        t = self.b.slots.reread(self.r, self.r.Q[:1], word[0])[2]
        cached = self.b.forward(t, "refresh", cache, True)[0]
        fresh = self.b.forward(torch.cat((x, t)), "fresh")[0]
        torch.testing.assert_close(cached, fresh, atol=1e-6, rtol=1e-5)

    def test_contrast_and_replacement(self):
        x = contrast(torch.tensor([2.0, 1.0, -10.0]), torch.tensor([5.0, 0.0, -100.0]))
        self.assertTrue(torch.isneginf(x[-1]))
        self.assertEqual(x.argmax().item(), 1)
        with torch.no_grad():
            self.b.slots.verifier[-1].weight.zero_()
            self.b.slots.verifier[-1].bias.copy_(torch.tensor([0.0, 0.0, 4.0]))

        def replace(z, *args):
            forced = torch.zeros_like(z)
            forced[7 if int(z.argmax()) != 7 else 8] = 1
            return forced

        with patch("slots.decode.contrast", side_effect=replace):
            out = decode(
                self.b, self.image, self.question, steps=1, claim_mode="all", policy="experimental"
            )
        self.assertEqual([e["action"] for e in out["claims"]], ["contrast", "recheck_only"])
        self.assertEqual(out["generated_ids"], [out["claims"][0]["replacement"]])
        self.assertEqual(out["counts"]["final_cache"], out["counts"]["prefill"] + 1)

    def test_truth_labels_and_paired_metrics(self):
        self.assertEqual(label(True, [[1], [2]], [1, 2]), 0)
        self.assertEqual(label(True, [[1], [2]], [1]), 1)
        self.assertEqual(label(False, [[1], [2]], [1, 2]), 2)
        with self.assertRaises(ValueError):
            label(True, [], [])
        rows = [
            dict(id="x", kind="object", truth=False, before=True, after=False),
            dict(id="x", kind="relation", truth=False, before=False, after=True),
        ]
        result = summarize(rows)
        self.assertEqual(result["relation"]["harmed"], 1)
        self.assertEqual(result["object"]["fixed"], 1)

    def test_soft_gate_carries_teacher_gradient(self):
        trainable(self.b, "T2")
        ex = Example(self.s, {"cat": [20, 21]}, [], 7, True, [[20, 21]], "object")
        parts, _ = losses(self.b, ex, "T2", Budget(), 0.5, 0.22)
        parts["suf"].backward()
        grad = self.b.slots.threshold[-1].bias.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)
        self.assertIsNone(self.b.adapters[0].base.weight.grad)

    def test_stage_freezing(self):
        for stage, active in [
            ("T1", [True, False, False, False]),
            ("T2", [True, True, True, False]),
            ("T3", [False, False, False, True]),
            ("T4", [True] * 4),
        ]:
            trainable(self.b, stage)
            self.assertEqual(
                [
                    p.requires_grad
                    for p in (
                        self.b.slots.null,
                        self.b.slots.threshold[0].weight,
                        self.b.adapters[0].up.weight,
                        self.b.slots.verifier[-1].weight,
                    )
                ],
                active,
            )
            self.assertFalse(self.b.adapters[0].base.weight.requires_grad)
            self.assertFalse(self.b.model.model.multi_modal_projector.linear_1.weight.requires_grad)

    def test_cli_training_and_reload(self):
        with TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
            root = Path(td)
            main(["fixtures", "--out", td])
            main(["train", "--data", str(root / "train.jsonl"), "--out", td])
            hist = json.loads((root / "train.json").read_text())["history"]
            self.assertEqual(len(hist), 24)
            self.assertEqual(
                {k for r in hist for k in r["loss"]},
                {"align", "suf", "budget", "ver", "nec", "acq"},
            )
            ck = root / "adapter.pt"
            params = [
                self.b.adapters[0].up.weight,
                self.b.slots.threshold[0].weight,
                self.b.slots.verifier[-1].weight,
                self.b.slots.refresh[0].weight,
                self.b.slots.null,
                self.b.slots.project[0].weight,
            ]
            before = [p.detach().clone() for p in params]
            meta = restore(self.b, ck, 17)
            self.assertEqual(meta["optimized"], ["T1", "T2", "T3", "T4"])
            for old, new in zip(before, params):
                self.assertFalse(torch.equal(old, new))
            self.assertTrue(
                all(not p.requires_grad for p in self.b.model.model.vision_tower.parameters())
            )
            with self.assertRaises(ValueError):
                restore(self.b, ck, 18)
            main(["smoke", "--checkpoint", str(ck), "--compare", "--out", td])
            trace = json.loads((root / "smoke.json").read_text())
            self.assertEqual(set(trace["runs"]), {"full", "selection", "slots"})
            self.assertIn("uncalibrated", trace["meta"]["verifier_status"])
