import unittest

import torch
from PIL import Image

from slots.backbone import Backbone, pack

from .data import WORDS, prompts, records, supervision
from .head import BUDGET, Reader, decision, state
from .score import metrics, pairs
from .train import fit, predict


class PilotTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)

    def test_saved_report(self):
        from .audit import audit

        rows, scores = audit()
        self.assertEqual(len(rows), 48)
        self.assertEqual(len(set(r["id"] for r in rows)), 16)
        self.assertEqual(scores["riding"]["noun_oracle"]["complete_pairs"], 0)

    def test_split_and_ground_truth(self):
        rows = records()
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({x for p in pairs() for x in p}), 16)
        for row in rows:
            for q, n in prompts(row["object"]):
                truth, m = supervision(row, n)
                self.assertEqual(tuple(m.shape), (len(n), 576))
                self.assertEqual(bool(m.any()), row["object"] == n[-1])
                if len(n) == 2:
                    self.assertTrue(m.any(-1).all())
        vocab = {w: torch.rand(64) for w in WORDS}
        with self.assertRaises(AssertionError):
            fit(
                [(next(r for r in rows if r["split"] == "test"), None)],
                vocab,
                17,
                1,
                "cpu",
            )

    def test_binding_and_crossover(self):
        nets = {tag: Reader(64) for tag in "UAB"}
        v = torch.randn(576, 64)
        words, claim = torch.randn(2, 64), torch.randn(64)
        reads, checks = predict(nets, v, words, claim)
        self.assertEqual(set(checks), {"UU", "AA", "BB", "AB", "BA"})
        for k, (s, j) in zip(checks, checks):
            self.assertEqual(len(reads[s].keep), 150)
            z, a, e = nets[j].logits(reads[j], claim, reads[s].keep)
            torch.testing.assert_close(torch.tensor(checks[k]["prob"]), z.softmax(0))
            torch.testing.assert_close(e, a @ reads[j].A)

    def test_absence_vs_omission(self):
        m = torch.tensor([[True, False], [False, True]])
        self.assertEqual(state(False, m, [0, 1]), 2)
        self.assertEqual(state(True, m, [0]), 1)
        self.assertEqual(state(True, m, [0, 1]), 0)
        self.assertEqual(decision([0.49, 0, 0.51]), "abstain")

    def test_control_pairs_and_regressions(self):
        cases = [
            dict(
                kind="riding",
                id=r["id"],
                truth=r["riding"],
                answers={"slots_" + k: {"yes": True} for k in "UAB"},
                pairs={
                    tag: {"decision": "abstain"}
                    for tag in ["UU", "AA", "AB", "BA", "BB"]
                },
            )
            for r in records()
            if r["split"] == "test"
        ]
        out = metrics(cases, "riding")
        self.assertEqual(out["always_yes"]["correct"], 8)
        self.assertEqual(out["noun_oracle"]["complete_pairs"], 0)
        self.assertEqual(out["filter_AB"]["lost_to_abstain"], 8)
        self.assertEqual(out["filter_AB"]["fixed"], 0)

    def test_decoder_entry(self):
        from .generate import answer, text_only

        b = Backbone()
        q = "Is a person riding a bicycle?"
        v = b.scene(Image.new("RGB", (336, 336)), q)
        read = Reader(64)(v.bank, torch.randn(2, 64), BUDGET)
        for k, n in [("selection", 150), ("slots", 156), ("full", 576)]:
            x = pack(v, read, k)[0]
            self.assertEqual(len(x), len(v.before) + len(v.after) + n)
            self.assertEqual(answer(b, x, n)["prefill"], len(x))
        x = text_only(b, q)
        self.assertEqual(answer(b, x, 0)["visual"], 0)
