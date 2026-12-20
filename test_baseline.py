import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from baseline import HERE, load_cases, normalize, summarize


class BaselineTest(unittest.TestCase):
    def test_normalization_and_invalid_answers(self):
        self.assertEqual(normalize(" YES. "), "yes")
        self.assertEqual(normalize("no"), "no")
        for value in ("", "maybe", "yes and no", "Yes, a cat."):
            self.assertIsNone(normalize(value))

    def test_pilot_pair_balance(self):
        rows = load_cases(HERE / "pilot" / "cases.json")
        self.assertEqual(len(rows), 6)
        for obj in ("cat", "chair", "ball"):
            selected = [r for r in rows if r["question"] == f"Is there a {obj}?"]
            self.assertEqual({r["expected"] for r in selected}, {"yes", "no"})

    def test_reject_missing_image(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "cases.json"
            path.write_text(json.dumps([{"id": "x", "image": "missing.png",
                                         "question": "Is there a cat?", "expected": "yes"}]))
            with self.assertRaises(FileNotFoundError):
                load_cases(path)

    def test_metrics_treat_invalid_as_incorrect(self):
        rows = [{"expected": "yes", "prediction": None}, {"expected": "no", "prediction": "yes"},
                {"expected": "yes", "prediction": "yes"}, {"expected": "yes", "prediction": "no"}]
        self.assertEqual(summarize(rows), {"cases": 4, "correct": 1, "accuracy": 0.25,
            "invalid": 1, "expected_counts": {"yes": 3, "no": 1}, "false_yes": 1, "false_no": 1})


if __name__ == "__main__":
    unittest.main()
