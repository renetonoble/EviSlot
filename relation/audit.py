"""Cross-check the displayed Colab decision strings against every printed total."""

import csv
import json
from pathlib import Path

from .data import prompts, records
from .score import metrics, pairs


def audit():
    source = Path(__file__).resolve().parents[1] / "verification"
    lines = (source / "relations-T4.txt").read_text().splitlines()
    cols = {line.split()[0]: line.split()[1] for line in lines[4:16]}
    assert len(cols) == 12
    for k, v in cols.items():
        assert len(v) == 48 and set(v) <= set("YN-" if len(k) == 2 else "YN"), (
            k,
            len(v),
        )
    cases = []
    flat = []
    pair_id = {image: i for i, pair in enumerate(pairs(), 1) for image in pair}
    for row in records():
        if row["split"] != "test":
            continue
        for q, names in prompts(row["object"]):
            i = len(cases)
            kind = "riding" if len(names) == 2 else "object"
            truth = row["riding"] if kind == "riding" else names[0] == row["object"]
            pred = {k: v[i] for k, v in cols.items()}
            data = dict(id=row["id"], kind=kind, question=q, truth=truth)
            flat.append(
                dict(
                    **data, pair=pair_id[row["id"]] if kind == "riding" else "", **pred
                )
            )
            cases.append(
                dict(
                    **data,
                    answers={
                        k: dict(yes=x == "Y") for k, x in pred.items() if len(k) > 2
                    },
                    pairs={
                        k: dict(
                            decision={"Y": "accept", "N": "reject", "-": "abstain"}[x]
                        )
                        for k, x in pred.items()
                        if len(k) == 2
                    },
                )
            )
    assert len(cases) == 48
    scores = {k: metrics(cases, k) for k in ("riding", "object")}
    checked = set()
    for line in lines[16:-1]:
        tag, *vals = line.split()
        if tag in scores:
            kind = tag
            continue
        expected = [
            str(scores[kind][tag].get(m, "_"))
            for m in "correct false_yes abstain wrong_no complete_pairs fixed regressed lost_to_abstain".split()
        ]
        assert vals == expected, (kind, tag, vals, expected)
        checked.add((kind, tag))
    assert len(checked) == sum(map(len, scores.values()))
    print("Verified", len(checked), "score rows on", len(cases), "probes.")
    return flat, scores


if __name__ == "__main__":
    rows, scores = audit()
    out = Path("results/audit")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "answers.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (out / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
