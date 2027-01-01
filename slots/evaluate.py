"""Post-hoc paired scoring. No evaluation labels enter model decoding."""

import json
from collections import Counter
from pathlib import Path


def summarize(records):
    seen, totals = set(), {}
    for row in records:
        kind = row["kind"]
        if kind not in ("object", "relation", "attribute", "number"):
            raise ValueError("Separate the claim types")
        if (kind, row["id"]) in seen:
            raise ValueError("Duplicate claim")
        seen.add((kind, row["id"]))
        if type(row["truth"]) is not bool or any(
            row[k] is not None and type(row[k]) is not bool for k in ("before", "after")
        ):
            raise ValueError("Use boolean truth, boolean decisions or null abstention")
        c = totals.setdefault(kind, Counter())
        a, b = (row[k] == row["truth"] for k in ("before", "after"))
        c.update(
            n=1,
            correct_before=int(a),
            correct_after=int(b),
            fixed=int(b and not a),
            harmed=int(a and not b),
            abstained=int(row["after"] is None),
            false_yes=int(not row["truth"] and row["after"] is True),
            false_no=int(row["truth"] and row["after"] is False),
        )
    return totals


def score_file(path):
    return summarize(json.loads(Path(path).read_text()))
