"""Paired metrics. Assesses the affirmative proposition once, independent of answer polarity."""

from .data import records


def pairs():
    # Precommitted pairing by lexical ID within class and label. No prediction dependence.
    out = []
    for noun in ("horse", "bicycle"):
        group = [r for r in records() if r["split"] == "test" and r["object"] == noun]
        yes, no = [
            sorted(r["id"] for r in group if r["riding"] == label) for label in (True, False)
        ]
        assert len(yes) == len(no) == 4
        out.extend(zip(yes, no))
    return out


def metrics(rows, kind):
    cases = [r for r in rows if r["kind"] == kind]

    def score(name, answers, before=None):
        good = [x == r["truth"] for r, x in zip(cases, answers)]
        d = dict(
            n=len(cases),
            correct=sum(good),
            false_yes=sum(x is True and not r["truth"] for x, r in zip(answers, cases)),
            abstain=answers.count(None),
            wrong_no=sum(x is False and r["truth"] for x, r in zip(answers, cases)),
        )
        if kind == "riding":
            by_id = {r["id"]: ok for r, ok in zip(cases, good)}
            d["complete_pairs"] = sum(by_id[i] and by_id[j] for i, j in pairs())
        if before is not None:
            d["fixed"] = sum(ok and x != r["truth"] for x, r, ok in zip(before, cases, good))
            d["regressed"] = sum(
                not ok and x == r["truth"] for x, r, ok in zip(before, cases, good)
            )
            d["lost_to_abstain"] = sum(
                a is None and x == r["truth"] for x, a, r in zip(before, answers, cases)
            )
        report[name] = d

    report = {}
    score("always_yes", [True] * len(cases))
    if kind == "riding":
        score("noun_oracle", [True] * len(cases))
    for name in cases[0]["answers"]:
        score(name, [r["answers"][name]["yes"] for r in cases])
    for tag in ("UU", "AA", "AB", "BA", "BB"):
        initial = [r["answers"]["slots_" + tag[0]]["yes"] for r in cases]
        # Fix one initial answer per selector across both checkers. Do not turn abstention into "no".
        policy = [
            {"accept": True, "reject": False, "abstain": None}[r["pairs"][tag]["decision"]]
            for r in cases
        ]
        score("verdict_" + tag, policy, initial)
        # A safety filter can veto only affirmative answers, never manufacture a correction.
        gated = [x if x is False or y is True else None for x, y in zip(initial, policy)]
        score("filter_" + tag, gated, initial)
    return report
