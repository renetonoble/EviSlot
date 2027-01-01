"""Train on the locked training split. Score from disk after both checkpoints are saved."""

import json
import platform
import random
import time
from collections import Counter
from pathlib import Path

import PIL
import torch
import transformers

from .data import LOCK, prompts, records, supervision
from .head import BUDGET, Reader, coverage, decision, loss, state

SEEDS = {"A": 17, "B": 71}


def inputs(vocab, names):
    words = torch.stack([vocab[n] for n in names])
    claim = vocab["yes"] + (vocab["riding"] if len(names) == 2 else 0)
    return words, claim


def banks(folder, split):
    return [
        (r, torch.load(folder / (r["id"] + ".pt"), weights_only=True, map_location="cpu"))
        for r in records()
        if r["split"] == split
    ]


def fit(data, vocab, seed, epochs, device):
    assert {r["split"] for r, v in data} == {"train"}
    torch.manual_seed(seed)
    net = Reader(len(vocab["yes"])).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0006, weight_decay=0.01)
    samples = []
    for row, bank in data:
        for question, names in prompts(row["object"]):
            truth, mask = supervision(row, names)
            samples.append((bank, *inputs(vocab, names), truth, mask.to(device)))
    history = []
    rng = random.Random(seed)
    start = time.perf_counter()
    for epoch in range(epochs):
        rng.shuffle(samples)
        totals = []
        counts = Counter()
        temp = max(0.35, 0.8 * 0.9**epoch)
        for i, (bank, words, claim, truth, mask) in enumerate(samples):
            r = net(bank.to(device), words, BUDGET, temp)
            parts, targets = loss(net, r, claim, truth, mask)
            counts.update(targets.tolist())
            totals.append(parts.detach())
            objective = parts @ parts.new_tensor([1.0, 0.3, 0.5, 1.0])
            (objective / 4).backward()
            if (i + 1) % 4 == 0 or i == len(samples) - 1:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        history.append(
            dict(
                epoch=epoch + 1,
                temperature=temp,
                train_means=dict(
                    zip(
                        ["align", "selector", "binding", "verify"],
                        torch.stack(totals).mean(0).tolist(),
                    )
                ),
                class_counts=dict(counts),
            )
        )
        print(seed, epoch + 1, history[-1]["train_means"], flush=True)
    return net.eval(), history, time.perf_counter() - start


def savefit(folder, out, epochs=10, device="cpu"):
    out.mkdir(parents=True, exist_ok=True)
    vocab = {
        k: v.to(device)
        for k, v in torch.load(folder / "vocab.pt", weights_only=True, map_location="cpu").items()
    }
    data = banks(folder, "train")
    meta = dict(
        split_sha=LOCK,
        epochs=epochs,
        device=device,
        python=platform.python_version(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        pillow=PIL.__version__,
        seeds=SEEDS,
        history={},
        seconds={},
    )
    for label, seed in SEEDS.items():
        model, h, duration = fit(data, vocab, seed, epochs, device)
        meta["history"][label] = h
        meta["seconds"][label] = duration
        meta["parameters"] = sum(p.numel() for p in model.parameters())
        torch.save(model.cpu().state_dict(), out / (label + ".pt"))
    (out / "train.json").write_text(json.dumps(meta, indent=2))


def models(folder, d, device):
    meta = json.loads((folder / "train.json").read_text())
    assert meta["split_sha"] == LOCK
    torch.manual_seed(SEEDS["A"])
    nets = {"U": Reader(d)}
    for tag in SEEDS:
        nets[tag] = Reader(d)
        nets[tag].load_state_dict(
            torch.load(folder / (tag + ".pt"), weights_only=True, map_location="cpu")
        )
    return {k: v.to(device).eval() for k, v in nets.items()}


@torch.no_grad()
def predict(nets, v, words, claim):
    reads = {k: net(v, words, BUDGET) for k, net in nets.items()}
    results = {}
    for s, j in ["UU", "AA", "AB", "BA", "BB"]:
        z, a, e = nets[j].logits(reads[j], claim, reads[s].keep)
        p = z.softmax(-1).tolist()
        results[s + j] = dict(
            prob=p, decision=decision(p), alpha=a.tolist(), null=e[-1].item(), evidence=e.tolist()
        )
    return reads, results


def summarize(rows):
    summary = {}
    for kind in ["object", "riding"]:
        cases = [r for r in rows if r["kind"] == kind]
        summary[kind] = {}
        for pair in ("UU", "AA", "AB", "BA", "BB"):
            x = [r["pairs"][pair] for r in cases]
            n = len(x)
            pos = sum(r["truth"] for r in cases)
            decisions = [v["decision"] for v in x]
            summary[kind][pair] = dict(
                n=n,
                true=pos,
                false=n - pos,
                correct=sum(
                    d == ("accept" if r["truth"] else "reject") for d, r in zip(decisions, cases)
                ),
                false_accept=sum(
                    d == "accept" and not r["truth"] for d, r in zip(decisions, cases)
                ),
                false_reject=sum(d == "reject" and r["truth"] for d, r in zip(decisions, cases)),
                abstain=decisions.count("abstain"),
                acquirable=sum(r["states"][pair[0]] == 1 for r in cases),
                state_correct=sum(
                    v["prob"].index(max(v["prob"])) == r["states"][pair[0]]
                    for v, r in zip(x, cases)
                ),
                box_recall=sum(r["recall"][pair[0]] for r in cases if r["visible"])
                / sum(r["visible"] for r in cases),
            )
    return summary


def measure(row, q, names, reads, pairs):
    truth, mask = supervision(row, names)
    return dict(
        id=row["id"],
        question=q,
        kind="riding" if len(names) == 2 else "object",
        truth=truth,
        visible=bool(mask.any()),
        concepts=names,
        states={k: state(truth, mask, r.keep.cpu()) for k, r in reads.items()},
        recall={k: float(coverage(mask, r.keep.cpu()).mean()) for k, r in reads.items()},
        kept={k: r.keep.tolist() for k, r in reads.items()},
        pairs=pairs,
    )


def evaluate(folder, out):
    vocab = torch.load(folder / "vocab.pt", weights_only=True, map_location="cpu")
    nets = models(out, len(vocab["yes"]), "cpu")
    records_out = []
    start = time.perf_counter()
    for row, v in banks(folder, "test"):
        for q, names in prompts(row["object"]):
            reads, pairs = predict(nets, v, *inputs(vocab, names))
            records_out.append(measure(row, q, names, reads, pairs))
    report = dict(
        seconds_including_bank_io=time.perf_counter() - start, summary=summarize(records_out)
    )
    (out / "predictions.json").write_text(json.dumps(records_out, allow_nan=False))
    (out / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--banks", type=Path, default=Path("results/banks"))
    p.add_argument("--out", type=Path, default=Path("results/real"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--eval-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    if not a.eval_only:
        savefit(a.banks, a.out, a.epochs)
    evaluate(a.banks, a.out)
