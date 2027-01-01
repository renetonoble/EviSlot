"""Single-example reference objectives. Supervision is isolated from inference."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from .backbone import pack
from .core import Budget, bind
from .decode import lesion


@dataclass
class Example:
    scene: object
    masks: dict
    prefix: list
    token: int
    truth: bool
    groups: list
    kind: str


def label(truth, groups, kept):
    """Human truth + annotated evidence coverage, never an attention pseudo-label."""
    if type(truth) is not bool:
        raise ValueError("Supply independent boolean truth")
    if not truth:
        return 2
    if not groups or not all(groups):
        raise ValueError("A true claim requires evidence groups")
    return 0 if all(set(g).intersection(kept) for g in groups) else 1


def examples(b, path, mode):
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        with Image.open(Path(path).parent / row["image"]) as image:
            scene = b.scene(image.convert("RGB"), row["question"], mode)
        if set(row["masks"]) != set(scene.concepts):
            raise ValueError(f"Supply masks for the exact extracted phrases {scene.concepts}")
        masks = row["masks"]
        groups = row["groups"]
        for ids in list(masks.values()) + groups:
            if not isinstance(ids, list) or any(
                type(i) is not int or not 0 <= i < 576 for i in ids
            ):
                raise ValueError("Use patch IDs from 0 to 575")
        if row["kind"] not in ("object", "relation", "attribute", "number"):
            raise ValueError("Unknown claim kind")
        if row["kind"] == "relation" and row["truth"] and len(groups) < 2:
            raise ValueError("A positive relation needs evidence for both arguments")
        label(row["truth"], groups, [])
        prefix = b.ids(row.get("prefix", ""))
        continuation = b.ids(row.get("prefix", "") + row["claim"])
        if continuation[: len(prefix)] != prefix or len(continuation) <= len(prefix):
            raise ValueError("Use an annotated token boundary at the claim")
        yield Example(
            scene, masks, prefix, continuation[len(prefix)], row["truth"], groups, row["kind"]
        )


def alignment(head, read, ex):
    losses, indices = [], []
    for i, phrase in enumerate(ex.scene.concepts):
        ids = ex.masks[phrase]
        a = read.A[i]
        if not ids:
            losses.append(-a[-1].clamp_min(1e-8).log())
            continue
        indices.append(i)
        y = torch.zeros_like(a[:-1])
        y[ids] = 1
        # Per-patch comparison with the null key. Raw A is categorical.
        p = (a[:-1] / (a[:-1] + a[-1]).clamp_min(1e-8)).clamp(1e-6, 1 - 1e-6)
        dice = 1 - (2 * (p * y).sum() + 1e-6) / (p.sum() + y.sum() + 1e-6)
        patch = head.values(read.V[ids]).mean(0)
        cosine = F.cosine_similarity(patch, read.Q[i], dim=0)
        losses.append(F.binary_cross_entropy(p, y) + dice + 1 - cosine)
    if not losses:
        return read.A.sum() * 0
    total = torch.stack(losses).mean()
    if len(indices) > 1:
        scores = F.normalize(read.U[indices], dim=-1) @ F.normalize(read.Q[indices], dim=-1).T
        total = total + F.cross_entropy(
            scores / 0.07, torch.arange(len(indices), device=scores.device)
        )
    return total


def trainable(b, stage):
    enabled = []
    for name, p in b.tunable().items():
        judge = name.startswith(("slots.judge_", "slots.verifier.", "slots.refresh."))
        reader = name.startswith(
            ("slots.keys.", "slots.values.", "slots.generic", "slots.concept.", "slots.null")
        )
        active = {"T1": reader, "T2": not judge, "T3": judge, "T4": True}[stage]
        p.requires_grad_(active)
        p.grad = None
        if active:
            enabled.append(p)
    return enabled


def teacher(b, ex):
    with torch.no_grad(), b.teacher():
        x, _ = pack(ex.scene, None, "full")
        return b.forward(torch.cat((x, b.tokens(ex.prefix))), "teacher")[0]


def prepare_claim(b, ex, read):
    x, pos = pack(ex.scene, read)
    x = torch.cat((x, b.tokens(ex.prefix)))
    z = b.forward(x, "hard")[0]
    word = b.tokens([ex.token])
    attn = b.forward(torch.cat((x, word)), "claim", attention=True)[1]
    alpha, E, mass = bind(attn, pos, read.A)
    bound = int(alpha.argmax())
    counter = lesion(b, x, [pos[bound]])
    delta = z[ex.token] - counter[ex.token]
    target = label(ex.truth, ex.groups, read.keep.tolist())
    return x, word, bound, E, mass, delta, target


def losses(b, ex, stage, budget, temp, target_ratio, cache=None):
    h = b.slots
    if cache is None:
        r = h(ex.scene.bank, ex.scene.words, budget, temp)
        full = None if stage == "T1" else teacher(b, ex)
    else:
        r, full, claim = cache
    parts = {}
    if stage != "T3":
        parts["align"] = alignment(h, r, ex)
    if stage in ("T2", "T4"):
        # All keys during training, with differentiable log-gate attention bias.
        # Hard packing is independently exercised for the verifier and inference.
        start = len(ex.scene.before)
        x = torch.cat(
            (
                ex.scene.before,
                ex.scene.bank,
                r.T.to(ex.scene.bank.dtype),
                ex.scene.after,
                b.tokens(ex.prefix),
            )
        )
        bias = torch.zeros((len(x), len(x)), device=x.device)
        bias[:, start : start + len(r.V)] = r.gate.clamp_min(1e-7).log()
        bias = bias.masked_fill(torch.ones_like(bias, dtype=torch.bool).triu(1), -torch.inf)
        student = b.forward(x, "soft", mask=bias[None, None].to(x.dtype))[0]
        # A false candidate is verifier data, never a positive LM target.
        parts["suf"] = F.kl_div(student.log_softmax(0), full.softmax(0), reduction="sum")
        error = r.gate.mean() - target_ratio
        parts["budget"] = h.dual.detach().clone() * error + 0.5 * error.square()
    if stage in ("T3", "T4"):
        if cache is None:
            claim = prepare_claim(b, ex, r)
        x, word, bound, E, mass, delta, target = claim
        verdict, _ = h.verify(r, E, word[0], delta, mass)
        parts["ver"] = F.cross_entropy(verdict[None], torch.tensor([target], device=b.device))
        if stage == "T4" and target == 0:
            parts["nec"] = F.relu(0.2 - delta)
        if target == 1:
            _, _, extra = h.reread(r, r.Q[bound : bound + 1], word[0])
            retry = b.forward(torch.cat((x, extra.to(x.dtype))), "refresh_train")[0]
            parts["acq"] = (retry.log_softmax(0)[ex.token] - full.log_softmax(0)[ex.token]).square()
    return parts, r.gate.mean().detach()


def train(b, data, stages, epochs=1, ratio=0.22, budget=Budget()):
    if not data or epochs < 1 or not 0 < ratio <= 1 or budget.fixed is not None:
        raise ValueError("Training requires examples, positive epochs, ratio and adaptive budget")
    history = []
    for stage in stages:
        params = trainable(b, stage)
        optimizer = torch.optim.AdamW(params, lr=1e-5 if stage == "T4" else 1e-4)
        cached = []
        if stage == "T3":
            with torch.no_grad():
                for ex in data:
                    r = b.slots(ex.scene.bank, ex.scene.words, budget)
                    cached.append((r, teacher(b, ex), prepare_claim(b, ex, r)))
        for epoch in range(epochs):
            temp = max(0.05, 0.5 * 0.7**epoch)
            for i, ex in enumerate(data):
                optimizer.zero_grad(set_to_none=True)
                parts, soft = losses(
                    b, ex, stage, budget, temp, ratio, cached[i] if cached else None
                )
                # Unit coefficients for the reference experiment, not tuned values.
                loss = sum(parts.values())
                if not torch.isfinite(loss):
                    raise FloatingPointError(stage)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                if stage in ("T2", "T4"):
                    b.slots.dual.add_(0.1 * (soft - ratio)).clamp_(min=0)
                history.append(
                    dict(
                        stage=stage,
                        epoch=epoch,
                        row=i,
                        kind=ex.kind,
                        loss={k: float(v.detach()) for k, v in parts.items()},
                        grad_norm=float(norm),
                        soft_ratio=float(soft),
                        dual=float(b.slots.dual),
                        temperature=temp,
                    )
                )
    return history
