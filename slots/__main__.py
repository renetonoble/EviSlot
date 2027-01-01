"""Run from repo root with python -m slots --help."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from PIL import Image

from .backbone import MODEL, REV, Backbone
from .core import CLASSES, Budget
from .decode import decode
from .evaluate import score_file
from .fixtures import create
from .training import examples, train


def save(b, path, meta):
    state = {k: p.detach().cpu() for k, p in b.tunable().items()}
    torch.save(dict(meta=meta, params=state, dual=b.slots.dual.cpu()), path)


def restore(b, path, seed):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    meta = ck["meta"]
    if (
        meta["nf4"] != b.nf4
        or meta["model"] != b.kind
        or meta["revision"] != REV
        or (b.kind == "tiny" and meta["seed"] != seed)
    ):
        raise ValueError("Backbone or tiny seed mismatch")
    params = b.tunable()
    if params.keys() != ck["params"].keys():
        raise ValueError("Unexpected checkpoint parameter set")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(ck["params"][name])
        b.slots.dual.copy_(ck["dual"])
    return meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("smoke", "train", "fixtures", "score"))
    p.add_argument("--model", choices=["tiny", "llava"], default="tiny")
    p.add_argument("--nf4", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/slots"))
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--image", type=Path, default=Path("pilot/cat-yes.png"))
    p.add_argument("--question", default="Is there a cat?")
    p.add_argument("--parser", choices=["rules", "spacy"], default="rules")
    p.add_argument("--claims", choices=["rules", "spacy", "all", "none"], default="rules")
    p.add_argument("--policy", choices=["observe", "experimental"], default="observe")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--fixed", type=int)
    p.add_argument("--low", type=int, default=64)
    p.add_argument("--high", type=int, default=288)
    p.add_argument("--refresh-size", choices=[1, 2], type=int, default=1)
    p.add_argument("--max-refresh", choices=[0, 1, 2], type=int, default=2)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument(
        "--profile",
        action="store_true",
        help="Replay for supported operator FLOPs, separate from timing",
    )
    p.add_argument("--compare", action="store_true")
    p.add_argument("--data", type=Path)
    p.add_argument(
        "--stages", nargs="+", choices=["T1", "T2", "T3", "T4"], default=["T1", "T2", "T3", "T4"]
    )
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--ratio", type=float, default=0.22)
    args = p.parse_args(argv)
    if args.action == "fixtures":
        print(create(args.out))
        return
    if args.action in ("train", "score") and not args.data:
        p.error("--data required")
    if args.action == "score":
        print(json.dumps(score_file(args.data), indent=2))
        return
    if args.action == "train" and args.fixed is not None:
        p.error("Use adaptive training. --fixed is an inference ablation.")
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    b = Backbone(args.model, args.nf4)
    budget = Budget(args.low, args.high, args.fixed)
    budget.validate(576)
    source = restore(b, args.checkpoint, args.seed) if args.checkpoint else None
    args.out.mkdir(parents=True, exist_ok=True)
    optimized = list(source["optimized"]) if source else []
    if args.action == "train":
        optimized.extend(args.stages)
    meta = dict(
        optimized=optimized,
        model=args.model,
        seed=args.seed,
        revision=REV,
        nf4=args.nf4,
        backbone=MODEL if args.model == "llava" else "random tiny LLaVA, synthetic token IDs",
        new_parameters=sum(p.numel() for p in b.tunable().values()),
        slots_status="untrained"
        if not set(optimized).intersection({"T1", "T2", "T4"})
        else "optimization exercised, quality unknown",
        verifier_status="untrained and uncalibrated"
        if not set(optimized).intersection({"T3", "T4"})
        else "uncalibrated, no evaluation",
        classes=CLASSES,
        budget=asdict(budget),
        device=str(b.device),
        torch=str(torch.__version__),
        parser=args.parser,
    )
    if args.action == "train":
        data = list(examples(b, args.data, args.parser))
        history = train(b, data, args.stages, args.epochs, args.ratio, budget)
        meta.update(stages=args.stages, epochs=args.epochs, ratio=args.ratio)
        save(b, args.out / "adapter.pt", meta)
        report = dict(meta=meta, history=history)
        print("Optimizer steps", len(history), "No performance claims")
    else:
        variants = ("full", "selection", "slots") if args.compare else ("slots",)
        with Image.open(args.image) as src:
            image = src.convert("RGB")
        report = dict(
            meta=meta,
            question=args.question,
            claims=args.claims,
            refresh_size=args.refresh_size,
            max_refresh=args.max_refresh,
            alpha=args.alpha,
            beta=args.beta,
            runs={},
        )
        print(meta["backbone"], "|", meta["verifier_status"])
        for variant in variants:
            options = dict(
                budget=budget,
                steps=args.steps,
                variant=variant,
                concept_mode=args.parser,
                claim_mode=args.claims,
                policy=args.policy,
                refresh_size=args.refresh_size,
                max_refresh=args.max_refresh,
                weight=args.alpha,
                beta=args.beta,
            )
            result = decode(b, image, args.question, **options)
            if args.profile:
                # Supported ops only. Trace a separate identical run, outside timing.
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True
                ) as profile:
                    replay = decode(b, image, args.question, **options)
                if (
                    replay["generated_ids"] != result["generated_ids"]
                    or replay["calls"] != result["calls"]
                ):
                    raise RuntimeError("Profile replay diverged")
                result["profile_operator_flops"] = {
                    item.key: item.flops for item in profile.key_averages() if item.flops
                }
            report["runs"][variant] = result
            print(variant, result["counts"], "total ms", round(result["ms"]["total"], 2))
            print("Generated", result["generated_text"])
    dest = args.out / (args.action + ".json")
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(dest)


if __name__ == "__main__":
    main()
