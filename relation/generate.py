"""Held-out one-token forced choice plus unrestricted top-token audit."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import transformers
from PIL import Image

from slots.backbone import MODEL, REV, Backbone, pack

from .data import WORDS, fetch, prompts, records
from .frozen import square
from .score import metrics, pairs
from .train import inputs, measure, models, predict, summarize


def timer(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def text_only(b, q):
    if b.kind == "tiny":
        return b.tokens([1] + b.ids("USER:") + b.ids(q + " ASSISTANT:"))
    chat = [{"role": "user", "content": [{"type": "text", "text": q}]}]
    t = b.processor.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    return b.tokens(b.processor.tokenizer.encode(t, add_special_tokens=True))


def answer(b, x, nvisual):
    ids = [b.ids(w) for w in ["Yes", "No"]]
    assert all(len(v) == 1 for v in ids)
    ii, jj = [i[0] for i in ids]
    assert ii != jj
    if b.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t = timer(b.device)
    z = b.forward(x, "forced_choice")[0]
    elapsed = (timer(b.device) - t) * 1000
    assert b.calls[-1]["layer0_rows"] == len(x)
    return dict(
        yes=bool(z[ii] >= z[jj]),
        margin=float(z[ii] - z[jj]),
        raw_first=b.decode([int(z.argmax())]),
        visual=nvisual,
        prefill=len(x),
        decoder_ms=elapsed,
        peak_bytes=torch.cuda.max_memory_allocated() if b.device.type == "cuda" else None,
    )


@torch.inference_mode()
def run(b, nets, folder, out):
    device = b.device
    vocab = {w: b.tokens(b.ids(w)).float().mean(0) for w in WORDS}
    data = []
    for row in records():
        if row["split"] != "test":
            continue
        with Image.open(folder / (row["id"] + ".jpg")) as im:
            im = square(im)
        for q, names in prompts(row["object"]):
            start = timer(device)
            scene = b.scene(im, q)
            encoded = timer(device)
            reads, checks = predict(nets, scene.bank, *inputs(vocab, names))
            ready = timer(device)
            tests = {"full": (pack(scene, None, "full")[0], 576), "no_image": (text_only(b, q), 0)}
            for label, read in reads.items():
                tests["slots_" + label] = (pack(scene, read)[0], len(read.keep) + len(read.T))
                if label != "U":
                    tests["selection_" + label] = (
                        pack(scene, read, "selection")[0],
                        len(read.keep),
                    )
            # Rotate order to reduce systematic first-run advantage.
            keys = list(tests)
            i = len(data) % len(keys)
            answers = {name: answer(b, *tests[name]) for name in keys[i:] + keys[:i]}
            result = measure(row, q, names, reads, checks)
            result.update(
                answers=answers,
                vision_input_ms=1000 * (encoded - start),
                all_readers_ms=1000 * (ready - encoded),
            )
            data.append(result)
        print("Completed", len(data), "of 48 questions", flush=True)
        (out / "gpu_rows.json").write_text(json.dumps(data, allow_nan=False))
    meta = dict(
        model=MODEL if b.kind == "llava" else "tiny random mechanics ONLY",
        revision=REV,
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        nf4=b.nf4,
        pairs=pairs(),
        vision_calls=b.vision_calls,
        reader=summarize(data),
        median_decoder_ms={
            k: statistics.median(r["answers"][k]["decoder_ms"] for r in data) for k in keys
        },
        median_vision_input_ms=statistics.median(r["vision_input_ms"] for r in data),
        median_three_reads_five_checks_ms=statistics.median(r["all_readers_ms"] for r in data),
    )
    for kind in ["object", "riding"]:
        meta[kind] = metrics(data, kind)
    (out / "gpu_summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["tiny", "llava"], required=True)
    p.add_argument("--images", type=Path, default=Path("results/images"))
    p.add_argument("--weights", type=Path, default=Path("results/real"))
    p.add_argument("--out", type=Path, default=Path("results/gpu"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fetch(a.images, "test")
    torch.set_num_threads(2)
    torch.manual_seed(17)
    b = Backbone(a.model, nf4=a.model == "llava")
    nets = models(a.weights, b.d, b.device)
    result = run(b, nets, a.images, a.out)
    print(result["model"], result["riding"])


if __name__ == "__main__":
    main()
