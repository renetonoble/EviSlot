import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch
from PIL import Image, ImageDraw, ImageOps

MANIFEST = Path(__file__).with_name("manifest.json")
LOCK = "d02a49a587669d274a49c351d93f18f1a2a5c1f015f953b5ad5ae0dfbadd74bc"
NOUNS = ("horse", "bicycle")
WORDS = ("person", "horse", "bicycle", "riding", "yes")


def records():
    assert hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == LOCK
    rows = json.loads(MANIFEST.read_text())
    for field in ("author", "id", "source", "sha256"):
        assert len(set(r[field] for r in rows)) == 40
    return rows


def fetch(folder, split=None):
    folder.mkdir(parents=True, exist_ok=True)

    def one(r):
        path = folder / (r["id"] + ".jpg")
        if not path.exists():
            for trial in range(3):
                try:
                    resp = requests.get(
                        "https://open-images-dataset.s3.amazonaws.com/validation/" + path.name,
                        timeout=50,
                    )
                    resp.raise_for_status()
                    break
                except requests.RequestException:
                    if trial == 2:
                        raise
            if hashlib.sha256(resp.content).hexdigest() != r["sha256"]:
                raise ValueError(path.name)
            path.write_bytes(resp.content)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
        with Image.open(path) as im:
            assert list(im.size) == r["size"]
            a = list(ImageOps.grayscale(im.resize((9, 8))).tobytes())
            return [a[i] > a[i + 1] for i in range(72) if i % 9 != 8]

    with ThreadPoolExecutor(4) as pool:
        sig = list(pool.map(one, [r for r in records() if split in (None, r["split"])]))
    md = min(sum(x != y for x, y in zip(a, b)) for i, a in enumerate(sig) for b in sig[:i])
    print(len(sig), "photos verified, min dHash distance", md, flush=True)
    if md < 5:
        raise ValueError("Check near duplicates")


def prompts(noun):
    return [(f"Is there a {n}?", [n]) for n in NOUNS] + [
        (f"Is a person riding a {noun}?", ["person", noun])
    ]


def mask(r, noun):
    w, h = r["size"]
    raw = Image.new("L", (w, h))
    for x, y, u, v in r["boxes"].get(noun, []):
        ImageDraw.Draw(raw).rectangle((x * w, y * h, u * w, v * h), fill=255)
    im = ImageOps.pad(raw, (336, 336), method=Image.Resampling.NEAREST, color=0)
    return torch.tensor(
        [im.getpixel((7 + 14 * (i % 24), 7 + 14 * (i // 24))) > 0 for i in range(576)]
    )


def supervision(r, concepts):
    return (r["riding"] if len(concepts) == 2 else concepts[0] == r["object"]), torch.stack(
        [mask(r, n) for n in concepts]
    )
