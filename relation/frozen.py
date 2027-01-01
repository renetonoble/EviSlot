"""Use the same LLaVA-1.5 checkpoint without loading decoder blocks for training."""

import hashlib
import json
import sys
from pathlib import Path

import requests
import torch
from PIL import Image, ImageOps
from transformers import AutoProcessor, CLIPVisionModel, LlavaConfig
from transformers.models.llava.modeling_llava import LlavaMultiModalProjector

from slots.backbone import MODEL, REV

SLICES = {
    "0-131071": "68c4851b69aff5a159986779865470dd25c2c3d06d6a4642d005ce219eb94e91",
    "65944-262734231": "cd8f26cadb59b521c58e7a1061127d95d3ea2f3b51cac7ffd3ccadc165fae7dc",
    "4343955864-4992930199": "f44e81de5fb3c872b6f1d93eccaa68928cae85a249382f4e73ae4088ccedb1bb",
}


def square(im):
    return ImageOps.pad(
        im.convert("RGB"), (336, 336), method=Image.Resampling.BICUBIC, color=(123, 117, 104)
    )


def get(cache):
    cache.mkdir(parents=True, exist_ok=True)
    root = f"https://huggingface.co/{MODEL}/resolve/{REV}/"
    for f in "config.json tokenizer.json tokenizer_config.json special_tokens_map.json preprocessor_config.json processor_config.json chat_template.json".split():
        if not (cache / f).exists():
            r = requests.get(root + f, timeout=60)
            r.raise_for_status()
            (cache / f).write_bytes(r.content)
    for span, expected in SLICES.items():
        p = cache / (span + ".bin")
        if not p.exists():
            with requests.get(
                root + "model-00001-of-00003.safetensors",
                headers={"Range": "bytes=" + span},
                stream=True,
                timeout=220,
            ) as r:
                if r.status_code != 206:
                    raise ValueError("Requires HTTP ranges")
                with p.with_suffix(".part").open("wb") as f:
                    for chunk in r.iter_content(2**20):
                        f.write(chunk)
                p.with_suffix(".part").replace(p)
        with p.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == expected
    raw = (cache / "0-131071.bin").read_bytes()
    header = json.loads(raw[8 : 8 + int.from_bytes(raw[:8], "little")])

    def load(prefix, span, offset):
        path = cache / (span + ".bin")
        block = torch.from_file(str(path), size=path.stat().st_size // 2, dtype=torch.float16)
        out = {}
        for k, t in header.items():
            if k.startswith(prefix):
                a, z = t["data_offsets"]
                assert t["dtype"] == "F16" and a >= offset
                out[k[len(prefix) :]] = block[(a - offset) // 2 : (z - offset) // 2].reshape(
                    t["shape"]
                )
        return out

    cfg = LlavaConfig.from_pretrained(cache)
    proc = AutoProcessor.from_pretrained(cache)
    with torch.device("meta"):
        vision = CLIPVisionModel(cfg.vision_config)
        project = LlavaMultiModalProjector(cfg)
    for module, name in [(vision, "vision_tower."), (project, "multi_modal_projector.")]:
        state = load(name, "4343955864-4992930199", 4343889920)
        module.load_state_dict(state, strict=True, assign=True)
        module.float().eval().requires_grad_(False)
    vision.vision_model.embeddings.position_ids = torch.arange(577).unsqueeze(0)
    emb = load("language_model.model.embed_tokens.", "65944-262734231", 0)["weight"]

    def word(text):
        return emb[proc.tokenizer.encode(text, add_special_tokens=False)].float().mean(0)

    @torch.no_grad()
    def bank(im):
        pixels = proc.image_processor(images=square(im), return_tensors="pt").pixel_values
        x = vision(pixel_values=pixels, output_hidden_states=True).hidden_states[-2]
        v = project(x[:, 1:])[0]
        assert v.shape == (576, 4096) and torch.isfinite(v).all()
        return v.half()

    return bank, word


if __name__ == "__main__":
    from .data import WORDS, fetch, records

    torch.set_num_threads(4)
    folder, out = map(Path, sys.argv[1:])
    fetch(folder)
    out.mkdir(parents=True, exist_ok=True)
    bank, word = get(folder)
    torch.save({w: word(w) for w in WORDS}, out / "vocab.pt")
    for j, r in enumerate(records()):
        p = out / (r["id"] + ".pt")
        if not p.exists():
            with Image.open(folder / (r["id"] + ".jpg")) as im:
                v = bank(im)
            torch.save(v, p.with_suffix(".tmp"))
            p.with_suffix(".tmp").replace(p)
        print(j + 1, flush=True)
