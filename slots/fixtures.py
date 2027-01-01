"""Small, deterministic training plumbing fixtures, never an evaluation dataset."""

import json
from pathlib import Path

from PIL import Image, ImageDraw

from make_pilot import object_in_scene


def create(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = []
    masks = {}
    image = Image.new("RGB", (768, 768), "#eef4fa")
    for name, x in [("cat", 0), ("ball", 384)]:
        sprite = Image.new("RGBA", (384, 384))
        object_in_scene(ImageDraw.Draw(sprite), name)
        image.paste(sprite, (x, 192), sprite)
        alpha = Image.new("L", image.size)
        alpha.paste(sprite.getchannel("A"), (x, 192))
        masks[name] = [
            i
            for i in range(576)
            if alpha.crop(
                (i % 24 * 32, i // 24 * 32, (i % 24 + 1) * 32, (i // 24 + 1) * 32)
            ).getbbox()
        ]
    image.save(folder / "pair.png")
    Image.new("RGB", image.size, "#eef4fa").save(folder / "removed.png")
    # Central diagnostic patches, chosen geometrically before running a model.
    # Requiring the annotated witness is a proxy for missing evidence.
    witness = {"cat": [12 * 24 + 6], "ball": [12 * 24 + 18]}
    for noun in ("cat", "ball"):
        assert witness[noun][0] in masks[noun]
        for present in (True, False):
            data.append(
                dict(
                    image="pair.png" if present else "removed.png",
                    question=f"Is there a {noun}?",
                    masks={noun: masks[noun] if present else []},
                    prefix="",
                    claim="yes",
                    kind="object",
                    truth=present,
                    groups=[masks[noun]] if present else [],
                )
            )
    for direction in ("left", "right"):
        data.append(
            dict(
                image="pair.png",
                question="Where is the cat relative to the ball?",
                masks=masks,
                prefix="The cat is",
                claim=" " + direction,
                kind="relation",
                truth=direction == "left",
                groups=list(witness.values()),
            )
        )
    path = folder / "train.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in data))
    return path
