"""Draw three controlled object-present/absent pairs. No external images."""
import json
from pathlib import Path

from PIL import Image, ImageDraw


def object_in_scene(d, key):
    if key == "cat":
        d.line([(191, 231), (165, 211), (160, 182)], fill="#a34d24", width=11)
        d.ellipse((177, 183, 254, 254), fill="#a34d24")
        d.polygon([(224, 177), (225, 134), (246, 156), (269, 146), (275, 184)], fill="#a34d24")
        d.ellipse((219, 155, 279, 209), fill="#a34d24")
        for x in (239, 260):
            d.ellipse((x, 175, x+5, 180), fill="#fff2ad")
        d.polygon([(246, 187), (254, 187), (250, 192)], fill="#532323")
        for s in (-1, 1):
            for delta in (-4, 4):
                d.line((250+s*8, 192, 250+s*37, 192+delta), fill="#542b22", width=2)
    elif key == "chair":
        for x in (156, 235):
            d.rectangle((x, 173, x+12, 251), fill="#283b51")
        d.rounded_rectangle((146, 113, 260, 187), radius=13, fill="#547398")
        d.rounded_rectangle((140, 195, 269, 224), radius=8, fill="#3a577b")
    elif key == "ball":
        d.ellipse((140, 151, 260, 271), fill="#df711e", outline="#803416", width=4)
        d.line((200, 153, 200, 269), fill="#803416", width=4)
        d.arc((163, 152, 236, 270), 275, 85, fill="#803416", width=4)
        d.arc((162, 152, 236, 270), 95, 265, fill="#803416", width=4)
        d.line((143, 211, 257, 211), fill="#803416", width=4)


def make(out):
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for key, bg in zip(("cat", "chair", "ball"), ("#fff4de", "#eff8ff", "#faf2ff")):
        for present in (True, False):
            image = Image.new("RGB", (384, 384), bg)
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 267, 383, 383), fill="#d5c7b2")
            draw.line((0, 267, 383, 267), fill="#b6a48d", width=3)
            if present:
                object_in_scene(draw, key)
            label = "yes" if present else "no"
            name = f"{key}-{label}"
            image.save(out / f"{name}.png")
            cases.append({"id": name, "image": f"{name}.png",
                          "question": f"Is there a {key}?", "expected": label})
    (out / "cases.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    make(Path(__file__).resolve().parent / "pilot")
