"""Restore just the two trained readers and their fit record. No notebook execution."""

import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

EXPECTED = {
    "A.pt": "96630d18d804c9a8cc576da9bb80c73bbb58d3ca7ea3c9e5120f57a3fb339e5b",
    "B.pt": "3d1d4f0867b04d21dfa7c1c5c1d232f77a462e87b1254b0b1b243088ab394c62",
    "train.json": "266b66a69897f10b3328c418df361698145b55003c3744986eb2c15804ccfa1d",
}


def restore():
    root = Path(__file__).resolve().parent
    book = json.loads((root / "EviSlot-Relations-T4.ipynb").read_text())
    cell = "".join(book["cells"][2]["source"])
    payload = base64.b64decode(cell.split("'''")[1])
    target = root / "results" / "real"
    verified = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name, digest in EXPECTED.items():
            member = archive.getinfo("results/real/" + name)
            if member.file_size > 1024 * 1024:
                raise ValueError(name)
            data = archive.read(member)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}")
            dest = target / name
            if dest.exists() and dest.read_bytes() != data:
                raise FileExistsError(f"Preserve the existing {dest} before restoring")
            verified[dest] = data
    target.mkdir(exist_ok=True, parents=True)
    for path, data in verified.items():
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        print("Verified", path.name)


if __name__ == "__main__":
    restore()
