"""Prepare public fixtures for the optional browser tests, preserving local files."""
from hashlib import sha256
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
URL = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/"
EXPECTED = {
    "coffee.png": "cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7",
    "astronaut.png": "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5",
    "pilot-cat.png": "930b5628a9780b6595c289bf4d801c3921a6f4a91107e942d446040940782033",
}


def main():
    folder = HERE / "examples"
    folder.mkdir(exist_ok=True)
    for name, digest in EXPECTED.items():
        dest = folder / name
        if dest.exists():
            raw = dest.read_bytes()
        elif name == "pilot-cat.png":
            raw = (HERE.parent / "pilot" / "cat-yes.png").read_bytes()
        else:
            raw = subprocess.check_output(
                ["curl", "-fsSL", "--retry", "2", "--max-time", "90", URL + name])
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected bytes for {name}. No file replaced.")
        if not dest.exists():
            with dest.open("xb") as output:
                output.write(raw)
        print("Verified", name)


if __name__ == "__main__":
    main()
