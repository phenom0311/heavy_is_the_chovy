"""Download pinned public weights for local area classification. No image upload."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

if __package__:
    from .area_labels import MODEL_DIR
else:
    from area_labels import MODEL_DIR

REV = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
FILES = {
    "pytorch_model.bin": "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
    "vocab.json": "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
    "merges.txt": "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
}


def verified(path: Path, checksum: str):
    digest = sha256()
    with path.open("rb") as file:
        while block := file.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest() == checksum


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for filename, checksum in FILES.items():
        dest = MODEL_DIR / filename
        if dest.exists() and verified(dest, checksum):
            print("verified", filename)
            continue
        temp = dest.with_suffix(".part")
        url = f"https://huggingface.co/openai/clip-vit-base-patch32/resolve/{REV}/{filename}"
        print("downloading", filename)
        with urlopen(url, timeout=120) as response, temp.open("wb") as out:
            while block := response.read(1024 * 1024):
                out.write(block)
        if not verified(temp, checksum):
            raise ValueError(f"Checksum mismatch for {filename}")
        temp.replace(dest)


if __name__ == "__main__":
    main()
