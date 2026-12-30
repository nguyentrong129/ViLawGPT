"""Fetch only the pinned public E5 weights and tokenizer. No remote code."""

import hashlib
import shutil
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/intfloat/multilingual-e5-base/resolve/d128750597153bb5987e10b1c3493a34e5a4502a/onnx/"
FILES = {
    "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
    "model_qint8_avx512_vnni.onnx": "2523551878658b305550d8759443822dbfda9ed9c8012ef2c354ba2c5b9de503",
}


def checksum(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / ".models"
    folder.mkdir(exist_ok=True)
    for name, expected in FILES.items():
        path = folder / name
        if path.exists() and checksum(path) == expected:
            continue
        part = folder / (name + ".tmp")
        with (
            urllib.request.urlopen(BASE + name, timeout=90) as response,
            part.open("wb") as f,
        ):
            shutil.copyfileobj(response, f)
        if checksum(part) != expected:
            raise ValueError(name)
        part.replace(path)
