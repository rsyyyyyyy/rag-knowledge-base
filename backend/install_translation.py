"""Install the optional local OPUS-MT English-to-Chinese model. No user data is sent."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

MODEL_DIR = Path(os.getenv("RAG_TRANSLATION_DIR", Path(__file__).parent / "data" / "translation"))
REVISION = "046f55aec303cdee3e0318604406d4df20f1e8ea"
BASE = f"https://huggingface.co/Xenova/opus-mt-en-zh/resolve/{REVISION}/"
# Git blobs use the blob header in their digest. ONNX weights are LFS objects.
FILES = {
    "tokenizer.json": (6380952, "7106ca5b95c748f039dd9adcc13c7542b997762d"),
    "config.json": (1503, "787a84798a695a75720fa01ad2881c8d193c45f2"),
    "onnx/encoder_model_quantized.onnx": (52899742, "d3b7912bf6a9bd27e4c074c2df91d4ff3d5b4bc5f7f6c8d7cc9c805c98fbafee"),
    "onnx/decoder_model_merged_quantized.onnx": (60212804, "023be4f841f4c47cd65fffcbaa81c0d99d7f7e0138f7ba0e03fa220a4e688aff"),
}


def verified(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha1(f"blob {size}\0".encode()) if len(expected) == 40 else hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def install():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=90) as client:
        for name, (size, expected) in FILES.items():
            target = MODEL_DIR / Path(name).name
            if verified(target, size, expected):
                continue
            print("Fetching", name, flush=True)
            with NamedTemporaryFile(dir=MODEL_DIR, delete=False) as stream:
                temp = Path(stream.name)
            try:
                with client.stream("GET", BASE + name) as response, temp.open("wb") as output:
                    response.raise_for_status()
                    for chunk in response.iter_bytes(1 << 20):
                        output.write(chunk)
                        if output.tell() > size:
                            raise ValueError(f"Unexpected model size for {name}")
                if not verified(temp, size, expected):
                    raise ValueError(f"Model verification failed for {name}")
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
    print("Translation model available in", MODEL_DIR)


if __name__ == "__main__":
    install()
