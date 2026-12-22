"""Fetch only the course splits and scorer. Verify the original Git blob IDs."""
import hashlib
import time
from pathlib import Path
from urllib.request import urlopen

REVISION = "6bd8165e1b533c07225363bdc9271e70e660ed25"
URL = f"https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/{REVISION}/homeworks/hw03_lora_tools"
BLOBS = {
    "data/train.jsonl": "c681d3fc84e49e92eae571b1f7da24199dbc9761",
    "data/dev.jsonl": "980643f0142e9f89d18aa8fdf2781d641c9bfb51",
    "data/test_inputs.jsonl": "cc13f6c2ff39db186031eeb3fa09890a4bda1dd9",
    "score.py": "b20f4480c281764be6173e7a37e596ceb1514d4b",
}


def blob_id(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def prepare():
    for name, expected in BLOBS.items():
        path = Path(name)
        if path.exists():
            if blob_id(path.read_bytes().replace(b"\r\n", b"\n")) != expected:
                raise ValueError(f"{path} differs from the original. Move it before retrying.")
            continue
        for attempt in range(3):
            try:
                with urlopen(f"{URL}/{name}", timeout=90) as response:
                    data = response.read()
                if blob_id(data) != expected:
                    raise ValueError(f"Bad checksum for {name}")
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(name, len(data), "bytes")


if __name__ == "__main__":
    prepare()
