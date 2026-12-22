"""Build the small source and PEFT archives for transfer to/from a Colab VM."""
import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

SOURCES = ("requirements.txt", "prepare_data.py", "tools_data.py", "training_data.py",
           "predict.py", "train.py", "experiments.py", "verify.py", "pack.py", "tests/test_hw3.py")
ADAPTER = ("adapter_config.json", "adapter_model.safetensors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, help="pack this PEFT directory instead of the source")
    args = parser.parse_args()
    name = Path("hw3-adapter.zip" if args.adapter else "hw3-colab.zip")
    files = ADAPTER if args.adapter else SOURCES
    root = args.adapter or Path(".")
    for filename in files:
        if not (root / filename).is_file():
            raise FileNotFoundError(root / filename)
    with ZipFile(name, "w", compression=ZIP_DEFLATED) as out:
        for filename in files:
            out.write(root / filename, filename)
    print(sha256(name.read_bytes()).hexdigest(), name)


if __name__ == "__main__":
    main()
