"""Run independent training processes and re-score saved dev predictions."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from tools_data import read_rows

BASELINES = ["base", "three"]
VARIANTS = {
    "lora8": ["--rank", "8"],
    "lora16": ["--rank", "16"],
    "attention16": ["--rank", "16", "--layers", "attention"],
    "qlora16": ["--rank", "16", "--nf4"],
}
DEV = Path("data/dev.jsonl")
TEST = Path("data/test_inputs.jsonl")
COLUMNS = ["name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy"]


def run(*arguments):
    print("+", *arguments, flush=True)
    subprocess.run([sys.executable, "-u", *arguments], check=True)


def evaluate(name):
    from score import score

    folder = Path("runs") / name
    preds = read_rows(folder / "dev.jsonl")
    references = read_rows(DEV)
    if [p["id"] for p in preds] != [r["id"] for r in references]:
        raise ValueError(f"{name}: dev IDs differ")
    metrics = score(preds, references)
    metrics.pop("details")
    info = {"trainable_params": 0, "train_minutes": 0, "peak_memory_gb": ""}
    if name not in BASELINES:
        info = json.loads((folder / "training.json").read_text(encoding="utf-8"))
    row = dict(name=name, trainable_params=info["trainable_params"],
               train_minutes=round(info["train_minutes"], 4),
               peak_memory_gb=info["peak_memory_gb"], dev_accuracy=round(metrics["accuracy"], 6))
    if row["peak_memory_gb"] != "":
        row["peak_memory_gb"] = round(row["peak_memory_gb"], 4)
    print(name, metrics, flush=True)
    (folder / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    return row


def experiment(name):
    folder = Path("runs") / name
    adapter = "none"
    if name not in BASELINES:
        adapter = folder / "adapter"
        options = ["--positives", "512", *VARIANTS[name]] if name in VARIANTS else []
        run("train.py", "--output", adapter, *options)
        (folder / "training.json").write_bytes((adapter / "training.json").read_bytes())
    extra = ["--three-shot"] if name == "three" else []
    run("predict.py", "--adapter", adapter, "--input", DEV, "--output", folder / "dev.jsonl", *extra)
    evaluate(name)
    if name in ("base", "final"):
        filename = "test_answers_base.jsonl" if name == "base" else "test_answers.jsonl"
        run("predict.py", "--adapter", adapter, "--input", TEST, "--output", filename)


def summarize():
    rows = [evaluate(name) for name in [*BASELINES, *VARIANTS, "final"]]
    with open("experiments.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=[*BASELINES, *VARIANTS, "final", "summary"])
    for stage in parser.parse_args().stages:
        if stage == "summary":
            summarize()
        else:
            experiment(stage)


if __name__ == "__main__":
    main()
