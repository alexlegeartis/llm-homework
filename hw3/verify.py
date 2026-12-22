"""Check stored predictions and experiment summaries without loading the model."""
import argparse
import csv
import json
from pathlib import Path

from experiments import BASELINES, DEV, TEST, VARIANTS
from tools_data import read_rows


def validate(path, input_path):
    from score import norm_calls

    predictions = read_rows(path)
    if [r["id"] for r in predictions] != [r["id"] for r in read_rows(input_path)]:
        raise ValueError(f"{path}: wrong IDs, order or count")
    for row in predictions:
        if set(row) != {"id", "calls"}:
            raise ValueError(f"{path}: invalid keys for {row['id']}")
        if row["calls"] is not None and norm_calls(row["calls"]) is None:
            raise ValueError(f"{path}: malformed calls for {row['id']}")
    valid = sum(r["calls"] is not None for r in predictions)
    print(f"{path}: {valid}/{len(predictions)} parsed")
    return valid / len(predictions)


def check_table():
    from score import score

    refs = read_rows(DEV)
    with open("experiments.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if [r["name"] for r in rows] != [*BASELINES, *VARIANTS, "final"]:
        raise ValueError("Missing or repeated experiment")
    for row in rows:
        folder = Path("runs") / row["name"]
        path = folder / "dev.jsonl"
        validate(path, DEV)
        metrics = score(read_rows(path), refs)
        if round(metrics["accuracy"], 6) != float(row["dev_accuracy"]):
            raise ValueError(f"{folder}: dev accuracy differs from experiments.csv")
        if row["name"] not in BASELINES:
            training = json.loads((folder / "training.json").read_text(encoding="utf-8"))
            for key in ["trainable_params", "train_minutes", "peak_memory_gb"]:
                if round(training[key], 4) != float(row[key]):
                    raise ValueError(f"{folder}: {key} mismatch")


def check_replay(path):
    from score import norm_calls

    original = {r["id"]: norm_calls(r["calls"]) for r in read_rows("test_answers.jsonl")}
    replay = read_rows(path)
    matches = sum(original[r["id"]] == norm_calls(r["calls"]) for r in replay)
    print(f"Replay: {matches}/{len(replay)} normalized predictions identical")
    if matches / len(replay) < 0.9:
        raise ValueError("Less than 90% agreement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="predictions for a test subset")
    args = parser.parse_args()
    validate("test_answers_base.jsonl", TEST)
    if validate("test_answers.jsonl", TEST) < 0.95:
        raise ValueError("Less than 95% of adapter predictions parsed")
    check_table()
    if args.replay:
        check_replay(args.replay)


if __name__ == "__main__":
    main()
