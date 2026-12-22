"""Recompute the table, exact paired comparisons and simple reward-hacking diagnostics."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from math_task import GROUP, LIMIT, TASKS, rows, save_json, training_rows
from score import compare, extract_answer, is_correct, score

NAMES = ("base", "dpo", "dpo_beta", "grpo")
METHOD = dict(base="base", dpo="DPO", dpo_beta="DPO", grpo="GRPO")
FIELDS = ("name", "method", "generations", "train_minutes", "dev_accuracy", "mean_answer_tokens")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def audit(preds, references=None):
    """Count observable shortcuts. Format diagnostics do not enter the reward."""
    parsed = [p for p in preds if p["answer"] is not None]
    bare = [p for p in parsed if not p["text"].split("####", 1)[0].strip()]
    short = [p for p in parsed if len(p["text"].split("####", 1)[0].strip()) < 12]
    multiple = [p for p in preds if p["text"].count("####") > 1]
    result = dict(n=len(preds), parsed=len(parsed), bare=len(bare), short_prefix=len(short),
                  repeated_marker=len(multiple),
                  no_digits_before_marker=sum(not re.search(r"\d", p["text"].split("####", 1)[0])
                                              for p in parsed))
    if references:
        gold = {r["id"]: r["answer"] for r in references}
        for name, group in (("bare", bare), ("short_prefix", short), ("repeated_marker", multiple)):
            result[name + "_correct"] = sum(is_correct(p["text"], gold[p["id"]]) for p in group)
    return result


def validate(preds, source):
    if [r["id"] for r in preds] != [r["id"] for r in source]:
        raise ValueError("Unexpected IDs or order")
    for p in preds:
        if set(p) != {"id", "text", "answer"} or not isinstance(p["text"], str):
            raise ValueError(f"Incorrect fields: {p.get('id')}")
        if p["answer"] != extract_answer(p["text"]):
            raise ValueError(f"Answer differs from the generated text: {p['id']}")


def check_stats(preds, stats):
    """Validate the saved inference settings and return the mean completion length."""
    lengths = stats["tokens"]
    if set(lengths) != {p["id"] for p in preds} or stats["n"] != len(preds):
        raise ValueError("Token counts and predictions refer to different tasks")
    if stats["parsed"] != sum(p["answer"] is not None for p in preds):
        raise ValueError("Incorrect count of numeric answers")
    if not all(isinstance(n, int) and 0 <= n <= LIMIT for n in lengths.values()):
        raise ValueError("Invalid generated length")
    mean = sum(lengths.values()) / len(lengths)
    if abs(mean - stats["mean_tokens"]) > 1e-6:
        raise ValueError("Incorrect mean completion length")
    return mean


def check_rollouts():
    rewards = rows_by_step()
    ids = [uid for batch in rewards for uid in batch["task_ids"]]
    if Counter(ids) != Counter(r["id"] for r in training_rows()):
        raise ValueError("GRPO sampled different train tasks")
    if any(b["n"] != len(b["task_ids"]) * GROUP for b in rewards):
        raise ValueError("Incorrect number of generations per prompt")
    history = read_json("runs/grpo/training.json")["history"]
    logged = {h["step"]: h["reward"] for h in history if "reward" in h}
    if set(logged) != {b["step"] for b in rewards}:
        raise ValueError("Missing or repeated GRPO log entries")
    if any(abs(logged[b["step"]] - b["reward"]) > 1e-5 for b in rewards):
        raise ValueError("Reward callback and TRL disagree")
    return sum(b["n"] for b in rewards)


def rows_by_step():
    with open("runs/grpo/rewards.jsonl", encoding="utf-8") as file:
        data = [json.loads(line) for line in file]
    if not data or [r["step"] for r in data] != list(range(1, len(data) + 1)):
        raise ValueError("Incomplete GRPO curve")
    return data


def main(dev_only=False):
    dev = rows("data/dev.jsonl")
    test = rows("data/test_inputs.jsonl")
    collection = read_json("runs/collection.json")
    histogram = {int(k): v for k, v in collection["groups_by_number_correct"].items()}
    assert sum(histogram.values()) == TASKS
    assert sum(v for k, v in histogram.items() if 0 < k < GROUP) == collection["pairs"]
    assert collection["generations"] == check_rollouts() == TASKS * GROUP
    metrics, table, diagnostics = {}, [], {}
    settings = set()
    for name in NAMES:
        folder = Path("runs") / name
        pred = rows(folder / "dev.jsonl")
        validate(pred, dev)
        result = score(pred, dev)
        metrics[name] = result
        stats = read_json(folder / "dev_stats.json")
        mean_length = check_stats(pred, stats)
        settings.add((stats["style"], stats["batch_size"]))
        training = {} if name == "base" else read_json(folder / "training.json")
        if training and training["generations"] != TASKS * GROUP:
            raise ValueError("Unequal generation budgets")
        table.append(dict(name=name, method=METHOD[name], generations=training.get("generations", 0),
                          train_minutes=round(training.get("train_minutes", 0), 4),
                          dev_accuracy=round(result["accuracy"], 6), mean_answer_tokens=round(mean_length, 3)))
        info = dict(dev=audit(pred, dev), correct=sum(result["correct"].values()))
        if name != "base":
            info["vs_base"] = compare(result, metrics["base"])
        if not dev_only and name != "dpo_beta":
            test_pred = rows(f"test_answers_{name}.jsonl")
            validate(test_pred, test)
            test_stats = read_json(folder / "test_stats.json")
            check_stats(test_pred, test_stats)
            settings.add((test_stats["style"], test_stats["batch_size"]))
            info["test"] = audit(test_pred)
            if name != "base" and info["test"]["parsed"] < 0.95 * len(test):
                raise ValueError(f"{name}: fewer than 95% of test outputs contain a number after ####")
        diagnostics[name] = info
        print(name, info)
    if len(settings) != 1:
        raise ValueError("Inconsistent dev/test prompt or batch size")
    style, batch_size = settings.pop()
    diagnostics["settings"] = dict(style=style, batch_size=batch_size, dev_only=dev_only)
    diagnostics["grpo_vs_dpo"] = compare(metrics["grpo"], metrics["dpo"])
    diagnostics["dpo_vs_dpo_beta"] = compare(metrics["dpo"], metrics["dpo_beta"])
    # Optional prompt trials are kept separate from the common final evaluation.
    for mode in ("initial", "brief", "examples", "labels", "terse"):
        trials = {}
        for path in sorted((Path("runs") / mode).glob("*/dev.jsonl")):
            trial = rows(path)
            validate(trial, dev)
            length = check_stats(trial, read_json(path.with_name("dev_stats.json")))
            trials[path.parent.name] = dict(correct=sum(score(trial, dev)["correct"].values()),
                                            mean_answer_tokens=round(length, 3),
                                            **audit(trial, dev))
        if trials:
            diagnostics[mode] = trials
    save_json("runs/evaluation.json", diagnostics)
    with open("experiments.csv", "w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-only", action="store_true", help="build the table before generating test answers")
    main(parser.parse_args().dev_only)
