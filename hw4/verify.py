"""Check the training budget and optional replay files. Requires the official scorer."""
import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

from collect_pairs import PAIRS, SAMPLES, build_pairs
from evaluate import NAMES, audit, check_stats, read_json, rows_by_step, validate
from math_task import GROUP, LIMIT, TASKS, rows, save_json, training_rows, write_jsonl
from score import extract_answer, is_correct, same_number

REPLAY = Path("data/replay.jsonl")


def subset():
    return Random(2026).sample(rows("data/test_inputs.jsonl"), 96)


def training_audit():
    train = training_rows()
    samples = rows(SAMPLES)
    pairs, hist = build_pairs(train, samples)
    if pairs != rows(PAIRS):
        raise ValueError("Stored pairs do not match base rollouts")
    collection = read_json("runs/collection.json")
    assert {str(k): v for k, v in hist.items()} == collection["groups_by_number_correct"]
    assert all(0 <= s["length"] <= LIMIT for r in samples for s in r["solutions"])
    assert len(pairs) == collection["pairs"]
    pair_audit = dict(correct=sum(k * v for k, v in hist.items()), pairs=len(pairs),
                      rejected_unparsed=sum(extract_answer(p["rejected"]) is None for p in pairs))
    with open("outputs/rollouts.jsonl", encoding="utf-8") as file:
        raw = [json.loads(line) for line in file]
    gold = {r["id"]: r["answer"] for r in train}
    assert Counter(r["task_id"] for r in raw) == Counter({uid: GROUP for uid in gold})
    correct_by_id = Counter()
    for r in raw:
        assert r["reward"] == float(is_correct(r["text"], gold[r["task_id"]]))
        correct_by_id[r["task_id"]] += int(r["reward"])
    for b in rows_by_step():
        group = [r for r in raw if r["step"] == b["step"]]
        assert len(group) == b["n"]
        assert Counter(r["task_id"] for r in group) == Counter({uid: GROUP for uid in b["task_ids"]})
        assert sum(r["reward"] for r in group) / len(group) == b["reward"]
        assert sum(extract_answer(r["text"]) is not None for r in group) == b["formatted"]
    answers = [dict(id=r["task_id"], text=r["text"], answer=extract_answer(r["text"])) for r in raw]
    result = audit(answers, train)
    result["correct"] = int(sum(r["reward"] for r in raw))
    result["groups_by_number_correct"] = dict(sorted(Counter(correct_by_id.values()).items()))
    result["mixed_groups"] = sum(0 < k < GROUP for k in correct_by_id.values())
    assert len(raw) == TASKS * GROUP == collection["generations"]
    save_json("runs/dpo/pair_audit.json", pair_audit)
    save_json("runs/grpo/rollout_audit.json", result)
    print("Validated DPO pairs", pair_audit)
    print("Validated GRPO rewards", result)


def check_saved():
    test = rows("data/test_inputs.jsonl")
    dev = rows("data/dev.jsonl")
    assert len(test) == 1319 and len(dev) == 300
    for name in NAMES:
        pred = rows(f"runs/{name}/dev.jsonl")
        validate(pred, dev)
        check_stats(pred, read_json(f"runs/{name}/dev_stats.json"))
        if name == "dpo_beta":
            continue
        answers = rows(f"test_answers_{name}.jsonl")
        validate(answers, test)
        stats = read_json(f"runs/{name}/test_stats.json")
        parsed = sum(r["answer"] is not None for r in answers)
        check_stats(answers, stats)
        if name != "base":
            assert parsed >= 0.95 * len(test)
            replay = rows(f"runs/{name}/replay.jsonl")
            validate(replay, subset())
            original = {p["id"]: p["answer"] for p in answers}
            matches = sum(same_number(r["answer"], original[r["id"]]) for r in replay)
            print(name, "matching numeric answers", matches, "/", len(replay))
            if matches / len(replay) < 0.9:
                raise ValueError("Replay agreement below 90%")
        print(name, parsed, "/", len(answers), "formatted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-subset", action="store_true")
    parser.add_argument("--training", action="store_true")
    args = parser.parse_args()
    if args.make_subset:
        write_jsonl(REPLAY, subset())
    elif args.training:
        training_audit()
    else:
        check_saved()
