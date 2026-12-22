"""Sample four base-model solutions per task. Keep one correct/incorrect pair per mixed group."""
import time
from collections import Counter
from pathlib import Path

from math_task import (GROUP, SEED, TASKS, TEMPERATURE, TOP_P, load_model, load_tokenizer,
                       save_json, training_rows, write_jsonl)
from predict import generate

SAMPLES = Path("outputs/dpo_samples.jsonl")
PAIRS = Path("outputs/pairs.jsonl")


def select_pair(group, answer):
    from score import is_correct

    good = [item for item in group if is_correct(item["text"], answer)]
    bad = [item for item in group if not is_correct(item["text"], answer)]
    if not good or not bad:
        return None
    # Draw order is random. Choosing the first of each kind avoids an explicit length preference.
    return {"chosen": good[0]["text"], "rejected": bad[0]["text"]}


def build_pairs(data, samples):
    from score import is_correct

    if [r["id"] for r in data] != [s["id"] for s in samples]:
        raise ValueError("Unexpected sampling order or incorrect train subset")
    histogram = Counter()
    pairs = []
    for row, sample in zip(data, samples):
        group = sample["solutions"]
        if len(group) != GROUP:
            raise ValueError("Incomplete group")
        histogram[sum(is_correct(s["text"], row["answer"]) for s in group)] += 1
        pair = select_pair(group, row["answer"])
        if pair:
            pairs.append({"id": row["id"], **pair})
    return pairs, dict(sorted(histogram.items()))


def main():
    import torch
    from transformers import set_seed

    data = training_rows()
    tokenizer = load_tokenizer()
    model = load_model()
    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    samples = []
    for row, group in generate(model, tokenizer, data, batch_size=16, sample=True):
        samples.append({"id": row["id"], "solutions": [
            {"text": text, "length": length} for text, length in group
        ]})
        if len(samples) % 64 == 0:
            write_jsonl(SAMPLES, samples)
    write_jsonl(SAMPLES, samples)
    pairs, histogram = build_pairs(data, samples)
    write_jsonl(PAIRS, pairs)
    info = dict(tasks=TASKS, group_size=GROUP, generations=TASKS * GROUP,
                seed=SEED, temperature=TEMPERATURE, top_p=TOP_P, pairs=len(pairs),
                groups_by_number_correct=histogram, minutes=(time.perf_counter() - start) / 60,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30)
    save_json("runs/collection.json", info)
    print(info)


if __name__ == "__main__":
    main()
