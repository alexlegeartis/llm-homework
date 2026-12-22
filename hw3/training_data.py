"""Seeded train-only augmentation and right-padded, length-bucketed batches."""
import random

from tools_data import compact, prompt, without_targets


def make_examples(rows, count, seed):
    if not 1 <= count <= len(rows):
        raise ValueError(f"--positives must be in [1, {len(rows)}]")
    rng = random.Random(seed)
    positives = rng.sample(rows, count)
    candidates = [neg for row in positives if (neg := without_targets(row)) is not None]
    negatives = rng.sample(candidates, count // 4)
    return positives + negatives


def encode(tokenizer, examples):
    prompts = [prompt(tokenizer, row) for row in examples]
    replies = [compact(row["answers"]) for row in examples]
    prefixes = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    suffixes = tokenizer(replies, add_special_tokens=False)["input_ids"]
    # For prefix p and answer a, predict a[0] from the last token of p and EOS from a[-1].
    return [(p + a, len(p) - 1, a + [tokenizer.eos_token_id]) for p, a in zip(prefixes, suffixes)]


def batches(encoded, seed, batch_size=16, max_tokens=2048):
    """Shuffle small length buckets, then split each update into memory-bounded pieces."""
    rng = random.Random(seed)
    ordered = list(encoded)
    rng.shuffle(ordered)
    ordered.sort(key=lambda item: len(item[0]))
    groups = [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]
    rng.shuffle(groups)
    for group in groups:
        parts = []
        end = len(group)
        while end:
            size = max(1, max_tokens // len(group[end - 1][0]))
            start = max(0, end - size)
            parts.append(group[start:end])
            end = start
        yield parts


def collate(part, pad_id):
    """Return inputs and the exact positions supervised by the shifted labels."""
    width = max(len(ids) for ids, _, _ in part)
    width = ((width + 7) // 8) * 8
    inputs, positions, targets = [], [], []
    for i, (ids, first, answer) in enumerate(part):
        inputs.append(ids + [pad_id] * (width - len(ids)))
        positions.extend(range(i * width + first, i * width + len(ids)))
        targets.extend(answer)
    return inputs, positions, targets
