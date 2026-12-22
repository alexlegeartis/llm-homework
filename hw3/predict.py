"""Greedy decoding on a T4. Input labels are never included in the prompt."""
import argparse
import time
from pathlib import Path

from tools_data import MODEL, REVISION, compact, parse_calls, prompt, read_rows, three_examples


def load_model(adapter):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float16, device_map={"": 0},
    )
    if adapter != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval(), tokenizer


def predict(model, tokenizer, rows, examples=(), batch_size=32):
    import torch

    texts = [prompt(tokenizer, row, examples) for row in rows]
    ids = tokenizer(texts, add_special_tokens=False)["input_ids"]
    order = sorted(range(len(rows)), key=lambda i: len(ids[i]), reverse=True)
    results = [None] * len(rows)
    start = time.perf_counter()
    offset = 0
    with torch.inference_mode():
        while offset < len(rows):
            size = max(1, min(batch_size, 16384 // len(ids[order[offset]])))
            indices = order[offset:offset + size]
            batch = tokenizer.pad(
                {"input_ids": [ids[i] for i in indices]}, padding=True, return_tensors="pt"
            ).to(model.device)
            generated = model.generate(
                **batch, max_new_tokens=192, do_sample=False, num_beams=1, use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=[tokenizer.eos_token_id, tokenizer.pad_token_id],
            )
            suffix = generated[:, batch["input_ids"].size(1):]
            outputs = tokenizer.batch_decode(suffix, skip_special_tokens=True)
            for i, raw in zip(indices, outputs):
                results[i] = {"id": rows[i]["id"], "calls": parse_calls(raw)}
            offset += len(indices)
            print(f"{offset}/{len(rows)}  {time.perf_counter() - start:.1f}s", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="none, a local PEFT folder or a Hub ID")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--three-shot", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    examples = three_examples(Path(__file__).parent / "data/train.jsonl") if args.three_shot else ()
    rows = read_rows(args.input)
    result = predict(*load_model(args.adapter), rows, examples, args.batch_size)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text("".join(compact(row) + "\n" for row in result), encoding="utf-8")
    print("Saved", args.output, "invalid:", sum(row["calls"] is None for row in result))


if __name__ == "__main__":
    main()
