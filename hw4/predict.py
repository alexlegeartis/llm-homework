"""Generate complete model texts and extract the first valid numeric answer."""
import argparse
import time
from pathlib import Path

from math_task import (GROUP, LIMIT, TEMPERATURE, TOP_P, load_model, load_tokenizer,
                       prompt, rows, save_json, write_jsonl)

BRIEF = ("\nShow the solution in at most 5 short lines of labeled arithmetic. "
         "No paragraphs. Finish with #### and the final number on its own line.")
COMPACT = ("\nUse short calculations like the examples. Write at most 5 lines of math, "
           "then a separate line with #### and the final number. No extra explanation.")
TERSE = ("\nShow your work using only equations with one- or two-word labels. "
         "Keep it under 60 words. End with #### and the final number.")


def generate(model, tokenizer, data, batch_size=48, sample=False, style="train"):
    """Yield (input row, list of (decoded text, generated length)) in input order."""
    import torch

    group = GROUP if sample else 1
    options = dict(temperature=TEMPERATURE, top_p=TOP_P, top_k=0) if sample else {}
    note = {"brief": BRIEF, "compact": COMPACT, "terse": TERSE}.get(style, "")
    texts = [prompt(tokenizer, row["question"] + note,
                    extra_examples=style not in ("train", "brief"), labels=style in ("labels", "terse"))
             for row in data]
    ids = tokenizer(texts, add_special_tokens=False)["input_ids"]
    start = time.perf_counter()
    for i in range(0, len(data), batch_size):
        batch = tokenizer.pad({"input_ids": ids[i:i + batch_size]}, padding=True,
                              pad_to_multiple_of=16, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **batch, max_new_tokens=LIMIT, do_sample=sample, num_beams=1,
                num_return_sequences=group, use_cache=True, **options,
                eos_token_id=[tokenizer.eos_token_id, tokenizer.pad_token_id],
                pad_token_id=tokenizer.pad_token_id,
            )
        suffix = output[:, batch["input_ids"].size(1):].cpu()
        texts = tokenizer.batch_decode(suffix, skip_special_tokens=True)
        lengths = ((suffix != tokenizer.pad_token_id) & (suffix != tokenizer.eos_token_id)).sum(1).tolist()
        decoded = list(zip(texts, lengths))
        for j, row in enumerate(data[i:i + batch_size]):
            yield row, decoded[j * group:(j + 1) * group]
        print(f"{min(len(data), i + batch_size)}/{len(data)} {time.perf_counter() - start:.1f}s",
              flush=True)


def predict(model, tokenizer, data, output, batch_size, stats=None, style="compact"):
    import torch
    from score import extract_answer

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    answers, lengths = [], {}
    for row, ((text, length),) in generate(model, tokenizer, data, batch_size, style=style):
        answers.append({"id": row["id"], "text": text, "answer": extract_answer(text)})
        lengths[row["id"]] = length
    write_jsonl(output, answers)
    metrics = dict(seconds=time.perf_counter() - start, batch_size=batch_size, style=style,
                   peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                   parsed=sum(p["answer"] is not None for p in answers),
                   n=len(answers), mean_tokens=sum(lengths.values()) / len(lengths))
    print(output, metrics, flush=True)
    if stats:
        save_json(stats, dict(metrics, tokens=lengths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="none, PEFT directory or Hub ID")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--style", choices=["train", "brief", "examples", "compact", "labels", "terse"],
                        default="compact", help="use compact for final evaluations")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    data = rows(args.input)
    tokenizer = load_tokenizer()
    predict(load_model(args.adapter), tokenizer, data, args.output, args.batch_size, args.stats,
            args.style)


if __name__ == "__main__":
    main()
