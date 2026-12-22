"""Prompts, train split, model and serialization shared by the four runs."""
import json
import random
from functools import lru_cache
from pathlib import Path

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "data/train.jsonl"
SEED = 42
GROUP = 4
TASKS = 512
LIMIT = 256
TEMPERATURE = 0.9
TOP_P = 0.95
EXAMPLE_ID = "tr_0002"
SYSTEM = (
    "Solve the math word problem step by step. Write short labeled calculations, "
    "one per line, in plain text. No LaTeX. End with a separate line: #### followed "
    "by the final number only. Do not write anything after the number."
)


def rows(path):
    with open(path, encoding="utf-8") as file:
        data = [json.loads(line) for line in file if line.strip()]
    if not data or len({r["id"] for r in data}) != len(data):
        raise ValueError(f"{path}: empty input or duplicate IDs")
    return data


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


@lru_cache(maxsize=3)
def example_question(uid=EXAMPLE_ID):
    with TRAIN.open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            if item["id"] == uid:
                return item["question"]
    raise ValueError("Missing demonstration")


def training_rows(count=TASKS):
    if not 1 <= count <= 999:
        raise ValueError("At most 999 problems plus the fixed example")
    pool = [r for r in rows(TRAIN) if r["id"] != EXAMPLE_ID]
    return random.Random(SEED).sample(pool, count)


def prompt(tokenizer, question, extra_examples=False, labels=False):
    # Shortened calculations from the solution of tr_0002.
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": example_question()},
        {"role": "assistant", "content": "Mountain Dew: 6 * 12 = 72 oz\n"
         "Total: 72 + 28 + 40 = 140 oz\nServings: 140 / 10 = 14\n#### 14"},
    ]
    if extra_examples:
        # Additional concise demonstrations selected from the same 512 training problems.
        if labels:
            flowers = ("Pansies: 5 * 2.50 = 12.50 dollars\n"
                       "Petunias: 5 * 1 = 5 dollars\n"
                       "Subtotal: 12.50 + 12.50 + 5 = 30 dollars\n"
                       "Discount: 30 * 0.10 = 3 dollars\n"
                       "Price: 30 - 3 = 27 dollars\n"
                       "Change: 50 - 27 = 23 dollars\n#### 23")
            pages = ("Lucy: 40 + 20 = 60 pages per hour\n"
                     "Carter: 60 / 2 = 30 pages per hour\n#### 30")
        else:
            flowers = ("The pansies cost 5 * 2.50 = 12.50 dollars.\n"
                       "The petunias cost 5 * 1 = 5 dollars.\n"
                       "The total before the discount is 12.50 + 12.50 + 5 = 30 dollars.\n"
                       "The discount is 30 * 0.10 = 3 dollars.\n"
                       "Simon pays 30 - 3 = 27 dollars.\n"
                       "He receives 50 - 27 = 23 dollars in change.\n#### 23")
            pages = ("Lucy reads 40 + 20 = 60 pages per hour.\n"
                     "Carter reads 60 / 2 = 30 pages per hour.\n#### 30")
        for uid, solution in (("tr_0006", flowers), ("tr_0028", pages)):
            messages.extend([{"role": "user", "content": example_question(uid)},
                             {"role": "assistant", "content": solution}])
    messages.append({"role": "user", "content": question})
    return tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False,
                                         add_generation_prompt=True)


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")


def load_model(adapter="none", training=False):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, device_map={"": 0},
        dtype=torch.float32 if training else torch.float16,
    )
    if training:
        return model
    if str(adapter) != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval()
