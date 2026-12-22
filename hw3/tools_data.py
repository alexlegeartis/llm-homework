"""One text format for supervised fine-tuning, baselines and evaluation."""
import json
from pathlib import Path

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SYSTEM = (
    "Select the tools needed to fulfill the request. Return ONLY a JSON array of "
    'calls in the form [{"name":"function_name","arguments":{"parameter":value}}]. '
    "Use only the tools listed for this request. If none matches, return []. "
    "Make a separate call for each requested item. Use the specified argument types. "
    "Omit unspecified optional arguments. No explanation or markdown."
)


def read_rows(path):
    with Path(path).open(encoding="utf-8") as src:
        rows = [json.loads(line) for line in src if line.strip()]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: empty input or duplicate IDs")
    return rows


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def user_message(row):
    return {"role": "user", "content": f"Tools: {compact(row['tools'])}\nRequest: {row['query']}"}


def without_targets(row):
    names = {call["name"] for call in row["answers"]}
    others = [tool for tool in row["tools"] if tool["name"] not in names]
    if not others:
        return None
    return dict(row, tools=others, answers=[], id=row["id"] + "_neg")


def three_examples(path):
    lookup = {r["id"]: r for r in read_rows(path)}
    examples = [lookup["tr_4298"], without_targets(lookup["tr_3322"]), lookup["tr_1839"]]
    messages = []
    for row in examples:
        messages.append(user_message(row))
        messages.append({"role": "assistant", "content": compact(row["answers"])})
    return messages


def prompt(tokenizer, row, examples=()):
    messages = [{"role": "system", "content": SYSTEM}, *examples, user_message(row)]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def reject_constant(value):
    raise ValueError(value)


def parse_calls(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].removeprefix("json").strip()
    try:
        calls = json.loads(text, parse_constant=reject_constant)
        compact(calls)  # Reject floating-point overflow as well as NaN.
    except (ValueError, RecursionError):
        return None
    if not isinstance(calls, list):
        return None
    result = []
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            return None
        if not isinstance(call.get("arguments", {}), dict):
            return None
        result.append({"name": call["name"], "arguments": call.get("arguments", {})})
    return result
