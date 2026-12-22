"""Offline checks. No external dependencies or GPU needed."""
import json
import tempfile
import unittest
from pathlib import Path

from tools_data import compact, parse_calls, prompt, read_rows, without_targets
from training_data import batches, collate, encode, make_examples


def sample(i):
    return {"id": str(i), "query": "find a and b",
            "tools": [{"name": n} for n in ("a", "b", "c")],
            "answers": [{"name": n, "arguments": {"x": i}} for n in ("a", "b")]}


class TokenizerStub:
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        self.options = kwargs
        return compact(messages)

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[ord(c) for c in text] for text in texts]}


class FormatTests(unittest.TestCase):
    def test_bad_output_is_distinct_from_abstention(self):
        for text in ("", "not JSON", "{", "null", "{}", "[1]", '[{"name":0}]',
                     '[{"name":"a","arguments":[]}]', '[{"name":"a","arguments":{"x":NaN}}]'):
            with self.subTest(text=text):
                self.assertIsNone(parse_calls(text))
        self.assertEqual(parse_calls(" [] "), [])

    def test_arguments_keep_types_and_nested_values(self):
        calls = [{"name": "a", "arguments": {"x": ["05", 5, True, None, {"a": "x"}]}}] * 2
        self.assertEqual(parse_calls("```json\n" + compact(calls) + "\n```"), calls)

    def test_prompt_uses_only_query_and_tools(self):
        tok = TokenizerStub()
        row = sample(10)
        unlabeled = {"query": row["query"], "tools": row["tools"]}
        self.assertEqual(prompt(tok, row), prompt(tok, unlabeled))
        self.assertFalse(tok.options["enable_thinking"])
        self.assertTrue(tok.options["add_generation_prompt"])

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text((json.dumps(sample(1)) + "\n") * 2, encoding="utf-8")
            with self.assertRaises(ValueError):
                read_rows(path)


class TrainingTests(unittest.TestCase):
    def test_removal_of_all_targets_including_repeats(self):
        row = sample(1)
        row["answers"].append(row["answers"][0])
        negative = without_targets(row)
        self.assertEqual(negative["tools"], [{"name": "c"}])
        self.assertEqual(negative["answers"], [])
        self.assertEqual(len(row["tools"]), 3)
        self.assertIsNone(without_targets(dict(row, tools=row["tools"][:2])))

    def test_deterministic_ratio_and_source(self):
        rows = [sample(i) for i in range(50)]
        examples = make_examples(rows, 20, 42)
        self.assertEqual(examples, make_examples(rows, 20, 42))
        self.assertEqual(len(examples), 25)
        self.assertEqual(len({r["id"] for r in examples}), 25)
        originals = {r["id"] for r in examples[:20]}
        for r in examples[20:]:
            self.assertFalse(r["answers"])
            self.assertIn(r["id"].removesuffix("_neg"), originals)

    def test_shift_supervises_only_reply_and_eos(self):
        tok = TokenizerStub()
        examples = [sample(5), without_targets(sample(6))]
        inputs, positions, targets = collate(encode(tok, examples), 0)
        expected = []
        expected_positions = []
        for i, row in enumerate(examples):
            offset = len(prompt(tok, row))
            reply = [ord(c) for c in compact(row["answers"])]
            self.assertEqual(inputs[i][offset:offset + len(reply)], reply)
            expected.extend(reply + [tok.eos_token_id])
            expected_positions.extend(i * len(inputs[0]) + offset - 1 + j for j in range(len(reply) + 1))
        self.assertEqual(targets, expected)
        self.assertEqual(positions, expected_positions)

    def test_batch_coverage_including_last_short_update(self):
        encoded = [([i] * (i + 2), i + 1, [99]) for i in range(53)]
        groups = list(batches(encoded, seed=3, max_tokens=64))
        self.assertEqual(len(groups), 4)
        ids = []
        for group in groups:
            self.assertLessEqual(sum(map(len, group)), 16)
            for batch in group:
                self.assertLessEqual(max(len(row[0]) for row in batch) * len(batch), 64)
                ids.extend(r[0][0] for r in batch)
        self.assertEqual(sorted(ids), list(range(53)))


if __name__ == "__main__":
    unittest.main()
