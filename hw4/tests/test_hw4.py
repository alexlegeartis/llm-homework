"""Offline checks for data isolation, extraction, pairs and paired accuracy."""
import copy
import unittest
from unittest.mock import patch

import predict
from collect_pairs import build_pairs, select_pair
from evaluate import audit, check_stats, validate
from math_task import EXAMPLE_ID, GROUP, TASKS, example_question, prompt, rows, training_rows
from score import compare, extract_answer, is_correct, score
from verify import subset


def record(uid, text):
    return {"id": uid, "text": text, "answer": extract_answer(text)}


class TokenizerStub:
    def apply_chat_template(self, messages, **options):
        self.messages = messages
        self.options = options
        return messages[-1]["content"]


class DataTests(unittest.TestCase):
    def test_splits_and_seed(self):
        data = training_rows()
        self.assertEqual(len(data), TASKS)
        self.assertEqual(training_rows(), data)
        self.assertNotIn(EXAMPLE_ID, {r["id"] for r in data})
        train_questions = {r["question"] for r in data} | {example_question()}
        self.assertLessEqual(len(train_questions), 1000)
        for part, size in (("dev", 300), ("test_inputs", 1319)):
            held_out = rows(f"data/{part}.jsonl")
            self.assertEqual(len(held_out), size)
            self.assertTrue(train_questions.isdisjoint(r["question"] for r in held_out))

    def test_prompt(self):
        tok = TokenizerStub()
        self.assertEqual(prompt(tok, "Question"), "Question")
        self.assertEqual(tok.messages[1]["content"], example_question())
        self.assertTrue(tok.options["add_generation_prompt"])
        self.assertFalse(tok.options["enable_thinking"])
        self.assertEqual(tok.messages[-1], {"role": "user", "content": "Question"})

    def test_examples_are_train_only(self):
        tok = TokenizerStub()
        train = {r["question"]: r["answer"] for r in training_rows()}
        for labels in (True, False):
            prompt(tok, "Question", extra_examples=True, labels=labels)
            self.assertEqual(len(tok.messages[1:-1:2]), 3)
            for i in [3, 5]:
                self.assertTrue(is_correct(tok.messages[i + 1]["content"], train[tok.messages[i]["content"]]))
            self.assertEqual(tok.messages[-1]["content"], "Question")

    def test_replay_is_a_sample(self):
        replay = subset()
        self.assertEqual(len({r["id"] for r in replay}), 96)
        self.assertEqual(replay, subset())

    def test_same_prediction_options(self):
        # Exercise the documented CLI without loading the GPU dependencies.
        options = []
        for adapter in ("none", "adapters/dpo", "adapters/grpo"):
            argv = ["predict.py", "--adapter", adapter, "--input", "data/test_inputs.jsonl",
                    "--output", "test.jsonl"]
            with patch("sys.argv", argv), patch.object(predict, "load_tokenizer"), \
                    patch.object(predict, "load_model") as load, patch.object(predict, "predict") as run:
                predict.main()
                load.assert_called_once_with(adapter)
                run.assert_called_once()
                data, output, batch, stats, style = run.call_args.args[2:]
                self.assertEqual(len(data), 1319)
                self.assertIsNone(stats)
                options.append((batch, style))
        self.assertEqual(options, [(48, "compact")] * 3)


class RewardTests(unittest.TestCase):
    def test_first_number_and_format(self):
        self.assertTrue(is_correct("#### ignore\n#### -$1,250.00\n#### 3", "-1250"))
        self.assertFalse(is_correct("The result is 6", 6))
        self.assertFalse(is_correct("#### 1\n#### 6", 6))
        self.assertTrue(is_correct("#### 6.00", 6))

    def test_pair_preference(self):
        group = [{"text": x} for x in ("6", "#### 6", "#### 7", "#### 6.0")]
        self.assertEqual(select_pair(group, 6), {"chosen": "#### 6", "rejected": "6"})
        self.assertIsNone(select_pair([group[1]] * GROUP, 6))
        self.assertIsNone(select_pair([group[0]] * GROUP, 6))

    def test_pair_budget(self):
        data = [{"id": "a", "answer": "12"}, {"id": "b", "answer": "4"}]
        samples = [{"id": uid, "solutions": [{"text": f"#### {k}"} for k in (3, 4, 4, 5)]}
                   for uid in ("a", "b")]
        pairs, hist = build_pairs(data, samples)
        self.assertEqual(hist, {0: 1, 2: 1})
        self.assertEqual([r["id"] for r in pairs], ["b"])
        with self.assertRaises(ValueError):
            build_pairs(data, samples[::-1])
        samples[0]["solutions"].pop()
        with self.assertRaises(ValueError):
            build_pairs(data, samples)

    def test_field_and_id_validation(self):
        pred = [record("x", "#### 4")]
        validate(pred, [{"id": "x"}])
        bad = copy.deepcopy(pred)
        bad[0]["answer"] = "04"
        with self.assertRaises(ValueError):
            validate(bad, [{"id": "x"}])
        with self.assertRaises(ValueError):
            validate(pred, [{"id": "y"}])

    def test_shortcut_diagnostics(self):
        preds = [record("a", "#### 3"), record("b", "3 + 0 = 3\n#### 3\n#### 4"), record("c", "no")]
        info = audit(preds, [{"id": r["id"], "answer": 3} for r in preds])
        self.assertEqual((info["bare"], info["bare_correct"], info["repeated_marker"]), (1, 1, 1))
        self.assertEqual(info["parsed"], 2)

    def test_completion_stats(self):
        pred = [record("x", "#### 4"), record("y", "unfinished")]
        stats = dict(tokens={"x": 4, "y": 256}, mean_tokens=130, n=2, parsed=1)
        self.assertEqual(check_stats(pred, stats), 130)
        for change in (dict(tokens={"x": 3, "y": 257}), dict(tokens={"x": 4, "z": 256}),
                       dict(mean_tokens=150), dict(parsed=2), dict(n=3)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_stats(pred, {**stats, **change})

    def test_paired_difference(self):
        refs = [{"id": str(i), "answer": "1"} for i in range(8)]
        good = score([record(str(i), "#### 1") for i in range(8)], refs)
        bad = score([record(str(i), "#### 0") for i in range(8)], refs)
        self.assertEqual(compare(good, bad)["p_value"], 2 / 256)
        self.assertEqual(compare(good, good)["p_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
