"""Regression tests for the bug classes found in the old harness.  python -m unittest discover llmbench/tests"""
import unittest

from llmbench.client import Completion
from llmbench.extract import code_block, int_answer, last_boxed, mcq_letter, mcq_letters_multi, strip_think
from llmbench.runners.base import standard_metrics
from llmbench.stats import mean_ci, paired_delta_ci


class Extract(unittest.TestCase):
    def test_gpqa_last_match_not_first(self):
        # old parser returned the first "(A)" mentioned while reasoning
        t = "Option (A) looks tempting but is wrong because...\nSo the answer is (C).\nANSWER: C"
        self.assertEqual(mcq_letter(t), "C")

    def test_article_a_is_not_an_answer(self):
        # old MM-Telco fell through to "first standalone A-F" -> the article "A"
        self.assertIsNone(mcq_letter("A protocol handles this. I am not sure."))
        self.assertEqual(mcq_letter("A protocol handles this.\nanswer: b"), None)  # lowercase b is not a letter option
        self.assertEqual(mcq_letter("A protocol handles this.\nAnswer: B"), "B")

    def test_boxed_and_answer_is(self):
        self.assertEqual(mcq_letter(r"... \boxed{D}"), "D")
        self.assertEqual(mcq_letter("Thus the answer is **(B)**"), "B")
        self.assertEqual(mcq_letter("ANSWER: J", "ABCDEFGHIJ"), "J")

    def test_think_stripped(self):
        t = "<think>ANSWER: A</think>The real one.\nANSWER: D"
        self.assertEqual(strip_think(t), "The real one.\nANSWER: D")
        self.assertEqual(mcq_letter(t), "D")
        self.assertEqual(mcq_letter("leftover reasoning ANSWER: A </think> final\nANSWER: B"), "B")

    def test_multi(self):
        # old regex collected letters from words: "B AND D" -> {B, A, D}
        self.assertEqual(mcq_letters_multi("ANSWER: B AND D"), {"B", "D"})
        self.assertEqual(mcq_letters_multi("reasoning A...\nANSWER: A, C, F"), {"A", "C", "F"})

    def test_int(self):
        self.assertEqual(int_answer(r"so \boxed{070}"), 70)
        self.assertEqual(int_answer(r"\boxed{1,024}"), 1024)
        self.assertEqual(int_answer(r"\boxed{\frac{1}{2}}"), None)
        self.assertEqual(last_boxed(r"\boxed{a{b}c} and \boxed{x}"), "x")

    def test_code_block(self):
        t = "```python\nprint(1)\n```\ntext\n```python\nprint(2)\n```"
        self.assertEqual(code_block(t).strip(), "print(2)")
        self.assertIsNone(code_block("no code"))


class Metrics(unittest.TestCase):
    def test_errors_and_missing_count_as_wrong(self):
        rows = [{"id": "a#0", "score": 1.0, "error": None, "truncated": False, "completion": Completion().to_json()},
                {"id": "b#0", "score": 0.0, "error": "HTTP 500", "truncated": False, "completion": Completion().to_json()}]
        m = standard_metrics("x", "f", "accuracy", rows, n_expected=4)[0]
        self.assertAlmostEqual(m["value"], 0.25)      # 1 right out of 4 expected, not 1/1
        self.assertEqual(m["n_errors"], 3)
        self.assertEqual(m["status"], "INVALID")

    def test_ci_and_paired(self):
        m, lo, hi = mean_ci([1, 0] * 50)
        self.assertTrue(lo < 0.5 < hi)
        a = {f"q{i}#0": 0.0 for i in range(100)}
        b = {f"q{i}#0": 1.0 if i < 60 else 0.0 for i in range(100)}
        d, lo, hi, n = paired_delta_ci(a, b)
        self.assertAlmostEqual(d, 0.6)
        self.assertGreater(lo, 0)


class Sandbox(unittest.TestCase):
    def test_timeout_and_no_network(self):
        from llmbench.sandbox import run_python
        r = run_python("while True: pass", timeout_s=2)
        self.assertTrue(r.timed_out)
        r = run_python("import socket\nsocket.create_connection(('1.1.1.1', 80), timeout=2)", timeout_s=10)
        self.assertNotEqual(r.returncode, 0)
        r = run_python("print(input()[::-1])", stdin="abc\n")
        self.assertEqual(r.stdout.strip(), "cba")


if __name__ == "__main__":
    unittest.main()
