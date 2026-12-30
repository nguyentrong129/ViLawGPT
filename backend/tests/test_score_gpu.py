"""Synthetic cases only. No dataset or model required."""

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from backend.scripts.score_gpu import METHODS, main, score


def row(qid, ms=1):
    result = {"id": qid}
    for name in METHODS:
        result[name] = list("abcdefghij")
        result[name + "_ms"] = ms
    return result


class TestScoring(unittest.TestCase):
    def test_multi_label_and_cutoffs(self):
        report = score([row("A")], {"A": ["b", "d", "f"]})
        metrics = report["methods"]["base"]["metrics"]
        self.assertEqual(metrics["hit@1"], 0)
        self.assertEqual(metrics["recall@1"], 0)
        self.assertEqual(metrics["recall@3"], 1 / 3)
        self.assertEqual(metrics["recall@5"], 2 / 3)
        self.assertEqual(metrics["mrr@5"], 0.5)
        expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1.5 + 1 / math.log2(3))
        self.assertAlmostEqual(metrics["ndcg@5"], expected)

    def test_bootstrap_and_empty_gold(self):
        first = row("q", 3)
        first["tuned"].reverse()
        rows = [first, row("empty", 7)]
        gold = {"q": ["a", "z"], "empty": []}
        report = score(rows, gold)
        self.assertEqual(report, score(rows[::-1], gold))
        self.assertEqual(report["n_excluded_empty_gold"], 1)
        base = report["methods"]["base"]
        self.assertEqual(base["median_ms"], 5)
        self.assertEqual(base["p95_ms"], 7)
        self.assertEqual(base["metrics"]["hit@1"], 1)
        self.assertEqual(base["metrics"]["recall@1"], 0.5)
        delta = report["delta_mrr@5_vs_base"]
        self.assertEqual(delta["tuned"], {"mean": -1, "ci95": [-1, -1]})
        self.assertEqual(delta["rerank"]["ci95"], [0, 0])
        self.assertIsNone(score([first], {"q": []})["methods"]["base"]["metrics"])

    def test_invalid_coverage_ranks_and_times(self):
        good = row("q")
        gold = {"q": ["a"]}
        for rows in (
            [],
            [good, good],
            [row("other")],
            [good, row("unexpected")],
            [dict(good, id=1)],
            [dict(good, tuned=["x"] * 10)],
            [dict(good, rerank=list("abcdefghi"))],
            [dict(good, base=[None] + list("abcdefghi"))],
            [dict(good, base_ms=-1)],
            [dict(good, tuned_ms=float("nan"))],
            [dict(good, rerank_ms=True)],
            [dict(good, tuned_ms=float("inf"))],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                score(rows, gold)
        with self.assertRaises(ValueError):
            score([good], {"q": ["a", "a"]})

    def test_cli_and_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [
                Path(directory) / name for name in ("p.json", "g.json", "out.json")
            ]
            pred, gold, out = paths
            argv = list(map(str, paths))
            pred.write_text(json.dumps([row("q")]), encoding="utf8")
            gold.write_text('{"q": [], "q": ["a"]}', encoding="utf8")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(argv)
            self.assertFalse(out.exists())
            gold.write_text('{"q": ["a"]}', encoding="utf8")
            main(argv)
            self.assertEqual(json.loads(out.read_text(encoding="utf8"))["n_scored"], 1)


if __name__ == "__main__":
    unittest.main()
