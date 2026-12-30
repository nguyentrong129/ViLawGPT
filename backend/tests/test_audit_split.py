"""Tests for backend/scripts/audit_split.py.

Stdlib unittest. Runs the audit against synthetic layouts under a temp dir
(no repo data touched).
Run: python backend/tests/test_audit_split.py
"""

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "scripts"))
import audit_split  # noqa: E402

PAS = {"a": "T_A", "b": "T_B", "c": "T_C", "d": "T_D", "z": "T_Z"}


def build(tmp: Path, learn, dev, passages, questions, gold):
    """Lay out <tmp>/local_runs/retrieval/{input/*,questions.json,gold.json}."""
    base = tmp / "local_runs" / "retrieval"
    inp = base / "input"
    inp.mkdir(parents=True)
    (inp / "learn.json").write_text(json.dumps(learn), encoding="utf8")
    (inp / "dev.json").write_text(json.dumps(dev), encoding="utf8")
    (inp / "passages.json").write_text(json.dumps(passages), encoding="utf8")
    (base / "questions.json").write_text(json.dumps(questions), encoding="utf8")
    (base / "gold.json").write_text(json.dumps(gold), encoding="utf8")


def run(tmp: Path, out: Path):
    mod = importlib.import_module("audit_split")
    rc = mod.main(root=tmp, out=out)
    rep = json.loads(out.read_text(encoding="utf8"))
    return rc, rep


class CleanCase(unittest.TestCase):
    """Disjoint clause codes, no conflicts -> ok=True, zero overlaps."""

    def test_clean(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            learn = [["a1", "h1?", ["a"], ["z"]],
                     ["a2", "h2?", ["b"], ["z"]]]
            dev = [["b1", "h3?", ["c"]]]
            questions = [["c1", "h4?"]]
            gold = {"c1": ["d"]}
            build(tmp, learn, dev, PAS, questions, gold)
            rc, rep = run(tmp, tmp / "results" / "audit.json")
            self.assertEqual(rc, 0)
            self.assertTrue(rep["ok"])
            self.assertTrue(all(p["count"] == 0 for p in rep["code_overlap"].values()))
            self.assertEqual(rep["counts"]["learn_items"], 2)
            self.assertEqual(rep["counts"]["distinct_codes"]["test"], 1)


class LeaksCase(unittest.TestCase):
    """Shared clause codes across splits -> blockers, ok=False."""

    def test_pos_dev_neg_test_leaks(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            learn = [["a1", "h1?", ["a"], ["c"]]]   # c: train neg AND dev AND test gold
            dev = [["b1", "h3?", ["a", "c"]]]
            questions = [["c1", "h4?"]]
            gold = {"c1": ["a", "c"]}
            build(tmp, learn, dev, PAS, questions, gold)
            _, rep = run(tmp, tmp / "results" / "audit.json")
            self.assertFalse(rep["ok"])
            self.assertGreaterEqual(rep["code_overlap"]["train_pos_x_dev"]["count"], 1)
            self.assertGreaterEqual(rep["code_overlap"]["dev_x_test"]["count"], 1)
            self.assertGreaterEqual(rep["code_overlap"]["train_neg_x_test"]["count"], 1)


class IntegrityCase(unittest.TestCase):
    """Integrity failures: conflicts, missing codes, gold/question mismatch."""

    def test_conflict_missing_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            learn = [["a1", "h1?", ["a"], ["a"]]]        # item-level pos/neg conflict
            dev = [["b1", "h3?", ["q"]]]                  # q not in passages
            questions = [["c1", "h4?"], ["c2", "h5?"]]
            gold = {"c1": ["d"], "cX": ["d"]}              # cX missing from questions
            build(tmp, learn, dev, PAS, questions, gold)
            _, rep = run(tmp, tmp / "results" / "audit.json")
            self.assertFalse(rep["ok"])
            self.assertEqual(rep["integrity"]["train_pos_neg_conflicts"]["count"], 1)
            self.assertEqual(rep["integrity"]["missing_codes"]["dev"]["count"], 1)
            self.assertEqual(
                rep["integrity"]["gold_question_mismatch"]["in_gold_not_questions"]["count"], 1)
            self.assertEqual(
                rep["integrity"]["gold_question_mismatch"]["in_questions_not_gold"]["count"], 1)


class DupTextCase(unittest.TestCase):
    """Identical passage text in two codes across splits -> warning only."""

    def test_dup_text_warning(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            p2 = dict(PAS, **{"b2": "T_B"})               # b2 raw-dup of b
            learn = [["a1", "h1?", ["b"], ["c"]]]
            dev = [["b1", "h3?", ["b2"]]]
            questions = [["c1", "h4?"]]
            gold = {"c1": ["d"]}
            build(tmp, learn, dev, p2, questions, gold)
            _, rep = run(tmp, tmp / "results" / "audit.json")
            self.assertTrue(rep["ok"])                     # warning, not blocker
            self.assertEqual(rep["passage_texts"]["raw"]["cross_split_groups"], 1)
            self.assertIn("TEXT_DUP", [v["flag"] for v in rep["verdicts"]])


class NormalizationCase(unittest.TestCase):
    """Codes and question texts are compared after NFC+casefold+whitespace."""

    def test_casefold_codes_and_texts(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            p2 = dict(PAS, **{"Z": "T_Z"})
            learn = [["a1", "H1?", ["a"], ["d"]]]
            dev = [["b1", "h3?", ["z"]]]
            questions = [["c1", "h1?"]]
            gold = {"c1": ["Z"]}
            build(tmp, learn, dev, p2, questions, gold)
            _, rep = run(tmp, tmp / "results" / "audit.json")
            self.assertEqual(rep["code_overlap"]["dev_x_test"]["count"], 1)
            self.assertEqual(rep["question_texts"]["train_x_test"]["count"], 1)


if __name__ == "__main__":
    unittest.main()
