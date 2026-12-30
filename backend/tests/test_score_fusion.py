"""Synthetic fusion tests with mixed labels and missing or damaged rankings."""

from copy import deepcopy

import pytest

from backend.scripts.score_fusion import score, unseen_laws, validate


def example():
    docs = [f"law+{i}" for i in range(51)]
    dev = {"d": docs[1:3]}
    test = {"t": docs[:1]}
    times = {"d": 4, "t": 7}
    bm = {q: docs[:50] for q in times}
    rows = []
    for q in times:
        row = {"id": q}
        for i, key in enumerate(("dense", "hybrid", "tuned", "bge", "clause")):
            row[key] = docs[:30]
            row[key + "_ms"] = i + 1
        row["tuned"] = row["tuned"][1:] + row["tuned"][:1]
        rows.append(row)
    return rows, bm, times, set(docs), dev, test


def test_serial_estimate_and_bootstrap():
    values = example()
    before = deepcopy(values[0])
    indexed, methods = validate(*values)
    assert values[0] == before
    dev = score(indexed, values[-2], methods)
    assert dev["methods"]["tuned"]["metrics"]["recall@1"] == 0.5
    assert dev["methods"]["dense"]["median_ms"] == 1
    assert dev["methods"]["hybrid"]["median_ms"] == 6
    assert dev["methods"]["clause"]["median_ms"] == 9
    test = score(indexed, values[-1], methods)
    assert test["methods"]["tuned"]["metrics"]["recall@30"] == 1
    assert test["methods"]["tuned"]["metrics"]["recall@5"] == 0
    assert test["delta_mrr@5_vs_dense"]["tuned"]["ci95"] == [-1, -1]


def test_optional_models():
    values = example()
    for row in values[0]:
        for key in ("clause", "bge"):
            del row[key], row[key + "_ms"]
    _, methods = validate(*values)
    assert methods == ["dense", "hybrid", "tuned", "bm25"]


def test_reject_coverage_and_candidates():
    for case in ("missing", "duplicated", "swapped", "optional", "latency", "size"):
        values = example()
        rows = values[0]
        if case == "missing":
            rows.pop()
        elif case == "duplicated":
            rows[0]["id"] = "t"
        elif case == "swapped":
            rows[0]["tuned"][0] = "law+50"
        elif case == "optional":
            del rows[0]["bge"]
        elif case == "latency":
            rows[0]["tuned_ms"] = float("nan")
        elif case == "size":
            rows[1]["clause"] = ["law+1"] * 30
        with pytest.raises(ValueError):
            validate(*values)


def test_unseen_excludes_mixed_and_known_negatives():
    train = [["t", "Q", ["A+1"], "B+1"]]
    dev = {"d": ["C+1"]}
    test = {"p": ["A+2"], "n": ["B+2"], "m": ["C+3", "D+1"], "u": ["D+2"]}
    assert unseen_laws(train, dev, test) == {"u": ["D+2"]}
