"""Score top-10 retrieval runs locally. No model, network or third-party packages."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import fmean, median

METHODS = ("base", "tuned", "rerank")
RESAMPLES = 2000
SEED = 42
DISCOUNTS = [1 / math.log2(rank + 1) for rank in range(1, 6)]


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _identifier(value):
    return isinstance(value, str) and bool(value) and value == value.strip()


def _documents(values):
    return (
        isinstance(values, list)
        and all(map(_identifier, values))
        and len(set(values)) == len(values)
    )


def _validate(predictions, gold):
    if not isinstance(gold, dict) or not gold or not isinstance(predictions, list):
        raise ValueError("Expected prediction array and non-empty gold object")
    for qid, docs in gold.items():
        if not _identifier(qid) or not _documents(docs):
            raise ValueError(f"Invalid gold ID or duplicate documents at {qid!r}")
    by_id = {}
    for row in predictions:
        if not isinstance(row, dict) or not _identifier(row.get("id")):
            raise ValueError("Expected a non-empty string prediction ID")
        qid = row["id"]
        if qid in by_id:
            raise ValueError(f"Duplicate prediction ID: {qid!r}")
        for name in METHODS:
            if not _documents(row.get(name)) or len(row[name]) != 10:
                raise ValueError(f"{qid}/{name}: expected 10 distinct document IDs")
            ms = row.get(name + "_ms")
            if type(ms) not in (int, float) or not 0 <= ms < math.inf:
                raise ValueError(f"{qid}/{name}: invalid latency")
        by_id[qid] = row
    if by_id.keys() != gold.keys():
        raise ValueError(
            f"ID coverage mismatch: {len(gold.keys() - by_id.keys())} missing, "
            f"{len(by_id.keys() - gold.keys())} unexpected"
        )
    return by_id


def _metrics(ranking, relevant):
    hits = [int(doc in relevant) for doc in ranking[:5]]
    dcg = sum(hit * discount for hit, discount in zip(hits, DISCOUNTS))
    return {
        "hit@1": hits[0],
        **{f"recall@{k}": sum(hits[:k]) / len(relevant) for k in (1, 3, 5)},
        "mrr@5": 1 / (hits.index(1) + 1) if any(hits) else 0.0,
        "ndcg@5": dcg / sum(DISCOUNTS[: len(relevant)]),
    }


def _paired_delta(candidate, baseline):
    diffs = [a - b for a, b in zip(candidate, baseline, strict=True)]
    rng = random.Random(SEED)
    boot = sorted(fmean(rng.choices(diffs, k=len(diffs))) for _ in range(RESAMPLES))
    return {
        "mean": fmean(diffs),
        "ci95": [boot[RESAMPLES // 40 - 1], boot[RESAMPLES * 39 // 40 - 1]],
    }


def score(predictions, gold):
    rows = _validate(predictions, gold)
    relevant = {qid: set(gold[qid]) for qid in sorted(gold) if gold[qid]}
    report = {
        "n_total": len(rows),
        "n_scored": len(relevant),
        "n_excluded_empty_gold": len(rows) - len(relevant),
        "bootstrap": {"seed": SEED, "resamples": RESAMPLES, "unit": "query"},
        "latency_scope": "all queries, nearest-rank p95",
        "methods": {},
        "delta_mrr@5_vs_base": {},
    }
    mrr = {}
    for name in METHODS:
        times = sorted(row[name + "_ms"] for row in rows.values())
        per_query = [_metrics(rows[qid][name], docs) for qid, docs in relevant.items()]
        values = (
            {k: fmean(r[k] for r in per_query) for k in per_query[0]}
            if per_query
            else None
        )
        report["methods"][name] = {
            "metrics": values,
            "median_ms": median(times),
            "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
        }
        mrr[name] = [r["mrr@5"] for r in per_query]
        if name != "base":
            report["delta_mrr@5_vs_base"][name] = (
                _paired_delta(mrr[name], mrr["base"]) if relevant else None
            )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("predictions", "gold", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args(argv)
    inputs = [args.predictions, args.gold]
    if args.output.resolve() in {p.resolve() for p in inputs}:
        parser.error("Output must differ from inputs")
    try:
        report = score(
            *[
                json.loads(
                    p.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_object
                )
                for p in inputs
            ]
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
