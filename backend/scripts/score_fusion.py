"""Score frozen full-corpus rankings offline with paired query bootstraps."""

import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median

from backend.scripts.score_gpu import (
    RESAMPLES,
    SEED,
    _documents,
    _identifier,
    _metrics,
    _paired_delta,
    _unique_object,
)

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "local_runs/retrieval"
BM_SHA = "8e941f15e35e26eb53664658135fec8218848227c3670b102542734cef888685"


def read(path, expected=None):
    raw = path.read_bytes()
    if expected and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Hash mismatch: {path.name}")
    return json.loads(raw, object_pairs_hook=_unique_object)


def unseen_laws(train, dev, test):
    """Require *all* answer laws for a query to be absent from supervised data."""
    supervised = {key for _, _, keys, neg in train for key in [*keys, neg]}
    supervised.update(key for keys in dev.values() for key in keys)
    laws = {key.rsplit("+", 1)[0] for key in supervised}
    return {
        q: docs
        for q, docs in test.items()
        if all(doc.rsplit("+", 1)[0] not in laws for doc in docs)
    }


def validate_rank(qid, name, docs, corpus, length):
    if not _documents(docs) or len(docs) != length or not set(docs) <= corpus:
        raise ValueError(f"{qid}/{name}: expected {length} unique known IDs")


def validate_ms(qid, name, ms):
    if type(ms) not in (int, float) or not 0 <= ms < math.inf:
        raise ValueError(f"{qid}/{name}: invalid latency")


def validate(rows, bm, times, corpus, dev, test):
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        raise ValueError("Expected nonempty prediction list")
    all_ids = set(dev) | set(test)
    if all_ids != set(bm) or all_ids != set(times) or set(dev) & set(test):
        raise ValueError("Invalid or overlapping query sets")
    for qid, gold in (dev | test).items():
        if (
            not _identifier(qid)
            or not _documents(gold)
            or not gold
            or not set(gold) <= corpus
        ):
            raise ValueError(f"{qid}: invalid reference")
        validate_rank(qid, "bm25", bm[qid], corpus, 50)
        validate_ms(qid, "bm25", times[qid])

    methods = ["dense", "hybrid", "tuned"]
    optional = ("bge", "clause")
    methods.extend(name for name in optional if name in rows[0])
    indexed = {}
    for row in rows:
        if not isinstance(row, dict) or not _identifier(row.get("id")):
            raise ValueError("Missing query ID")
        qid = row["id"]
        if qid in indexed or qid not in all_ids:
            raise ValueError(f"{qid}: duplicate or unexpected query")
        if any((key in row) != (key in methods) for key in optional):
            raise ValueError("Partial optional run")
        for name in methods:
            validate_rank(qid, name, row.get(name), corpus, 30)
            validate_ms(qid, name, row.get(name + "_ms"))
        for name in methods[2:]:
            if set(row[name]) != set(row["hybrid"]):
                raise ValueError(f"{qid}/{name}: changed reranking candidates")
        indexed[qid] = dict(row, bm25=bm[qid][:30], bm25_ms=times[qid])
        # The GPU job consumes precomputed BM25 candidates; estimate sequential cost.
        for name in methods[1:]:
            indexed[qid][name + "_ms"] += times[qid]
    if set(indexed) != all_ids:
        raise ValueError("Predictions must cover all test and validation queries")
    return indexed, [*methods, "bm25"]


def score(rows, gold, methods):
    qids = sorted(gold)
    report = {"n_scored": len(qids), "methods": {}, "delta_mrr@5_vs_dense": {}}
    mrr = {}
    for name in methods:
        values = []
        for qid in qids:
            docs = set(gold[qid])
            ranking = rows[qid][name]
            metrics = _metrics(ranking, docs)
            metrics["recall@30"] = len(docs.intersection(ranking[:30])) / len(docs)
            values.append(metrics)
        ms = sorted(rows[qid][name + "_ms"] for qid in qids)
        report["methods"][name] = {
            "metrics": {key: fmean(row[key] for row in values) for key in values[0]},
            "median_ms": median(ms),
            "p95_ms": ms[math.ceil(len(ms) * 0.95) - 1],
        }
        mrr[name] = [row["mrr@5"] for row in values]
    report["delta_mrr@5_vs_dense"] = {
        name: _paired_delta(values, mrr["dense"])
        for name, values in mrr.items()
        if name != "dense"
    }
    return report


def main():
    lock = read(RUN / "lock.json")

    def locked(path):
        return read(RUN / path, lock[Path(path).name])

    train = locked("input/learn.json")
    dev = {qid: docs for qid, _, docs in locked("input/dev.json")}
    test = locked("gold.json")
    corpus = set(locked("input/passages.json"))
    queries = locked("questions.json")
    unseen = unseen_laws(train, dev, test)
    counts = tuple(map(len, (train, dev, test, corpus, queries, unseen)))
    if counts != (2168, 240, 764, 61425, 764, 70) or {q for q, _ in queries} != set(
        test
    ):
        raise ValueError(f"Unexpected benchmark size or split: {counts}")

    predictions = RUN / "final/predictions.json"
    times = RUN / "bm_ms.json"
    rows, methods = validate(
        read(predictions),
        read(RUN / "fusion/bm.json", BM_SHA),
        read(times),
        corpus,
        dev,
        test,
    )
    report = {
        "corpus_size": len(corpus),
        "bootstrap": {"unit": "query", "seed": SEED, "resamples": RESAMPLES},
        "hashes": {
            "bm.json": BM_SHA,
            **{
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (RUN / "lock.json", predictions, times)
            },
        },
        "latency_scope": (
            "BM25 CPU and dense GPU measured separately. Hybrid and rerank timings "
            "are serial estimates adding CPU BM25 to cumulative GPU job times per query. "
            "Excludes index building, model loading, network and HTTP."
        ),
        "unseen_definition": "No answer law in train positives, train negatives or dev positives",
    }
    for name, gold in (("validation", dev), ("test", test), ("unseen", unseen)):
        report[name] = score(rows, gold, methods)
        for method, row in report[name]["methods"].items():
            print(name, method, row["metrics"])

    out = ROOT / "results/benchmark.json"
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    tmp.replace(out)


if __name__ == "__main__":
    main()
