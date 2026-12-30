"""Validate prediction integrity and score once on the private machine."""

import hashlib
import json
from pathlib import Path

from backend.scripts.score_gpu import score

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "local_runs/retrieval"


def read(path):
    return json.loads(path.read_bytes())


def main():
    lock = read(RUN / "lock.json")
    for p in [RUN / "gold.json", RUN / "questions.json", RUN / "input/passages.json"]:
        if hashlib.sha256(p.read_bytes()).hexdigest() != lock[p.name]:
            raise ValueError(p.name)
    gold = read(RUN / "gold.json")
    expected = set(gold)
    corpus = set(read(RUN / "input/passages.json"))
    assert len(expected) == 764 and len(corpus) == 61425
    preds = read(RUN / "outputs/benchmark/predictions.json")
    bm = read(RUN / "bm25.json")
    assert len(bm) == len(expected) and {r["id"] for r in bm} == expected
    for row in preds:
        assert set(row["tuned"]) == set(row["rerank"])
        for method in ("base", "tuned", "rerank"):
            assert set(row[method]) <= corpus
    assert all(set(r["base"]) <= corpus for r in bm)
    report = score(preds, gold)
    control = {r["id"]: r for r in bm}
    bm_rows = [{**r, **control[r["id"]]} for r in preds]
    report["methods"]["bm25"] = score(bm_rows, gold)["methods"]["base"]
    report["scope"] = (
        "GreenNode JSONL, 764 test-only queries, full 61425 passages. CPU BM25, GPU neural retrieval. No index construction."
    )
    report["hashes"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            RUN / "bm25.json",
            RUN / "outputs/benchmark/predictions.json",
            RUN / "lock.json",
        ]
    }
    target = ROOT / "results/gpu_metrics.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
