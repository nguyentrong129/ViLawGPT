"""Paired evaluation on a frozen, single-reference retrieval benchmark."""

import hashlib
import json
from statistics import median
from time import perf_counter

from backend.app.search import ROOT, Engine

HOLDOUT = ROOT / "tests_data/holdout.json"
FINGERPRINT = "acf346e59678804d105e2c089e6436a20ae8c3591ad01c8005fc059a16a52778"


def evaluate(engine, cases):
    def ref(key):
        doc, no = key.rsplit("_", 1)
        return engine.catalog[doc]["so_hieu"], no

    ranks = []
    rejected = []
    rows = []
    elapsed = []
    for case in cases:
        q, key = case["q"], case["key"]
        start = perf_counter()
        found = engine.lookup(q, 5)
        elapsed.append(1000 * (perf_counter() - start))
        keys = [r["key"] for r in found]
        rank = None
        if key is None:
            rejected.append(not found)
        else:
            if key not in engine.articles:
                raise ValueError(key)
            rank = next((i for i, k in enumerate(keys, 1) if ref(k) == ref(key)), 0)
            ranks.append(rank)
        rows.append({"expected": key, "found": keys, "rank": rank})
    return {
        "n": len(ranks),
        "hits": {str(k): sum(0 < r <= k for r in ranks) for k in (1, 3, 5)},
        "mrr5": round(sum(1 / r for r in ranks if r) / len(ranks), 5),
        "rejected": sum(rejected),
        "negative_count": len(rejected),
        "median_ms": round(median(elapsed), 1),
        "rows": rows,
    }


def main():
    raw = HOLDOUT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FINGERPRINT:
        raise ValueError("Holdout changed")
    cases = json.loads(raw)
    report = {"sha256": FINGERPRINT}
    for name in ["baseline", "hybrid", "local"]:
        engine = Engine(baseline=name == "baseline", bm25=name == "hybrid")
        metrics = evaluate(engine, cases)
        report[name] = metrics
        print(name, {k: v for k, v in metrics.items() if k != "rows"}, flush=True)
        if name != "hybrid":
            elapsed = []
            for no in range(1, 60):
                t = perf_counter()
                found = engine.lookup(f"Điều {no} của 45/2019/QH14", 1)
                elapsed.append(1000 * (perf_counter() - t))
                assert found and found[0]["key"] == f"139264_{no}", no
            metrics["exact_45_ms"] = round(median(elapsed), 3)
            correct = 0
            for number in range(1, 60):
                found = engine.lookup(f"Điều {number} của 68/2025/QH15", 1)
                correct += int(bool(found) and found[0]["key"] == f"179942_{number}")
            metrics["exact_68"] = correct
            print("exact", correct, flush=True)
        del engine
    path = ROOT / "results/retrieval.json"
    path.parent.mkdir(exist_ok=True)
    path.with_suffix(".tmp").write_text(json.dumps(report, indent=2), encoding="utf8")
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    main()
