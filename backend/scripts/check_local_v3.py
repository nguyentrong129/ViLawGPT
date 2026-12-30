"""Compare stand-alone retrieval on the small local regression set."""
import hashlib
import json

import torch

from backend.scripts.evaluate_local import FINGERPRINT, HOLDOUT
from backend.scripts.local_v3 import DATA, ROOT, corpus, rank_many, read


def main():
    if hashlib.sha256(HOLDOUT.read_bytes()).hexdigest() != FINGERPRINT:
        raise ValueError("Holdout changed")
    cases = [r for r in read(HOLDOUT) if r["key"]]
    catalog = {item["id"]: item["so_hieu"] for item in read(DATA / "catalog.json")}
    for path in (DATA / "expanded").glob("*.json"):
        meta = read(path)["meta"]
        catalog[meta["id"]] = meta["so_hieu"]
    docs = corpus()
    assert all(row["key"] in docs for row in cases)

    def ref(key):
        doc, no = key.rsplit("_", 1)
        return catalog[doc], no

    torch.set_num_threads(3)
    rankings = rank_many([r["q"] for r in cases])
    report = {"sha256": FINGERPRINT, "n": len(cases), "documents": len(docs)}
    for idx, name in enumerate(("tuned", "rerank")):
        rows = []
        for case, pair in zip(cases, rankings, strict=True):
            found = pair[idx][:5]
            target = ref(case["key"])
            rank = next((i for i, k in enumerate(found, 1) if ref(k) == target), 0)
            rows.append({"expected": case["key"], "found": found, "rank": rank})
        ranks = [r["rank"] for r in rows]
        metrics = {
            "hits": {str(k): sum(0 < r <= k for r in ranks) for k in (1, 3, 5)},
            "mrr5": sum(1 / r for r in ranks if r) / len(ranks),
        }
        print(name, metrics)
        report[name] = {**metrics, "rows": rows}
    (ROOT / "results/local-v3.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
