"""Single-pass local retrieval and abstention check on 40 frozen probes."""

import hashlib
import json
from pathlib import Path

from backend.app.search import Engine

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "tests_data/independent.json"
OUTPUT = ROOT / "results/scope.json"
SHA256 = "ab25bf441042cad977e7d4f3109ff790c8b5604a676b710243006c4225430003"


def summarize(rows):
    positive = [r for r in rows if r["in_scope"]]
    negative = [r for r in rows if not r["in_scope"]]
    hits = {str(k): sum(0 < r["rank"] <= k for r in positive) for k in (1, 3, 5)}
    rejected = sum(r["refused"] for r in negative)
    return {
        "n_in_scope": len(positive),
        "n_out_of_scope": len(negative),
        "hits": hits,
        "hit_rate": {k: n / len(positive) for k, n in hits.items()},
        "mrr5": sum(1 / r["rank"] for r in positive if r["rank"]) / len(positive),
        "in_scope_refused": sum(r["refused"] for r in positive),
        "out_of_scope_refused": rejected,
        "out_of_scope_refusal_rate": rejected / len(negative),
        "out_of_scope_answered": len(negative) - rejected,
    }


def main():
    raw = INPUT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Independent benchmark changed")
    engine = Engine()
    rows = []
    for i, case in enumerate(json.loads(raw), start=1):
        key = case["key"]
        if key is not None and key not in engine.articles:
            raise ValueError(f"Missing reference at case {i}")
        found = [s["key"] for s in engine.lookup(case["q"], 5)]
        rows.append(
            {
                "id": i,
                "difficulty": case["difficulty"],
                "in_scope": key is not None,
                "rank": found.index(key) + 1 if key in found else 0,
                "refused": not found,
                "found": found,
            }
        )
    report = {
        "sha256": SHA256,
        "engine": "Engine()",
        "n_indexed": len(engine.keys),
        "overall": summarize(rows),
        "by_difficulty": {
            level: summarize([r for r in rows if r["difficulty"] == level])
            for level in ("standard", "hard")
        },
        "rows": rows,
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(report["overall"])
    print(report["by_difficulty"])


if __name__ == "__main__":
    main()
