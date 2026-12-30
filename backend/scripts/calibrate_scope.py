"""Choose one intent-gate threshold using only synthetic development examples."""

import hashlib
import json
from pathlib import Path

from backend.app.scope import THRESHOLD, nonlegal_task
from backend.app.search import Engine, expand

ROOT = Path(__file__).resolve().parents[2]
DEV = ROOT / "tests_data/scope_dev.json"
OUTPUT = ROOT / "results/scope_dev.json"
GRID = (0.0, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.95, 1.01)


def measure(rows, threshold):
    false_refusals = correct_refusals = 0
    for row in rows:
        refused = not row["returned"] or (row["task"] and row["similarity"] < threshold)
        if row["in_scope"]:
            false_refusals += int(refused)
        else:
            correct_refusals += int(refused)
    return {
        "threshold": threshold,
        "false_refusals": false_refusals,
        "correct_refusals": correct_refusals,
    }


def main():
    raw = DEV.read_bytes()
    cases = json.loads(raw)
    if len({row["q"] for row in cases}) != len(cases):
        raise ValueError("Duplicate development query")
    engine = Engine(scope_gate=False)
    rows = []
    for i, case in enumerate(cases):
        q = case["q"]
        text = expand(q)
        vector = engine.encode("query: " + text)
        similarity = float(engine.index.search(vector, 1)[0][0, 0])
        rows.append(
            {
                "index": i,
                "in_scope": case["in_scope"],
                "task": nonlegal_task(text),
                "similarity": similarity,
                "returned": bool(engine.lookup(q, 5)),
            }
        )
    grid = [measure(rows, t) for t in GRID]
    # Prefer no incremental false refusals. Break ties toward a smaller gate.
    chosen = min(
        grid,
        key=lambda r: (r["false_refusals"], -r["correct_refusals"], r["threshold"]),
    )
    report = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "in_scope": sum(c["in_scope"] for c in cases),
        "out_of_scope": sum(not c["in_scope"] for c in cases),
        "baseline": grid[0],
        "selected": chosen,
        "grid": grid,
        "rows": rows,
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("baseline", grid[0], "selected", chosen, "configured", THRESHOLD)


if __name__ == "__main__":
    main()
