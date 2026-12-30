"""Static audit of clause overlap between train/dev/test for ViLaw retrieval.

Read-only on data. Writes exactly one file: results/audit.json at the repo
root (or --out). Stdlib only.
Run: python backend/scripts/audit_split.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

_EX = 200  # cap on example lists in the report
_TEXT_EX = 40  # cap on duplicate-text example groups


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s or "")).casefold().strip()


def norm_code(c) -> str:
    return unicodedata.normalize("NFC", str(c)).casefold()


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows_to(rows):
    """[id, question, positives?, negatives?] -> ids, questions, pos, neg (norm codes)."""
    ids, qs, pos, neg = [], [], [], []
    for r in rows:
        ids.append(str(r[0]))
        qs.append(r[1])
        if len(r) > 2:
            pos.extend(norm_code(c) for c in r[2])
        if len(r) > 3:
            neg.extend(
                norm_code(c) for c in ([r[3]] if isinstance(r[3], str) else r[3])
            )
    return ids, qs, pos, neg


def cap(lst, cap=_EX):
    lst = sorted(lst)
    return {"count": len(lst), "examples": lst[:cap], "truncated": len(lst) > cap}


def pair_report(a, b):
    return cap(a & b)


def labels_for(code, sets):
    return sorted(n for n, s in sets.items() if code in s)


def main(root=None, out=None) -> int:
    repo = Path(root) if root else Path(__file__).resolve().parents[2]
    out = Path(out) if out else repo / "results" / "audit.json"
    base = repo / "local_runs" / "retrieval"
    inp = base / "input"

    learn = json.loads((inp / "learn.json").read_text(encoding="utf8"))
    dev = json.loads((inp / "dev.json").read_text(encoding="utf8"))
    passages = json.loads((inp / "passages.json").read_text(encoding="utf8"))
    questions = json.loads((base / "questions.json").read_text(encoding="utf8"))
    gold = json.loads((base / "gold.json").read_text(encoding="utf8"))

    l_ids, l_qs, l_pos, l_neg = rows_to(learn)
    d_ids, d_qs, d_pos, _ = rows_to(dev)
    t_ids, t_qs, _, _ = rows_to(questions)
    t_pos = [norm_code(c) for v in gold.values() for c in v]

    p_codes = {norm_code(k): k for k in passages}
    sets = {
        "train_pos": set(l_pos),
        "train_neg": set(l_neg),
        "dev": set(d_pos),
        "test": set(t_pos),
    }

    # 1. integrity
    missing = {
        "train_pos": cap([c for c in l_pos if c not in p_codes]),
        "train_neg": cap([c for c in l_neg if c not in p_codes]),
        "dev": cap([c for c in d_pos if c not in p_codes]),
        "test": cap([c for c in t_pos if c not in p_codes]),
    }
    conflicts = cap(
        [
            str(r[0])
            for r in learn
            if len(r) > 3
            and {norm_code(c) for c in r[2]}
            & {norm_code(c) for c in ([r[3]] if isinstance(r[3], str) else r[3])}
        ]
    )
    qids, gids = set(t_ids), {str(k) for k in gold}
    gold_mismatch = {
        "in_gold_not_questions": cap(sorted(gids - qids)),
        "in_questions_not_gold": cap(sorted(qids - gids)),
    }

    # 2. clause-code overlap
    overlap = {
        "train_pos_x_test": pair_report(sets["train_pos"], sets["test"]),
        "train_neg_x_test": pair_report(sets["train_neg"], sets["test"]),
        "train_pos_x_dev": pair_report(sets["train_pos"], sets["dev"]),
        "train_neg_x_dev": pair_report(sets["train_neg"], sets["dev"]),
        "dev_x_test": pair_report(sets["dev"], sets["test"]),
        "train_pos_x_train_neg": pair_report(sets["train_pos"], sets["train_neg"]),
    }

    # 3. question id / normalized text overlap
    qid = {
        "train_x_dev": pair_report(set(l_ids), set(d_ids)),
        "train_x_test": pair_report(set(l_ids), set(t_ids)),
        "dev_x_test": pair_report(set(d_ids), set(t_ids)),
    }
    lq, dq, tq = (
        set(map(norm_text, l_qs)),
        set(map(norm_text, d_qs)),
        set(map(norm_text, t_qs)),
    )
    qtxt = {
        "train_x_dev": pair_report(lq, dq),
        "train_x_test": pair_report(lq, tq),
        "dev_x_test": pair_report(dq, tq),
        "note": "exact NFC+casefold match only; near-dup not covered",
    }

    # 4. passage text duplication across splits
    def dup_groups(keyfn, note):
        groups = defaultdict(list)
        for k, v in passages.items():
            groups[keyfn(v)].append(norm_code(k))
        dups = {c: g for c, g in groups.items() if len(g) > 1}
        cross = 0
        for g in dups.values():
            if len({s.split("_")[0] for c in g for s in labels_for(c, sets)}) > 1:
                cross += 1
        examples = []
        for code_key, g in sorted(dups.items())[:_TEXT_EX]:
            examples.append(
                {
                    "codes": g,
                    "splits": sorted({s for c in g for s in labels_for(c, sets)}),
                    "text_head": norm_text(passages[p_codes[g[0]]])[:100],
                }
            )
        return {
            "groups": len(dups),
            "cross_split_groups": cross,
            "examples": examples,
            "note": note,
        }

    text_dup = {
        "raw": dup_groups(str, "identical raw text"),
        "normalized": dup_groups(norm_text, "identical after NFC+casefold+whitespace"),
    }

    # 5. verdicts
    verdicts = []
    blocker = False

    def flag(f, detail, severity):
        nonlocal blocker
        verdicts.append({"flag": f, "detail": detail, "severity": severity})
        blocker = blocker or severity == "blocker"

    if overlap["train_pos_x_test"]["count"]:
        flag(
            "LEAK",
            f"test gold shares {overlap['train_pos_x_test']['count']} clauses with train positives",
            "blocker",
        )
    if overlap["train_neg_x_test"]["count"]:
        flag(
            "LEAK",
            f"test gold shares {overlap['train_neg_x_test']['count']} clauses with train NEGATIVES (pushed down in training)",
            "blocker",
        )
    if overlap["dev_x_test"]["count"]:
        flag(
            "LEAK",
            f"test gold shares {overlap['dev_x_test']['count']} clauses with dev (selection set)",
            "blocker",
        )
    if overlap["train_pos_x_dev"]["count"] or overlap["train_neg_x_dev"]["count"]:
        flag(
            "DEV_OVERLAP",
            "Some dev and train queries refer to the same clauses. Selection scores may be optimistic. Report unseen laws separately.",
            "warning",
        )
    if conflicts["count"]:
        flag(
            "CONFLICT",
            f"{conflicts['count']} train items list the same clause as positive and negative",
            "blocker",
        )
    if any(m["count"] for m in missing.values()):
        flag("MISSING", "codes referenced but absent from passages.json", "blocker")
    if (
        qid["train_x_test"]["count"]
        or qid["dev_x_test"]["count"]
        or qid["train_x_dev"]["count"]
    ):
        flag("QID", "question id overlap across splits", "blocker")
    if (
        gold_mismatch["in_gold_not_questions"]["count"]
        or gold_mismatch["in_questions_not_gold"]["count"]
    ):
        flag("GOLD", "gold/question id sets do not match", "blocker")
    if text_dup["raw"]["cross_split_groups"]:
        flag(
            "TEXT_DUP",
            f"{text_dup['raw']['cross_split_groups']} raw-identical passage groups span 2+ splits",
            "warning",
        )
    if (
        text_dup["normalized"]["cross_split_groups"]
        > text_dup["raw"]["cross_split_groups"]
    ):
        flag(
            "TEXT_DUP",
            "additional normalized-only duplicate passage groups span splits",
            "warning",
        )
    if qtxt["train_x_test"]["count"] or qtxt["dev_x_test"]["count"]:
        flag("QTEXT", "exact question text shared across splits", "warning")

    ok = not blocker
    rep = {
        "inputs": (
            {n: sha256(inp / n) for n in ("learn.json", "dev.json", "passages.json")}
            | {n: sha256(base / n) for n in ("questions.json", "gold.json")}
        ),
        "counts": {
            "learn_items": len(learn),
            "dev_items": len(dev),
            "test_items": len(questions),
            "passages": len(passages),
            "distinct_codes": {k: len(v) for k, v in sets.items()},
        },
        "integrity": {
            "missing_codes": missing,
            "train_pos_neg_conflicts": conflicts,
            "gold_question_mismatch": gold_mismatch,
        },
        "code_overlap": overlap,
        "law_overlap": {
            name: len(
                {x.rsplit("+", 1)[0] for x in sets[a]}
                & {x.rsplit("+", 1)[0] for x in sets[b]}
            )
            for name in overlap
            for a, b in [name.split("_x_")]
        },
        "question_ids": qid,
        "question_texts": qtxt,
        "passage_texts": text_dup,
        "verdicts": verdicts,
        "ok": ok,
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf8")
    tmp.replace(out)
    print("audit ->", out)
    print(
        "ok:",
        ok,
        "| blockers:",
        sum(v["severity"] == "blocker" for v in verdicts),
        "| warnings:",
        sum(v["severity"] == "warning" for v in verdicts),
    )
    for v in verdicts:
        print(" ", v["severity"].upper(), v["flag"], "-", v["detail"])
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root", default=None, help="repo root (default: two levels up from this file)"
    )
    ap.add_argument(
        "--out", default=None, help="output path (default: <root>/results/audit.json)"
    )
    a = ap.parse_args()
    raise SystemExit(main(a.root, a.out))
