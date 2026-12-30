"""Offline RRF top-30 hybrid fusion, scored against frozen gold.

CPU-only. Fuses Codex's frozen artifacts so the one missing design item
(RRF top-30 pool) can be evaluated without re-running the GPU jobs:

  - local_runs/retrieval/fusion/bm.json   BM25 top-50 (CPU)
  - local_runs/retrieval/evaluate/benchmark/dense.json  dense base/tuned top-10
  - local_runs/retrieval/gold.json        test gold (764)
  - local_runs/retrieval/input/{learn,dev}.json          for the unseen-law split

Matching is NFC+casefold-normalized so the Vietnamese-diacritic clause-code
variants flagged by audit_split do not double-count. Writes exactly one file:
results/rrf-top30.json.
Run: python -m backend.scripts.fusion_rrf
"""

from __future__ import annotations

import json
import random
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "local_runs" / "retrieval"
OUT = ROOT / "results" / "rrf-top30.json"

K_RRF = 60          # standard reciprocal-rank-constant
RRF_K = 30          # candidate pool size the rerank stage would consume
BOOTSTRAP = 2000
SEED = 42

# import the OOD-70 split helper (stdlib only)
sys.path.insert(0, str(ROOT / "backend" / "scripts"))
from score_fusion import unseen_laws  # noqa: E402


def norm(c) -> str:
    return unicodedata.normalize("NFC", str(c)).casefold()


def load(name: str):
    p = RUN / name
    return json.loads(p.read_bytes().decode("utf8"))


def rrf(rankings, k: int = K_RRF, out: int = RRF_K):
    """Fuse ordered candidate lists by reciprocal rank; return top `out` ids.

    Ties break by ascending document id so the result is deterministic.
    """
    score = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + rank)
    # stable: sort by (-score, doc). items are (doc, score) -> keep doc.
    ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
    return [doc for doc, _ in ranked][:out]


def metrics(ranking, gold_norm, k5):
    """Recall@1/3/5, MRR@5, nDCG@5 over a single gold set (may have >1 doc)."""
    r1 = int(norm(ranking[0]) in gold_norm) if ranking else 0
    hits = [1.0 if norm(d) in gold_norm else 0.0 for d in ranking]
    recall = {1: r1, 3: any(h for h in hits[:3]), 5: any(h for h in hits[:5])}
    first = next((i for i, h in enumerate(hits[:5]) if h), None)
    mrr = 1.0 / (first + 1) if first is not None else 0.0
    # nDCG@5 with binary relevance, ideal = all gold docs ranked at top
    import math
    dlcs = [1.0 / math.log2(i + 2) for i in range(5)]
    dcg = sum(h * dlcs[i] for i, h in enumerate(hits[:5]))
    ideal = len(gold_norm)
    idcg = sum(dlcs[: ideal]) if ideal > 0 else 1.0
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return {"recall": recall, "mrr": mrr, "ndcg": ndcg}


def pair_ci(cand, base, n_q, k5):
    """Paired-query bootstrap CI on per-query MRR@5 delta vs base (dense alone)."""
    d = [cand[i] - base[i] for i in range(n_q)]
    rng = random.Random(SEED)
    boots = [sum(rng.choices(d, k=n_q)) / n_q for _ in range(BOOTSTRAP)]
    boots.sort()
    lo = boots[int(BOOTSTRAP * 0.025)]
    hi = boots[int(BOOTSTRAP * 0.975) - 1]
    return {"mean": sum(d) / n_q, "ci95": [lo, hi]}


def main() -> int:
    bm = load("fusion/bm.json")           # {qid: [clause x50]}
    dense = load("evaluate/benchmark/dense.json")  # list rows: id, base, tuned
    gold_raw = load("gold.json")          # {qid: [clause xN]}
    learn = load("input/learn.json")
    dev = load("input/dev.json")
    test = gold_raw

    gold = {q: [c for c in docs] for q, docs in test.items()}
    # unseen_laws expects dev as {qid: [clause...]} (as in score_fusion.main)
    dev_map = {qid: docs for qid, _q, docs in dev}
    unseen = unseen_laws(learn, dev_map, test)
    print("unseen-law OOD queries:", len(unseen), "of", len(gold))

    # dense per-method top-10 keyed by qid
    dense_by = {r["id"]: r for r in dense}
    base10 = {q: dense_by[q]["base"] for q in dense_by}
    tuned10 = {q: dense_by[q]["tuned"] for q in dense_by}

    gnorm = {q: {norm(c) for c in docs} for q, docs in gold.items()}

    # assemble candidate pools per query: pools[pool_name][qid] -> [clause...]
    pools = {
        "bm25_30": {},
        "dense_tuned_10": {},
        "rrf_30": {},
        "rrf_bm_base": {},
    }
    for q in gold:
        bm50 = bm.get(q, [])
        pools["bm25_30"][q] = bm50[: RRF_K]
        pools["dense_tuned_10"][q] = tuned10.get(q, [])
        pools["rrf_30"][q] = rrf([bm50, tuned10.get(q, [])])
        pools["rrf_bm_base"][q] = rrf([bm50, base10.get(q, [])])  # ablation: base dense

    qids_all = sorted(gold)
    qids_ood = sorted(unseen)

    def agg(pool_name, qids, base_pool=None):
        vals = []
        for q in qids:
            m = metrics(pools[pool_name][q], gnorm[q], k5=5)
            vals.append(m)
        n = len(qids)
        out = {
            "n": n,
            "Recall@1": sum(v["recall"][1] for v in vals) / n,
            "Recall@3": sum(v["recall"][3] for v in vals) / n,
            "Recall@5": sum(v["recall"][5] for v in vals) / n,
            "MRR@5": sum(v["mrr"] for v in vals) / n,
            "nDCG@5": sum(v["ndcg"] for v in vals) / n,
        }
        return out, [v["mrr"] for v in vals]

    report = {
        "corpus": "61425 clauses (GreenNode)",
        "k_rrf": K_RRF,
        "pool_size": RRF_K,
        "note": (
            "RRF pool = reciprocal-rank fusion of frozen BM25 top-50 and dense "
            "top-10 (LoRA tuned). Rerank cross-encoder is NOT applied here (needs GPU); "
            "this is the pre-rerank candidate set. Codes NFC+casefold-normalized."
        ),
        "bootstrap": {"seed": SEED, "resamples": BOOTSTRAP, "unit": "query"},
        "full_test_764": {},
        "ood_unseen_laws": {"n": len(qids_ood), "methods": {}},
        "ci_vs_dense_tuned": {},
    }

    for pool in ("bm25_30", "dense_tuned_10", "rrf_30", "rrf_bm_base"):
        rep, mrrs = agg(pool, qids_all)
        report["full_test_764"][pool] = rep
        ood_rep, _ = agg(pool, qids_ood) if qids_ood else None
        if ood_rep:
            report["ood_unseen_laws"]["methods"][pool] = ood_rep

    # paired CIs vs dense_tuned for the two RRF variants (all 764 and OOD)
    for pool in ("rrf_30", "rrf_bm_base"):
        _, mrrs_pool = agg(pool, qids_all)
        _, mrrs_base = agg("dense_tuned_10", qids_all)
        base10_mrr = mrrs_base  # aligned by qid order? no—recompute aligned
        # recompute aligned per-query arrays
        def aligned(pooln, qids):
            return [metrics(pools[pooln][q], gnorm[q], 5)["mrr"] for q in qids]
        base_mrr = aligned("dense_tuned_10", qids_all)
        cand_mrr = aligned(pool, qids_all)
        report["ci_vs_dense_tuned"][pool + "_full"] = pair_ci(cand_mrr, base_mrr, len(qids_all), 5)
        if qids_ood:
            report["ci_vs_dense_tuned"][pool + "_ood"] = pair_ci(
                aligned(pool, qids_ood), aligned("dense_tuned_10", qids_ood), len(qids_ood), 5)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf8")
    tmp.replace(OUT)

    print("== full 764 ==")
    for p, r in report["full_test_764"].items():
        print(f"  {p:16} R@1 {r['Recall@1']:.4f} R@5 {r['Recall@5']:.4f} MRR5 {r['MRR@5']:.4f} nDCG5 {r['nDCG@5']:.4f}")
    print("== OOD unseen-laws ==", report["ood_unseen_laws"]["n"])
    for p, r in report["ood_unseen_laws"]["methods"].items():
        print(f"  {p:16} R@1 {r['Recall@1']:.4f} R@5 {r['Recall@5']:.4f} MRR5 {r['MRR@5']:.4f}")
    print("== CI vs dense_tuned ==")
    for p, c in report["ci_vs_dense_tuned"].items():
        print(f"  {p:16} dMRR {c['mean']:+.4f} CI95 [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
