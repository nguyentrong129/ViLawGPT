"""CPU-only BM25 control over the GPU run's frozen candidate collection."""

import json
import re
import unicodedata
from array import array
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "local_runs/retrieval"
K1 = 1.2
B = 0.75
TOKEN = re.compile(r"[^\W_]+")


def tokenize(text):
    return TOKEN.findall(unicodedata.normalize("NFC", text).casefold())


def build(passages):
    """Keep only posting lists and document lengths in memory during search."""
    ids = sorted(passages)
    if len(ids) < 10:
        raise ValueError("At least ten documents required")
    lengths = np.empty(len(ids), dtype=np.float64)
    postings = defaultdict(lambda: (array("I"), array("I")))
    for i, docid in enumerate(ids):
        words = tokenize(passages.pop(docid)[:3000])
        lengths[i] = len(words)
        for token, count in Counter(words).items():
            rows, counts = postings[token]
            rows.append(i)
            counts.append(count)
    if not lengths.sum():
        raise ValueError("Empty corpus")
    norm = K1 * (1 - B + B * lengths / lengths.mean())
    for word, (rows, counts) in postings.items():
        index = np.frombuffer(rows, dtype=np.uint32)
        freq = np.frombuffer(counts, dtype=np.uint32)
        df = len(rows)
        idf = np.log1p((len(ids) - df + 0.5) / (df + 0.5))
        postings[word] = index, idf * (K1 + 1) * freq / (freq + norm[index])
    return ids, dict(postings)


def rank(text, ids, postings, k=10):
    scores = np.zeros(len(ids), dtype=np.float64)
    for token in tokenize(text):
        if token in postings:
            rows, weights = postings[token]
            scores[rows] += weights
    # Ties are broken by ascending document ID, including zero scores.
    return [ids[i] for i in np.argsort(-scores, kind="stable")[:k]]


def main():
    questions = json.loads((ROOT / "questions.json").read_text(encoding="utf8"))
    if not questions or len({q for q, _ in questions}) != len(questions):
        raise ValueError("Empty or duplicate queries")
    with (ROOT / "input/passages.json").open(encoding="utf8") as source:
        ids, postings = build(json.load(source))
    results = []
    for qid, question in questions:
        start = perf_counter()
        top = rank(question, ids, postings)
        elapsed = (perf_counter() - start) * 1000
        if len(set(top)) != 10 or not isinstance(qid, str):
            raise ValueError("Unexpected prediction format")
        results.append({"id": qid, "base": top, "base_ms": elapsed})
    (ROOT / "bm25.json").write_text(
        json.dumps(results, ensure_ascii=False), encoding="utf8"
    )
    print("documents", len(ids), "terms", len(postings), "queries", len(results))
    print("median_ms", median(row["base_ms"] for row in results))


if __name__ == "__main__":
    main()
