"""Prepare a separate parent-law-disjoint split. No predictions are consumed.

Run with python -m backend.scripts.split_laws. Only training triples contain
hard negatives. The 70 test queries are a previously examined diagnostic slice,
not a newly collected, untouched benchmark. Start from base weights when training
on this split. Do not upload the local gold directory with the training inputs.
"""

import hashlib
import itertools
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from backend.scripts.bm25_gpu_control import build, rank
from backend.scripts.score_fusion import read, unseen_laws

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "local_runs/retrieval"
OUT = RUN / "by_law"


def tokens(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold())


def norm(text):
    return " ".join(tokens(text))


def law(key):
    number, article = key.rsplit("+", 1)
    if not number or not article:
        raise ValueError("Missing law or article ID")
    return unicodedata.normalize("NFC", number).casefold()


def similar(texts):
    """Exact Jaccard >= 0.90 on token trigram sets, including exact repeats.

    A match must include at least 90% of each set, hence at least one gram
    from the first floor(n/10)+1 grams of the current set. The index covers
    all grams of every earlier set. Recheck the exact ratio for each candidate.
    """
    postings = defaultdict(list)
    previous = {}
    for key in sorted(texts):
        words = tokens(texts[key])
        if not words:
            raise ValueError(f"Missing normalized text: {key}")
        grams = set(zip(words, words[1:], words[2:])) or {tuple(words)}
        prefix = sorted(grams)[: len(grams) // 10 + 1]
        candidates = {other for gram in prefix for other in postings[gram]}
        for other in sorted(candidates):
            existing = previous[other]
            if 10 * min(len(grams), len(existing)) < 9 * max(len(grams), len(existing)):
                continue
            common = len(grams & existing)
            if 19 * common >= 9 * (len(grams) + len(existing)):
                yield key, other
        previous[key] = grams
        for gram in grams:
            postings[gram].append(key)


def groups(questions, labels, passages):
    """Group multi-answer questions and near-duplicates transitively."""
    graph = {q: set() for q in questions}

    def join(a, b):
        graph[a].add(b)
        graph[b].add(a)

    owner = {}
    representatives = {}
    for q in sorted(labels):
        for doc in labels[q]:
            owner[doc] = q
            join(q, representatives.setdefault(law(doc), q))
    query_pairs = list(similar(questions))
    for a, b in query_pairs:
        join(a, b)
    article_pairs = list(similar(passages))
    twins = defaultdict(set)
    for a, b in article_pairs:
        join(owner[a], owner[b])
        twins[a].add(b)
        twins[b].add(a)
    components = []
    while graph:
        todo = [next(iter(graph))]
        component = set()
        while todo:
            key = todo.pop()
            if key in graph:
                component.add(key)
                todo.extend(graph.pop(key))
        components.append(component)
    return components, twins, query_pairs, article_pairs


def select_dev(components, target=240):
    """Exact subset sum on connected components, ordered by a fixed hash."""

    def order(component):
        return hashlib.sha256(" ".join(sorted(component)).encode()).digest()

    choices = {0: set()}
    for group in sorted(components, key=order):
        for size, subset in tuple(choices.items()):
            n = size + len(group)
            if n <= target and n not in choices:
                choices[n] = subset | group
        if target in choices:
            return choices[target]
    raise ValueError("Could not form the requested validation set")


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode()
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return hashlib.sha256(raw).hexdigest()


def main():
    lock = read(RUN / "lock.json")

    def load(path):
        return read(RUN / path, lock[Path(path).name])

    learn, dev = load("input/learn.json"), load("input/dev.json")
    test = unseen_laws(learn, {q: docs for q, _, docs in dev}, load("gold.json"))
    queries = {q: text for q, text in load("questions.json") if q in test}
    labels = dict(test)
    for q, text, answers, *_ in learn + dev:
        if q in queries or not answers:
            raise ValueError("Conflicting query IDs or missing answers")
        queries[q], labels[q] = text, answers
    if len(test) != 70 or len(queries) != 2478 or labels.keys() != queries.keys():
        raise ValueError("Input split changed")
    corpus = load("input/passages.json")
    docs = {key: corpus[key] for answers in labels.values() for key in answers}
    del corpus
    components, twins, qpairs, dpairs = groups(queries, labels, docs)
    # Never discard a predetermined test question. Quarantine any connected
    # examples from the development pool, without consulting model predictions.
    pool = [c for c in components if c.isdisjoint(test)]
    validation = select_dev(pool)
    train = set.union(*pool) - validation
    candidates = {d for q in train for d in labels[q]}
    ids, postings = build({key: docs[key] for key in candidates})
    triples = []
    for q in sorted(train):
        forbidden = set(labels[q]).union(*(twins[key] for key in labels[q]))
        order = rank(queries[q], ids, postings, k=len(ids))
        negative = next(key for key in order if key not in forbidden)
        triples.append([q, queries[q], labels[q], negative])

    partitions = {"train": train, "validation": validation, "test": set(test)}
    passages = {s: {d for q in qs for d in labels[q]} for s, qs in partitions.items()}
    for q, _, positives, negative in triples:
        if negative not in passages["train"] or negative in positives:
            raise ValueError(f"Invalid hard negative: {q}")
    overlaps = {}
    for a, b in itertools.combinations(partitions, 2):
        qa, qb = partitions[a], partitions[b]
        da, db = passages[a], passages[b]
        checks = {
            "query_id": len(qa & qb),
            "query_text": len(
                {norm(queries[q]) for q in qa} & {norm(queries[q]) for q in qb}
            ),
            "article_id": len(da & db),
            "article_text": len(
                {norm(docs[k]) for k in da} & {norm(docs[k]) for k in db}
            ),
            "parent_law": len(set(map(law, da)) & set(map(law, db))),
            "similar_queries": sum(
                (x in qa and y in qb) or (y in qa and x in qb) for x, y in qpairs
            ),
            "similar_articles": sum(
                (x in da and y in db) or (y in da and x in db) for x, y in dpairs
            ),
        }
        if any(checks.values()):
            raise ValueError(f"Overlap {a}/{b}: {checks}")
        overlaps[f"{a}_vs_{b}"] = checks

    outputs = {
        "input/learn.json": triples,
        "input/dev.json": [[q, queries[q], labels[q]] for q in sorted(validation)],
        "blind/questions.json": [[q, queries[q]] for q in sorted(test)],
        "gold/gold.json": test,
    }
    report = {
        "purpose": "Secondary split for future training from base weights. No model scores used.",
        "test_origin": "Previously inspected 70 queries with all parent laws absent from original train and validation labels and train negatives.",
        "source": "local_runs/retrieval/",
        "source_lock_sha256": hashlib.sha256(
            (RUN / "lock.json").read_bytes()
        ).hexdigest(),
        "passages_sha256": lock["passages.json"],
        "output": "local_runs/retrieval/by_law/",
        "counts": {
            part: {
                "queries": len(qs),
                "positive_pairs": sum(len(labels[q]) for q in qs),
                "distinct_articles": len(passages[part]),
                "parent_laws": len(set(map(law, passages[part]))),
            }
            for part, qs in partitions.items()
        },
        "quarantined_from_original_train_pool": len(queries)
        - sum(map(len, partitions.values())),
        "hard_negatives": {
            "count": len(triples),
            "distinct_articles": len({row[3] for row in triples}),
            "source": "BM25 over new train positives only, excluding all labeled positives and similar articles per query",
        },
        "grouping": "Connected parent laws and text pairs with token trigram Jaccard >= 0.90 after NFC, casefold, punctuation and whitespace folding. Hash-ordered whole groups fill 240 validation slots.",
        "overlap_including_negatives": overlaps,
        "sha256": {path: write(OUT / path, value) for path, value in outputs.items()},
    }
    write(ROOT / "results/law_split.json", report)
    print(report["counts"])


if __name__ == "__main__":
    main()
