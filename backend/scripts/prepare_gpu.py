"""Prepare private training input. Keep the evaluation labels on the scoring machine."""

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "local_runs/retrieval"
RAW = ROOT / "raw"
OUT = ROOT / "input"


def lines(name):
    with (RAW / f"{name}.jsonl").open(encoding="utf8") as f:
        yield from (json.loads(s) for s in f)


def words(s):
    return re.findall(r"\w+", unicodedata.normalize("NFC", s).casefold())


def dump(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf8"
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    docs = {x["_id"]: x["title"] + "\n" + x["text"] for x in lines("corpus")}
    qs = {x["_id"]: x["text"] for x in lines("queries")}
    splits = []
    for name in ["train", "test"]:
        labels = defaultdict(set)
        for x in lines("qrels-" + name):
            assert x["score"] == 1 and x["corpus-id"] in docs
            labels[x["query-id"]].add(x["corpus-id"])
        splits.append(labels)
    tr, te = splits
    overlap = tr.keys() & te.keys()
    fingerprint = {k: " ".join(words(v)) for k, v in qs.items()}
    test = sorted(te.keys() - overlap)
    forbidden = {fingerprint[k] for k in te}
    pool = sorted(
        (k for k in tr.keys() - overlap if fingerprint[k] not in forbidden),
        key=lambda k: hashlib.sha256(fingerprint[k].encode()).hexdigest(),
    )
    valid = {fingerprint[k] for k in pool[:240]}
    learn = [k for k in pool if fingerprint[k] not in valid]
    dev = [k for k in pool if fingerprint[k] in valid]
    assert not {fingerprint[k] for k in learn} & valid
    assert len(docs) == 61425 and len(test) == 764
    # Mine negatives only from train documents, not from test qrels.
    candidates = sorted(set.union(*(tr[k] for k in learn)))
    postings = defaultdict(list)
    lengths = {}
    for d in candidates:
        tokens = words(docs[d][:1100])
        lengths[d] = len(tokens)
        for w, n in Counter(tokens).items():
            postings[w].append((d, n))
    avg = sum(lengths.values()) / len(candidates)
    pairs = []
    for k in learn:
        scores = Counter()
        for w in sorted(set(words(qs[k]))):
            hits = postings[w]
            idf = math.log((len(candidates) + 1) / (len(hits) + 0.5))
            for d, n in hits:
                scores[d] += idf * n / (n + 1.2 * (0.25 + 0.75 * lengths[d] / avg))
        positives = sorted(tr[k])
        neg = next(
            d
            for d, _ in scores.most_common()
            if d not in positives and all(docs[d] != docs[p] for p in positives)
        )
        pairs.append([k, qs[k], positives, neg])
    dump(OUT / "learn.json", pairs)
    dump(OUT / "dev.json", [[k, qs[k], sorted(tr[k])] for k in dev])
    dump(OUT / "passages.json", docs)
    dump(ROOT / "questions.json", [[k, qs[k]] for k in test])
    dump(ROOT / "gold.json", {k: sorted(te[k]) for k in test})
    dump(
        OUT / "dataset-metadata.json",
        {
            "id": "tqn1294/vilaw-e5-private-v3",
            "title": "ViLaw E5 private v3",
            "licenses": [{"name": "other"}],
        },
    )
    lock = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            *RAW.glob("*.jsonl"),
            *OUT.glob("*.json"),
            ROOT / "gold.json",
            ROOT / "questions.json",
        ]
    }
    dump(ROOT / "lock.json", lock)
    print(len(learn), len(dev), len(test), len(overlap), len(candidates))


if __name__ == "__main__":
    main()
