"""Export unlabeled BM25 rankings for late fusion with dense retrieval."""

import hashlib
import json
from time import perf_counter

from backend.scripts.bm25_gpu_control import ROOT, build, rank


def main():
    lock = json.loads((ROOT / "lock.json").read_bytes())

    def load(path):
        p = ROOT / path
        raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() != lock[p.name]:
            raise ValueError(f"Input changed: {path}")
        return json.loads(raw)

    queries = [(qid, text) for qid, text, _ in load("input/dev.json")]
    queries.extend(load("questions.json"))
    ids, postings = build(load("input/passages.json"))
    if len(ids) != 61425 or len(queries) != 1004:
        raise ValueError("Unexpected retrieval benchmark size")
    results, timings = {}, {}
    for qid, text in queries:
        start = perf_counter()
        top = rank(text, ids, postings, k=50)
        timings[qid] = 1000 * (perf_counter() - start)
        if not isinstance(qid, str) or qid in results or len(set(top)) != 50:
            raise ValueError(f"Unexpected prediction for {qid}")
        results[qid] = top
    directory = ROOT / "fusion"
    directory.mkdir(exist_ok=True)
    output = directory / "bm.json"
    for target, data in [(ROOT / "bm_ms.json", timings), (output, results)]:
        tmp = target.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf8"
        )
        tmp.replace(target)
    print("queries", len(results), "documents", len(ids))
    print("bm.json", hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
