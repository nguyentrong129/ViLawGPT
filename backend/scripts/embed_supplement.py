"""Build extra vectors without modifying the original FAISS snapshot."""

import argparse
import hashlib

import numpy as np

from backend.app.search import DATA, SUPPLEMENTS, Engine, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doc", choices=SUPPLEMENTS, default="179942")
    doc = parser.parse_args().doc
    source = DATA / SUPPLEMENTS[doc][0] / f"{doc}.json"
    engine = Engine(baseline=True)
    articles = read(source)["articles"]
    vectors = np.vstack(
        [engine.encode("passage: " + s.strip()) for s in articles.values()]
    )
    tmp = source.with_suffix(".tmp.npz")
    np.savez(
        tmp, vectors=vectors, digest=hashlib.sha256(source.read_bytes()).hexdigest()
    )
    tmp.replace(source.with_suffix(".npz"))
    print(vectors.shape)


if __name__ == "__main__":
    main()
