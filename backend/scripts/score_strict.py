"""Verify a downloaded grouped-law run and score locally against the sealed labels."""

import hashlib
import json

from backend.scripts.score_fusion import read, score, validate_ms, validate_rank
from backend.scripts.score_gpu import RESAMPLES, SEED
from backend.scripts.strict_experiment import ROOT, RUN, SPLIT

OUTPUT = RUN / "strict_output/vilaw_e5"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_run(folder, inputs):
    manifest = read(folder / "manifest.json")
    if manifest["inputs"] != inputs:
        raise ValueError("Unexpected input hashes")
    if manifest["model"] != "intfloat/multilingual-e5-small" or manifest[
        "revision"
    ] != ("614241f622f53c4eeff9890bdc4f31cfecc418b3"):
        raise ValueError("Unexpected embedding weights")
    checksums = manifest["outputs"]
    for name, expected in checksums.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or digest(path) != expected:
            raise ValueError(f"Unverified file: {name}")

    required = {"history.json", "best.json", "predictions.json"}
    if not required.issubset(checksums):
        raise ValueError("Outputs missing from the manifest")
    history = read(folder / "history.json")
    epochs = history["epochs"]
    if [e["step"] for e in epochs] != [91, 182, 273] or history["pool"] != 1766:
        raise ValueError("Unexpected training schedule or selection pool")
    chosen = max(epochs, key=lambda e: e["dev_mrr5"])
    best = read(folder / "best.json")
    if best != f"adapter-{chosen['step']}":
        raise ValueError("Selected adapter does not match validation scores")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if f"{best}/{name}" not in checksums:
            raise ValueError("Adapter files missing from manifest")
    for step in (240, 260, 273):
        prefix = f"step-{step:06d}"
        if prefix + ".sha256" not in checksums or prefix + ".pt" not in checksums:
            raise ValueError("Missing retained checkpoint")
        if read(folder / (prefix + ".sha256")) != checksums[prefix + ".pt"]:
            raise ValueError(f"Checkpoint sidecar mismatch at {step}")
    return manifest, best, history


def validate_predictions(rows, dev, test, corpus):
    if not isinstance(rows, list) or set(dev) & set(test):
        raise ValueError("Invalid predictions or overlapping query IDs")
    labels = dev | test
    indexed = {}
    for row in rows:
        q = row["id"]
        if (
            q not in labels
            or q in indexed
            or not labels[q]
            or not set(labels[q]) <= corpus
        ):
            raise ValueError(f"Unexpected or repeated query or unknown label: {q}")
        for key in ("base", "tuned"):
            validate_rank(q, key, row.get(key), corpus, 30)
            validate_ms(q, key, row.get(key + "_ms"))
        indexed[q] = {**row, "dense": row["base"], "dense_ms": row["base_ms"]}
    if indexed.keys() != labels.keys():
        raise ValueError("Missing predictions")
    return indexed


def summarize(rows, gold):
    report = score(rows, gold, ["dense", "tuned"])
    report["methods"]["base"] = report["methods"].pop("dense")
    report["delta_mrr@5_vs_base"] = report.pop("delta_mrr@5_vs_dense")
    return report


def main():
    split = read(ROOT / "results/law_split.json")
    hashes = split["sha256"]
    inputs = {
        "learn.json": hashes["input/learn.json"],
        "dev.json": hashes["input/dev.json"],
        "questions.json": hashes["blind/questions.json"],
        "passages.json": split["passages_sha256"],
    }
    manifest, best, history = verify_run(OUTPUT, inputs)

    def load(name):
        return read(SPLIT / name, hashes[name])

    train = load("input/learn.json")
    dev = {q: docs for q, _, docs in load("input/dev.json")}
    test = load("gold/gold.json")
    questions = load("blind/questions.json")
    corpus = set(read(RUN / "input/passages.json", inputs["passages.json"]))
    sizes = tuple(map(len, (train, dev, test, corpus)))
    if sizes != (2168, 240, 70, 61425) or {q for q, _ in questions} != set(test):
        raise ValueError(f"Unexpected split sizes or mismatched test IDs: {sizes}")
    rows = validate_predictions(read(OUTPUT / "predictions.json"), dev, test, corpus)
    report = {
        "scope": "Grouped parent laws. Independent training from base. Previously observed 70-question test slice, not a fresh external benchmark.",
        "counts": split["counts"],
        "corpus_size": len(corpus),
        "training_selection": {
            "best": best,
            "candidate_pool": history["pool"],
            "base_dev_mrr5": history["base"],
            "epochs": history["epochs"],
        },
        "latency_scope": "GPU query embedding and ranking on precomputed index, excluding model and index construction.",
        "bootstrap": {"unit": "query", "seed": SEED, "resamples": RESAMPLES},
        "validation": summarize(rows, dev),
        "test": summarize(rows, test),
        "manifest": manifest,
        "gold_sha256": hashes["gold/gold.json"],
    }
    out = ROOT / "results/strict.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
    tmp.replace(out)
    print(best)
    for split_name in ("validation", "test"):
        print(split_name, json.dumps(report[split_name], indent=2))


if __name__ == "__main__":
    main()
