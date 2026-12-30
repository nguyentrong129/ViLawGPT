"""Build (offline) a private single-script Kaggle run from the shared E5 trainer."""

import ast
import hashlib
import json
import shutil
from pathlib import Path

from backend.scripts.score_fusion import read

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "local_runs/retrieval"
SPLIT = RUN / "by_law"
DATASET = "tqn1294/vilaw-grouped-laws"
KERNEL = "tqn1294/vilaw-unseen-laws"

EVAL_SOURCE = """
from peft import PeftModel


@torch.inference_mode()
def predict():
    docs = load("passages.json")
    dev = load("dev.json")
    test = load("questions.json")
    assert len(dev) == 240 and len(test) == 70
    queries = [(qid, q) for qid, q, _ in dev] + test
    assert len({qid for qid, _ in queries}) == 310
    ids = list(docs)
    texts = ["passage: " + docs[key][:3000] for key in ids]
    rows = [{"id": qid} for qid, _ in queries]
    adapter = OUT / json.loads((OUT / "best.json").read_bytes())
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = AutoModel.from_pretrained(MODEL, revision=REV, use_safetensors=True).cuda().eval()
    for name in ("base", "tuned"):
        if name == "tuned":
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload().eval()
        blocks = []
        for i in range(0, len(ids), 4096):
            blocks.append(encode(model, tok, texts[i : i + 4096], 160))
            print(name, i, flush=True)
        matrix = torch.cat(blocks)
        assert matrix.shape == (61425, 384) and torch.isfinite(matrix).all()
        embed(model, tok, ["query: " + queries[0][1]], 64)
        torch.cuda.synchronize()
        for row, (_, question) in zip(rows, queries, strict=True):
            start = time.perf_counter()
            vec = embed(model, tok, ["query: " + question], 64)
            values, rank = (vec @ matrix.T).topk(30)
            row[name] = [ids[i] for i in rank[0].tolist()]
            row[name + "_ms"] = 1000 * (time.perf_counter() - start)
            assert torch.isfinite(values).all()
        del blocks, matrix
        write_json(OUT / "predictions.json", rows)
    checksums = {
        f.relative_to(OUT).as_posix(): digest(f)
        for f in sorted(OUT.rglob("*"))
        if f.is_file() and f.name != "manifest.json"
    }
    write_json(OUT / "manifest.json", {
        "inputs": HASHES, "outputs": checksums, "revision": REV,
        "model": MODEL, "gpu": torch.cuda.get_device_name(),
    })
    print("COMPLETE", len(rows), flush=True)


if __name__ == "__main__":
    load("questions.json")
    train()
    torch.cuda.empty_cache()
    predict()
"""


def make_source(hashes):
    """Reuse all trainer definitions without executing the GPU code locally."""
    source = Path(__file__).with_name("train_e5.py").read_text(encoding="utf8")
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    entry = tree.body[-1]
    if (
        not isinstance(entry, ast.If)
        or ast.unparse(entry.test) != "__name__ == '__main__'"
    ):
        raise ValueError("Trainer must end in a guarded entry point")
    (assignment,) = [
        stmt
        for stmt in tree.body
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == "HASHES"
    ]
    lines = lines[: entry.lineno - 1]
    lines[assignment.lineno - 1 : assignment.end_lineno] = [
        "HASHES = " + json.dumps(hashes, indent=4) + "\n"
    ]
    generated = "".join(lines) + EVAL_SOURCE
    compile(generated, "experiment.py", "exec")
    return generated


def main():
    report = read(ROOT / "results/law_split.json")
    sources = {
        SPLIT / name: report["sha256"][name]
        for name in ("input/learn.json", "input/dev.json", "blind/questions.json")
    }
    sources[RUN / "input/passages.json"] = report["passages_sha256"]
    data = RUN / "strict_input"
    job = RUN / "strict_run"
    data.mkdir(exist_ok=True)
    job.mkdir(exist_ok=True)
    hashes = {f.name: sha for f, sha in sources.items()}
    if {f.name for f in data.iterdir()} - {*hashes, "dataset-metadata.json"}:
        raise ValueError("Unexpected file in private dataset staging directory")
    if {f.name for f in job.iterdir()} - {"experiment.py", "kernel-metadata.json"}:
        raise ValueError("Unexpected file in kernel directory")
    for path, checksum in sources.items():
        target = data / path.name
        shutil.copyfile(path, target)
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                raise ValueError(f"Changed input: {path.name}")
    dataset = {
        "id": DATASET,
        "title": "ViLaw Grouped Laws",
        "licenses": [{"name": "other"}],
    }
    metadata = {
        "id": KERNEL,
        "title": "ViLaw Unseen Laws",
        "code_file": "experiment.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [DATASET],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (data / "dataset-metadata.json").write_text(json.dumps(dataset), encoding="utf8")
    (job / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf8")
    (job / "experiment.py").write_text(make_source(hashes), encoding="utf8")
    print("Verified", hashes)


if __name__ == "__main__":
    main()
