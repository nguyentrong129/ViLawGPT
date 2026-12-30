"""Kaggle GPU. Keep the input and output private."""

import os, sys, subprocess

os.environ.update(
    TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0", HF_HUB_DISABLE_XET="1"
)
subprocess.check_call(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "transformers==4.57.3",
        "peft==0.18.0",
        "accelerate==1.12.0",
        "sentencepiece",
    ]
)
import torch, hashlib, json, time
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, AutoModel

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/final")
OUT.mkdir(exist_ok=True, parents=True)
MODEL = "intfloat/multilingual-e5-small"
REV = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
HASHES = {
    "bm.json": "8e941f15e35e26eb53664658135fec8218848227c3670b102542734cef888685",
    "questions.json": "af084bc12032f490570d3ece42d94ba1eec46cca1ec2788ce64fe0fbd51548e5",
    "learn.json": "4d161145fc5a1661a802fad558f227174c0f2aa4e476c87a44c918c4423d7696",
    "dev.json": "a7acfda889d567cd63537fa936c7c83f3fc027a0c7e06ff6a9fba9c81fb8100a",
    "passages.json": "6f2b8e9e936bfcc59a4f3a4a96746b5a6e9553059782a29a241b7f6a72138c8e",
}


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(name):
    paths = list(INPUT.rglob(name))
    assert len(paths) == 1 and digest(paths[0]) == HASHES[name], paths
    return json.loads(paths[0].read_bytes())


def write_json(p, x):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False), encoding="utf8")
    tmp.replace(p)


def embed(model, tok, texts, length):
    batch = tok(
        texts, max_length=length, truncation=True, padding=True, return_tensors="pt"
    ).to("cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        states = model(**batch).last_hidden_state
    mask = batch.attention_mask.unsqueeze(-1)
    return F.normalize((states.float() * mask).sum(1) / mask.sum(1), dim=1)


@torch.inference_mode()
def encode(model, tok, texts, length):
    model.eval()
    return torch.cat(
        [embed(model, tok, texts[i : i + 96], length) for i in range(0, len(texts), 96)]
    )


from transformers import AutoModelForSequenceClassification
from peft import PeftModel


def fuse(left, right):
    scores = {}
    for ranking in (left, right):
        for i, key in enumerate(ranking[:30], 1):
            scores[key] = scores.get(key, 0) + 1 / (60 + i)
    return sorted(scores, key=scores.get, reverse=True)[:30]


def focus(q, text):
    import re

    terms = set(re.findall(r"\w+", q.casefold()))
    title, _, body = text.partition("\n")
    parts = [
        p.strip() for p in re.split(r"\n+|(?<=\.)\s+(?=\d{1,2}\.\s)", body) if p.strip()
    ]
    if len(parts) < 2:
        return text[:4000]
    ranked = sorted(
        parts,
        key=lambda p: len(terms.intersection(re.findall(r"\w+", p.casefold()))),
        reverse=True,
    )
    return (title + "\n" + "\n".join(ranked))[:4000]


def adapter(name):
    found = list(INPUT.rglob(name + "/best.json"))
    assert len(found) == 1, found
    return found[0].parent / json.loads(found[0].read_text())


@torch.inference_mode()
def main():
    docs = load("passages.json")
    bm = load("bm.json")
    queries = [(i, q) for i, q, _ in load("dev.json")] + load("questions.json")
    assert len(docs) == 61425 and len(queries) == len(bm) == 1004
    print(torch.cuda.get_device_name(), flush=True)
    ids = list(docs)
    e = adapter("vilaw_e5")
    assert (
        digest(e / "adapter_model.safetensors")
        == "d2e033fc992a4afe2582dab9c4ad8b6a82cea58380d0773eeec1128bcea3bbd7"
    )
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    base = AutoModel.from_pretrained(MODEL, revision=REV, use_safetensors=True).cuda()
    dense = PeftModel.from_pretrained(base, e).merge_and_unload().eval()
    blocks = []
    for i in range(0, len(ids), 4096):
        blocks.append(
            encode(
                dense,
                tok,
                ["passage: " + docs[k][:3000] for k in ids[i : i + 4096]],
                160,
            )
        )
        print("dense", i, flush=True)
    matrix = torch.cat(blocks)
    torch.cuda.synchronize()
    rows = []
    for qid, q in queries:
        t = time.perf_counter()
        vector = embed(dense, tok, ["query: " + q], 64)
        hits = [ids[i] for i in (vector @ matrix.T).topk(30).indices[0].tolist()]
        ms = 1000 * (time.perf_counter() - t)
        hybrid = fuse(bm[qid], hits)
        rows.append(
            dict(
                id=qid,
                dense=hits,
                dense_ms=ms,
                hybrid=hybrid,
                hybrid_ms=1000 * (time.perf_counter() - t),
            )
        )
    del base, dense, blocks, matrix, tok
    torch.cuda.empty_cache()
    write_json(OUT / "dense.json", rows)
    cross_dir = adapter("reranker")
    assert digest(cross_dir / "adapter_model.safetensors") == "CROSS_HASH"

    def run(model, tokenizer, method):
        model.eval()

        def order(q, keys):
            texts = [
                focus(q, docs[d]) if method == "clause" else docs[d][:4000]
                for d in keys
            ]
            batch = tokenizer(
                [q[:400]] * len(keys),
                texts,
                truncation=True,
                max_length=256,
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                scores = model(**batch).logits.flatten()
            assert scores.numel() == 30 and torch.isfinite(scores).all()
            return [
                keys[i] for i in scores.argsort(descending=True, stable=True).tolist()
            ]

        order(queries[0][1], rows[0]["hybrid"])
        for i, ((qid, q), row) in enumerate(zip(queries, rows, strict=True)):
            t = time.perf_counter()
            row[method] = order(q, row["hybrid"])
            row[method + "_ms"] = row["hybrid_ms"] + 1000 * (time.perf_counter() - t)
            if i % 200 == 0:
                print(method, i, flush=True)
        write_json(OUT / "predictions.json", rows)

    def load_cross(name, revision):
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        model = AutoModelForSequenceClassification.from_pretrained(
            name, revision=revision, use_safetensors=True
        ).cuda()
        return tokenizer, model

    tok, cross = load_cross(
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "1427fd652930e4ba29e8149678df786c240d8825",
    )
    cross = PeftModel.from_pretrained(cross, cross_dir).merge_and_unload()
    run(cross, tok, "tuned")
    run(cross, tok, "clause")
    del cross, tok
    torch.cuda.empty_cache()
    try:
        tok, bge = load_cross(
            "BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
        )
        run(bge, tok, "bge")
    except (OSError, RuntimeError) as exc:
        write_json(OUT / "bge_failure.json", {"reason": type(exc).__name__})
    print("COMPLETE", len(rows), flush=True)


if __name__ == "__main__":
    main()
