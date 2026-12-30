"""Offline V3 demo. Keep the production E5-base index separate."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_pipeline/data"
V3 = ROOT / ".models/v3"
ADAPTER = V3 / "vilaw_e5/adapter-273"
E5 = "intfloat/multilingual-e5-small"
REV = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
CROSS = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
CROSS_REV = "1427fd652930e4ba29e8149678df786c240d8825"
INDEX = V3 / "local-384.npz"


def read(p):
    return json.loads(p.read_bytes())


def corpus():
    docs = read(DATA / "articles.json")
    for path in ["supplement/179942.json", "expanded/215832.json", "expanded/218107.json"]:
        docs.update(read(DATA / path)["articles"])
    return {k: v for k, v in docs.items() if len(v.strip().splitlines()) > 3}


def encoder():
    opts = {"revision": REV, "local_files_only": True}
    tok = AutoTokenizer.from_pretrained(E5, **opts)
    base = AutoModel.from_pretrained(E5, use_safetensors=True, **opts)
    model = (
        PeftModel.from_pretrained(base, ADAPTER, local_files_only=True)
        .merge_and_unload()
        .eval()
    )
    return tok, model


@torch.inference_mode()
def embed(tok, model, texts, length):
    inputs = tok(
        texts, truncation=True, padding=True, max_length=length, return_tensors="pt"
    )
    mask = inputs.attention_mask.unsqueeze(-1)
    states = model(**inputs).last_hidden_state
    return torch.nn.functional.normalize(
        (states * mask).sum(1) / mask.sum(1), dim=1
    ).numpy()


def identity(docs):
    weight = (ADAPTER / "adapter_model.safetensors").read_bytes()
    if (
        hashlib.sha256(weight).hexdigest()
        != {
            k.replace(chr(92), "/"): v
            for k, v in read(ROOT / "results/checkpoint-v3.json")["verified"].items()
        }["adapter-273/adapter_model.safetensors"]
    ):
        raise ValueError("Adapter changed")
    return hashlib.sha256(
        weight + REV.encode() + json.dumps(docs, ensure_ascii=False).encode()
    ).hexdigest()


def build():
    docs = corpus()
    digest = identity(docs)
    tok, model = encoder()
    texts = ["passage: " + t[:3000] for t in docs.values()]
    batches = []
    for i in range(0, len(texts), 16):
        batches.append(embed(tok, model, texts[i : i + 16], 160))
        if i % 320 == 0:
            print(i, len(texts), flush=True)
    tmp = INDEX.with_suffix(".tmp.npz")
    np.savez(tmp, keys=list(docs), vectors=np.vstack(batches), digest=digest)
    tmp.replace(INDEX)


@torch.inference_mode()
def rank_many(queries, *, dense_only=False):
    docs = corpus()
    with np.load(INDEX, allow_pickle=False) as data:
        if str(data["digest"]) != identity(docs) or data["keys"].tolist() != list(docs):
            raise ValueError("Rebuild index")
        tok, model = encoder()
        vectors, keys = data["vectors"], data["keys"]
        first = []
        for q in queries:
            scores = vectors @ embed(tok, model, ["query: " + q], 64)[0]
            first.append(keys[np.argsort(-scores)[:10]].tolist())
        del tok, model
    if dense_only:
        return [(ids, None) for ids in first]
    opts = {"revision": CROSS_REV, "local_files_only": True}
    tok = AutoTokenizer.from_pretrained(CROSS, **opts)
    model = AutoModelForSequenceClassification.from_pretrained(
        CROSS, use_safetensors=True, **opts
    ).eval()
    pairs = []
    for q, ids in zip(queries, first, strict=True):
        inputs = tok(
            [q[:400]] * len(ids),
            [docs[k][:4000] for k in ids],
            padding=True,
            max_length=256,
            truncation=True,
            return_tensors="pt",
        )
        ranking = model(**inputs).logits.flatten().argsort(descending=True).tolist()
        pairs.append((ids, [ids[i] for i in ranking]))
    return pairs


def search(q, *, dense_only=False):
    docs = corpus()
    first, ranked = rank_many([q], dense_only=dense_only)[0]
    if dense_only:
        ranked = first
    return [(key, docs[key].splitlines()[2]) for key in ranked]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--build", action="store_true")
    choice.add_argument("--query")
    parser.add_argument("--dense-only", action="store_true", help="Skip Cross-Encoder")
    args = parser.parse_args()
    if args.build and args.dense_only:
        parser.error("--dense-only requires --query")
    torch.set_num_threads(3)
    if args.build:
        build()
    else:
        for key, title in search(args.query, dense_only=args.dense_only)[:5]:
            print(key, title)
