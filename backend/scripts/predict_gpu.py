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
import torch, random, math, hashlib, json, time, shutil
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/benchmark")
OUT.mkdir(exist_ok=True, parents=True)
MODEL = "intfloat/multilingual-e5-small"
REV = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
HASHES = {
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


@torch.inference_mode()
def main():
    docs = load("passages.json")
    questions = load("questions.json")
    assert len(docs) == 61425 and len(questions) == 764
    print(torch.cuda.get_device_name(), flush=True)
    prior = list(INPUT.rglob("vilaw_e5/best.json"))
    assert len(prior) == 1, prior
    adapter = prior[0].parent / json.loads(prior[0].read_text())
    assert (
        digest(adapter / "adapter_model.safetensors")
        == "d2e033fc992a4afe2582dab9c4ad8b6a82cea58380d0773eeec1128bcea3bbd7"
    )
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = (
        AutoModel.from_pretrained(MODEL, revision=REV, use_safetensors=True)
        .cuda()
        .eval()
    )
    rows = [{"id": k} for k, _ in questions]
    ids = list(docs)
    texts = ["passage: " + docs[d][:3000] for d in ids]
    for method in ["base", "tuned"]:
        if method == "tuned":
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload().eval()
        blocks = []
        for i in range(0, len(ids), 4096):
            blocks.append(encode(model, tok, texts[i : i + 4096], 160))
            print(method, i, flush=True)
        matrix = torch.cat(blocks)
        torch.cuda.synchronize()
        for row, (_, q) in zip(rows, questions):
            t = time.perf_counter()
            query = embed(model, tok, ["query: " + q], 64)
            ranks = (query @ matrix.T).topk(10).indices[0].tolist()
            row[method] = [ids[i] for i in ranks]
            row[method + "_ms"] = 1000 * (time.perf_counter() - t)
        write_json(OUT / "dense.json", rows)
        del matrix, blocks
    del model
    torch.cuda.empty_cache()
    name = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    rev = "1427fd652930e4ba29e8149678df786c240d8825"
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    cross = (
        AutoModelForSequenceClassification.from_pretrained(
            name, revision=rev, use_safetensors=True
        )
        .cuda()
        .eval()
    )

    def rerank(q, hits):
        inputs = tok(
            [q[:400]] * 10,
            [docs[d][:4000] for d in hits],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            scores = cross(**inputs).logits.flatten()
        assert scores.numel() == 10 and torch.isfinite(scores).all()
        return [hits[i] for i in scores.argsort(descending=True).tolist()]

    rerank(questions[0][1], rows[0]["tuned"])
    for i, (row, (_, q)) in enumerate(zip(rows, questions)):
        t = time.perf_counter()
        row["rerank"] = rerank(q, row["tuned"])
        row["rerank_ms"] = row["tuned_ms"] + 1000 * (time.perf_counter() - t)
        if (i + 1) % 100 == 0:
            write_json(OUT / "partial.json", rows[: i + 1])
            print("rerank", i + 1, flush=True)
    write_json(OUT / "predictions.json", rows)
    print("COMPLETE", len(rows), flush=True)


if __name__ == "__main__":
    main()
