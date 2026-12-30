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
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/reranker")
OUT.mkdir(exist_ok=True, parents=True)
MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REV = "1427fd652930e4ba29e8149678df786c240d8825"
HASHES = {
    "bm.json": "8e941f15e35e26eb53664658135fec8218848227c3670b102542734cef888685",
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


def checkpoint(folder, state):
    p = folder / f"step-{state['step']:06d}.pt"
    tmp = p.with_suffix(".part")
    with tmp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)
    write_json(p.with_suffix(".sha256"), digest(p))
    return p


def recover(folder, key):
    for p in sorted(folder.glob("step-*.pt"), reverse=True):
        try:
            if digest(p) != json.loads(p.with_suffix(".sha256").read_text()):
                continue
            state = torch.load(p, weights_only=True, map_location="cpu")
        except (OSError, ValueError, EOFError):
            continue
        if state["key"] != key:
            raise ValueError("Incompatible training configuration")
        return state
    if any(folder.glob("step-*")):
        raise RuntimeError("No intact checkpoint")
    return None


def train():
    assert torch.cuda.is_available()
    print(torch.cuda.get_device_name(), flush=True)
    torch.manual_seed(42)
    tr, dev, docs = map(load, ["learn.json", "dev.json", "passages.json"])
    assert len(tr) == 2168 and len(dev) == 240 and len(docs) == 61425
    bm = load("bm.json")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REV, use_safetensors=True
    ).cuda()

    def logits(queries, keys):
        x = tok(
            [q[:400] for q in queries],
            [docs[k][:4000] for k in keys],
            truncation=True,
            max_length=256,
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            return model(**x).logits.flatten().float()

    @torch.no_grad()
    def validate():
        model.eval()
        total = 0
        for qid, q, labels in dev:
            candidates = bm[qid][:10]
            scores = logits([q] * 10, candidates)
            assert torch.isfinite(scores).all()
            order = scores.argsort(descending=True).tolist()
            total += next(
                (1 / i for i, j in enumerate(order[:5], 1) if candidates[j] in labels),
                0,
            )
        return total / len(dev)

    bs, epochs = 12, 3
    per = math.ceil(len(tr) / bs)
    key = str((HASHES, REV, bs, epochs, 42, "pairwise-qv8-lr1e4-len256"))
    old = list(INPUT.rglob("reranker"))
    if old and not any(OUT.iterdir()):
        assert len(old) == 1 and list(old[0].glob("step-*.pt"))
        shutil.copytree(old[0], OUT, dirs_exist_ok=True)
    state = recover(OUT, key)
    if not state:
        baseline = validate()
        print("Base dev MRR@5", baseline, "pool", 10, flush=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["query", "value"]
        ),
    )
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=1.0, end_factor=0.1, total_iters=per * epochs
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    step, best, history, losses = 0, -1, [], []
    if state:
        set_peft_model_state_dict(model, state["weights"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        step, best, history, losses, baseline = [
            state[k] for k in ("step", "best", "history", "losses", "baseline")
        ]
        print("Recovered", step, flush=True)

    def save():
        checkpoint(
            OUT,
            dict(
                key=key,
                step=step,
                best=best,
                history=history,
                losses=losses,
                baseline=baseline,
                weights=get_peft_model_state_dict(model),
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(),
            ),
        )
        for stale in sorted(OUT.glob("step-*.pt"))[:-3]:
            stale.unlink()
            stale.with_suffix(".sha256").unlink(missing_ok=True)

    for epoch in range(step // per, epochs):
        order = list(tr)
        random.Random(42 + epoch).shuffle(order)
        model.train()
        for j in range(step % per, per):
            batch = order[j * bs : (j + 1) * bs]
            pos = [r[2][epoch % len(r[2])] for r in batch]
            opt.zero_grad(set_to_none=True)
            scores = logits([r[1] for r in batch] * 2, pos + [r[3] for r in batch])
            good, bad = scores.chunk(2)
            loss = F.softplus(bad - good).mean()
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            prev = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= prev:
                scheduler.step()
            step += 1
            losses.append(loss.item())
            if step == 1 or step % 20 == 0:
                print(step, loss.item(), flush=True)
                if j + 1 < per:
                    save()
        score = validate()
        history.append(
            dict(
                epoch=epoch + 1,
                step=step,
                dev_mrr5=score,
                mean_loss=sum(losses[-per:]) / per,
            )
        )
        print(history[-1], flush=True)
        if score > best:
            best = score
            folder = OUT / f"adapter-{step}"
            model.save_pretrained(folder, save_embedding_layers=False)
            write_json(OUT / "best.json", folder.name)
        write_json(
            OUT / "history.json",
            dict(base=baseline, pool=10, epochs=history, losses=losses),
        )
        save()
    print("TRAIN_COMPLETE", step, flush=True)


if __name__ == "__main__":
    train()
