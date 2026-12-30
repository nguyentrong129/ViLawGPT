"""Validate local LoRA outputs and simulate interruption on disposable copies."""

import ast
import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]


def recovery_functions(script):
    # Import only the offline checkpoint helpers. The Kaggle entrypoint installs packages.
    ns = {"torch": torch, "os": os, "hashlib": hashlib, "json": json}
    tree = ast.parse(Path(__file__).with_name(script).read_text(encoding="utf8"))
    names = {"digest", "write_json", "recover", "checkpoint"}
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), script, "exec"), ns)  # noqa: S102
    return ns


def verify(folder, trainer):
    helpers = recovery_functions(trainer)
    digest = helpers["digest"]
    history = json.loads((folder / "history.json").read_bytes())
    best = max(history["epochs"], key=lambda r: r["dev_mrr5"])
    selected = json.loads((folder / "best.json").read_bytes())
    assert selected == f"adapter-{best['step']}"
    link = folder / selected / "adapter_model.safetensors"
    weights = load_file(str(link))
    assert weights and all(torch.isfinite(w).all() for w in weights.values())
    files = sorted(folder.glob("step-*.pt"))
    assert len(files) >= 3
    steps = []
    for p in files:
        assert digest(p) == json.loads(p.with_suffix(".sha256").read_bytes())
        state = torch.load(p, map_location="cpu", weights_only=True)
        assert state["optimizer"]["state"] and state["scheduler"] and state["scaler"]
        assert state["cpu"].numel() and state["gpu"].numel()
        assert state["step"] == int(p.stem.split("-")[1])
        if steps:
            assert key == state["key"]
        key = state["key"]
        steps.append(state["step"])
        assert weights.keys() == state["weights"].keys()
        if state["step"] == best["step"]:
            assert all(torch.equal(w, state["weights"][k]) for k, w in weights.items())
    final = helpers["recover"](folder, key)
    assert final["step"] == steps[-1] == history["epochs"][-1]["step"]
    assert final["history"] == history["epochs"]
    assert final["best"] == best["dev_mrr5"]
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        for p in files[-2:]:
            helpers["checkpoint"](
                temp, torch.load(p, map_location="cpu", weights_only=True)
            )
        (temp / files[-1].name).write_bytes(b"partial")
        assert helpers["recover"](temp, key)["step"] == steps[-2]
        try:
            helpers["recover"](temp, "wrong configuration")
        except ValueError:
            pass
        else:
            raise ValueError("Invalid configuration accepted")
    return {
        "best": selected,
        "epochs": history["epochs"],
        "base": history["base"],
        "steps": steps,
        "fallback": steps[-2],
        "adapter_sha256": digest(link),
        "parameters": sum(w.numel() for w in weights.values()),
        "matches_saved_step": best["step"] in steps,
        "checksums": {p.name: digest(p) for p in files},
    }


def main():
    models = ROOT / ".models"
    report = {
        name: verify(models / name, script)
        for name, script in [
            ("vilaw_e5", "train_e5.py"),
            ("reranker", "train_reranker.py"),
        ]
    }
    for name, row in report.items():
        print(name, row["best"], row["steps"], row["adapter_sha256"])
    target = ROOT / "results/checkpoints.json"
    if target.exists() and json.loads(target.read_bytes()) != report:
        raise ValueError("Unexpected changes to previously verified models")
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
