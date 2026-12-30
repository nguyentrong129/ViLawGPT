"""Run on a machine with PyTorch and safetensors, never start the GPU job."""

import ast
import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file


def main():
    p = Path(".models/v3/vilaw_e5")
    ns = {"torch": torch, "os": os, "hashlib": hashlib, "json": json}
    for node in ast.parse(Path("backend/scripts/train_e5.py").read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name in [
            "digest",
            "write_json",
            "recover",
            "checkpoint",
        ]:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "train", "exec"), ns)  # noqa: S102 - local training definitions only
    s = torch.load(p / "step-000273.pt", map_location="cpu", weights_only=True)
    final = ns["recover"](p, s["key"])
    assert (
        final["step"] == 273
        and len(final["history"]) == 3
        and final["optimizer"]["state"]
    )
    t = load_file(str(p / "adapter-273/adapter_model.safetensors"))
    assert set(t) == set(s["weights"]) and all(
        torch.equal(v, s["weights"][k]) for k, v in t.items()
    )
    with tempfile.TemporaryDirectory() as folder:
        f = Path(folder)
        for i in [240, 260]:
            ns["checkpoint"](
                f,
                torch.load(
                    p / f"step-{i:06d}.pt", map_location="cpu", weights_only=True
                ),
            )
        (f / "step-000260.pt").write_bytes(b"partial")
        assert ns["recover"](f, s["key"])["step"] == 240
        try:
            ns["recover"](f, "different-config")
        except ValueError:
            pass
        else:
            raise AssertionError()
    report = {
        "last_step": final["step"],
        "tensors": len(t),
        "trainable_parameters": sum(x.numel() for x in t.values()),
        "fallback_step": 240,
        "verified": {
            str(f.relative_to(p)): ns["digest"](f) for f in p.rglob("*") if f.is_file()
        },
    }
    Path("results/checkpoint-v3.json").write_text(json.dumps(report, indent=2))
    print("verified", len(t), report["trainable_parameters"])


if __name__ == "__main__":
    main()
