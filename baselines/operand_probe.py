"""Numerical positive controls, NOT generative accuracy.

Learn separate contributions for each operand slot by regression. Neither the
input features nor the prediction code uses operand values or an addition rule.
The readout itself imposes a linear, slot-separable bias on categorical features.
"""

import argparse
from pathlib import Path
import json

import torch
from torch.nn.functional import one_hot
from tokenizers import Tokenizer

from data.synthetic import read
from data.tokenize import prompt
from experiments.arithmetic import reversed_pair
from minibasil.config import config
from minibasil.modeling.network import Transformer
from minibasil.runtime import check_data, seed_all, save_json, digest
from training.train import load_model


@torch.no_grad()
def features(
    rows: list[dict], tok: Tokenizer, model: Transformer | None
) -> torch.Tensor:
    """Extract prompt-only features; the label is not available to the encoder."""
    digits = [tok.token_to_id(str(i)) for i in range(10)]
    values = []
    for r in rows:
        ids = prompt(tok, r, 8, False)
        slots = [i for i, v in enumerate(ids) if v in digits]
        if len(slots) != 2:
            raise ValueError("two single-digit operands required")
        if model is None:
            h = one_hot(torch.tensor([digits.index(ids[i]) for i in slots]), 10)
        else:
            # Common random numbers suppress state noise across questions. No reply tokens.
            seed_all(901)
            x = torch.tensor([ids])
            pos = torch.arange(len(ids)) // model.cfg.block
            out = model(
                x,
                loops=4,
                tail=len(ids),
                mask=pos[:, None] >= pos,
                sigma=torch.zeros_like(x, dtype=torch.float),
                latent_only=True,
            )
            h = out.latent[0, slots]
        values.append(h.flatten().double())
    return torch.stack(values)


def fit(x: torch.Tensor, y: torch.Tensor):
    # Minimum-norm centered least squares, handling redundant dummy columns.
    center = x.mean(0)
    w = torch.linalg.lstsq(x - center, y - y.mean(), driver="gelsd").solution
    return w, y.mean() - center @ w


def score(rows, x, w, b):
    raw = x @ w + b
    preds = [
        dict(
            id=r["id"],
            question=r["question"],
            answer=r["answer"],
            estimate=float(p),
            prediction=str(round(float(p))),
        )
        for p, r in zip(raw, rows)
    ]
    return dict(
        exact=sum(r["prediction"] == r["answer"] for r in preds) / len(rows), rows=preds
    )


def run(root: Path, pilot: Path):
    torch.set_num_threads(2)
    path = root / "data/single"
    fingerprint = check_data(path, "train", "validation", "test")
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    train = read(path, "train")
    train = train + [reversed_pair(r) for r in train]
    parts = {
        "train": train,
        "validation": read(path, "validation"),
        "test": read(path, "test"),
    }
    y = torch.tensor([float(r["answer"]) for r in train], dtype=torch.float64)
    results = {}
    ckpt = pilot / "sft/tokens-1000000.pt"
    if digest(ckpt) != json.loads((root / "source.json").read_text())["checkpoint"]:
        raise ValueError("checkpoint mismatch")
    for arm in ("categorical", "random", "pilot"):
        seed_all(101)
        if arm == "categorical":
            model = None
        elif arm == "random":
            model = Transformer(config("configs/mini.toml")[0]).eval()
        else:
            model, _ = load_model(ckpt, "cpu")
        x = features(train, tok, model)
        w, b = fit(x, y)
        result = {
            "parameters": len(w) + 1,
            "rank": int(torch.linalg.matrix_rank(x - x.mean(0))),
        }
        # Out-of-fold predictions on training combinations; hold both orders out together.
        hits = 0
        n = len(train) // 2
        for i in range(n):
            keep = torch.arange(2 * n) % n != i
            coef, intercept = fit(x[keep], y[keep])
            hits += int(round(float(x[i] @ coef + intercept)) == y[i].item())
        result["leave_pair_out"] = hits / n
        for split, rows in parts.items():
            result[split] = score(rows, features(rows, tok, model), w, b)
        results[arm] = result
        print(
            arm,
            "leave-pair-out",
            hits,
            n,
            "validation",
            result["validation"]["exact"],
            "test",
            result["test"]["exact"],
            flush=True,
        )
    save_json(root / "readouts.json", dict(data=fingerprint, controls=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/arithmetic"))
    p.add_argument("--pilot", type=Path, default=Path("runs/pilot-1m"))
    args = p.parse_args()
    run(args.root, args.pilot)
