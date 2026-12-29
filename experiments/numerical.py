"""Bounded CE diagnostic; the sole treatment is the prompt-to-backbone gradient."""

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
import time
import tomllib

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from data.synthetic import read
from data.tokenize import batch, encode, PAD
from evaluation.numerical import assess
from evaluation.arithmetic import generate
from experiments.arithmetic import reversed_pair
from minibasil.runtime import amp, check_data, digest, hardware, save_json, seed_all
from training.train import load_model
from training.numerical import NumericalHead, Scaling, inputs
from training.objectives import objective

ARMS = ("control", "joint")


def plan(rows: list[dict], seed: int, c: dict) -> list[list[dict]]:
    rng = random.Random(seed)
    choices = [(r, reversed_pair(r)) for r in rows]
    return [
        [rng.choice(rng.choice(choices)) for _ in range(c["batch"])]
        for _ in range(c["steps"])
    ]


def losses(model, head, scale, tok, rows, c, joint):
    device = next(model.parameters()).device.type
    pairs = [encode(tok, r, 8, "sft") for r in rows]
    if any(len(ids) != 24 or start != 16 for ids, start in pairs):
        raise ValueError("unaligned budget")
    ids, valid = batch(pairs, model.cfg.context, device)
    labels = torch.tensor(
        [int(r["answer"]) for r in rows], device=device, dtype=torch.float
    )
    with amp(device, "bf16" if device == "cuda" else "fp32"):
        per, _ = objective(
            model, ids, valid, 4, c["self_cond"], ignore_pad=True, denoising_loss="ce"
        )
        ce = per.sum() / (valid & ids.ne(PAD)).sum()
        z = head(model, *inputs(tok, rows, device), joint=joint)
    return ce, F.mse_loss(z, scale.normalize(labels)), scale.restore(z)


def update(model, head, opt, ce, mse, weight: float) -> dict:
    opt.zero_grad(set_to_none=True)
    ce.backward()
    # Measure interaction on the shared token embedding before clipping.
    before = model.embedding.weight.grad.detach().clone()
    (weight * mse).backward()
    diff = model.embedding.weight.grad - before
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return dict(
        ce=float(ce.detach()),
        mse=float(mse.detach()),
        weighted_mse=float(weight * mse.detach()),
        grad_norm=float(norm),
        ce_embedding_norm=float(before.norm()),
        aux_embedding_norm=float(diff.norm()),
        cosine=float(F.cosine_similarity(before.flatten(), diff.flatten(), dim=0))
        if diff.count_nonzero()
        else None,
    )


@torch.no_grad()
def monitor(model, head, scale, tok, rows, c):
    model.eval()
    seed_all(800)
    ce, mse, pred = losses(model, head, scale, tok, rows, c, False)
    val = generate(model, tok, rows, 811, "bf16")
    return dict(
        ce=float(ce),
        mse=float(mse),
        reg_exact=mean(
            round(v) == int(r["answer"]) for r, v in zip(rows, pred.tolist())
        ),
        exact=val["exact"],
        digit=val["digit_accuracy"],
        sample=val["rows"][0],
    )


def fit(folder: Path, checkpoint: Path, arm: str, seed: int, train, val, tok, c):
    folder.mkdir(parents=True, exist_ok=False)
    seed_all(seed)
    model, state = load_model(checkpoint, "cuda")
    del state
    head = NumericalHead(model.cfg.width).cuda()
    scale = Scaling.from_train(train)
    batches = plan(train, seed, c)
    codes = [[r["question"] for r in rows] for rows in batches]
    meta = dict(
        arm=arm,
        seed=seed,
        model=asdict(model.cfg),
        scaling=asdict(scale),
        model_params=model.cfg.parameters(),
        head_params=sum(p.numel() for p in head.parameters()),
        initial_head=hashlib.sha256(
            b"".join(p.detach().cpu().numpy().tobytes() for p in head.parameters())
        ).hexdigest(),
        schedule=hashlib.sha256(json.dumps(codes).encode()).hexdigest(),
        settings=c,
    )
    opt = torch.optim.AdamW(
        [*model.parameters(), *head.parameters()],
        lr=c["lr"],
        betas=(0.9, 0.95),
        weight_decay=0.1,
        foreach=False,
    )
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    history = []
    for step, rows in enumerate(batches, 1):
        seed_all(seed * 1000 + step)
        model.train()
        ce, mse, _ = losses(model, head, scale, tok, rows, c, arm == "joint")
        record = dict(
            step=step,
            tokens=step * c["batch"] * 24,
            **update(model, head, opt, ce, mse, c["weight"]),
        )
        if step % 25 == 0:
            record["validation"] = monitor(model, head, scale, tok, val, c)
            print(
                seed,
                arm,
                step,
                "CE/MSE",
                round(record["ce"], 4),
                round(record["mse"], 4),
                "val EM/reg",
                record["validation"]["exact"],
                record["validation"]["reg_exact"],
                flush=True,
            )
        history.append(record)
        with (folder / "steps.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")
    meta.update(
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        seconds=time.perf_counter() - start,
        tokens=history[-1]["tokens"],
    )
    save_json(folder / "fit.json", meta)
    torch.save(
        dict(**meta, weights=model.state_dict(), probe=head.state_dict()),
        folder / "model.pt",
    )
    return meta, history


def verify_pair(pair):
    (a, left), (b, right) = pair
    for k in (
        "initial_head",
        "schedule",
        "model",
        "settings",
        "seed",
        "scaling",
        "tokens",
    ):
        if a[k] != b[k]:
            raise RuntimeError(f"unpaired {k}")
    if a["tokens"] != 19200 or any(left[0][k] != right[0][k] for k in ("ce", "mse")):
        raise RuntimeError("budget or initial loss mismatch")
    if any(r["aux_embedding_norm"] for r in left) or not any(
        r["aux_embedding_norm"] for r in right
    ):
        raise RuntimeError("failed gradient isolation")


def compare(folder: Path, data: Path, tok: Tokenizer):
    model, state = load_model(folder / "model.pt", "cuda")
    head = NumericalHead(model.cfg.width).cuda()
    head.load_state_dict(state["probe"])
    scale = Scaling(**state["scaling"])
    report = {}
    for part in ("train", "validation", "test"):
        scores = assess(model, head, scale, tok, read(data, part), part == "test")
        report[part] = scores
        print(
            folder.name,
            part,
            "EM/digit/reg",
            scores["exact"],
            scores["digit_accuracy"],
            scores["reg_exact"],
            flush=True,
        )
    save_json(folder / "metrics.json", report)


def run(root: Path, data: Path, checkpoint: Path, evaluate_only: bool):
    c = tomllib.loads(Path("configs/numerical.toml").read_text())
    if (len(set(c["seeds"])), len(c["seeds"]), c["batch"], c["steps"]) != (
        2,
        2,
        8,
        100,
    ):
        raise ValueError("requires exactly two 19,200-token runs per condition")
    if (
        digest(checkpoint) != c["checkpoint_sha256"]
        or check_data(data, "train", "validation", "test") != c["data_sha256"]
    ):
        raise ValueError("source changed")
    torch.set_num_threads(2)
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    if not evaluate_only:
        root.mkdir(exist_ok=False, parents=True)
        save_json(root / "protocol.json", dict(settings=c, hardware=hardware()))
        for seed in c["seeds"]:
            pair = []
            for arm in ARMS:
                pair.append(
                    fit(
                        root / f"{seed}-{arm}",
                        checkpoint,
                        arm,
                        seed,
                        read(data, "train"),
                        read(data, "validation"),
                        tok,
                        c,
                    )
                )
                gc.collect()
                torch.cuda.empty_cache()
            verify_pair(pair)
    if json.loads((root / "protocol.json").read_text())["settings"] != c:
        raise ValueError("protocol mismatch")
    for seed in c["seeds"]:
        for arm in ARMS:
            folder = root / f"{seed}-{arm}"
            if not (folder / "metrics.json").exists():
                compare(folder, data, tok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/numerical"))
    parser.add_argument(
        "--data", type=Path, default=Path("runs/arithmetic/data/single")
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("runs/pilot-1m/sft/tokens-1000000.pt")
    )
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    run(args.out, args.data, args.checkpoint, args.evaluate_only)
