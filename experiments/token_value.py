"""Budgeted paired experiment. The original training and inference modules stay intact."""

import argparse
from collections import Counter
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
from statistics import median
import time
import tomllib

import torch
from tokenizers import Tokenizer

from data.token_value import balanced, partition
from data.tokenize import PAD, batch, encode
from evaluation.token_value import assess, baselines, score_model
from minibasil.runtime import amp, digest, hardware, save_json, seed_all
from training.objectives import objective
from training.token_value import DecimalScore, start_logits
from training.train import load_model

ARMS = ("ce", "token")


def norm(grads):
    return torch.linalg.vector_norm(
        torch.stack(torch._foreach_norm([g for g in grads if g is not None]))
    )


def gradients(model, score, tok, rows, seed: int, aux: bool):
    """Measure unclipped component norms without an extra backward pass."""
    seed_all(seed)
    model.zero_grad(set_to_none=True)
    x, valid = batch([encode(tok, r, 8, "sft") for r in rows], 256, "cuda")
    if x.size(1) != 24:
        raise ValueError("unexpected row length")
    with amp("cuda", "bf16"):
        per, _ = objective(
            model, x, valid, 4, 0.9, ignore_pad=True, denoising_loss="ce"
        )
        ce = per.sum() / (valid & x.ne(PAD)).sum()
    ce.backward()
    params = list(model.parameters())
    ce_norm = norm([p.grad for p in params])
    # Re-seed a separate stream: no CE noise, clean targets or feedback reused.
    seed_all(seed + 10000000)
    with torch.set_grad_enabled(aux), amp("cuda", "bf16"):
        logits = start_logits(model, tok, [r["question"] for r in rows])
    labels = torch.tensor([int(r["answer"]) for r in rows], device="cuda")
    loss, crps, invalid = score(logits, labels)
    grads = torch.autograd.grad(loss, params, allow_unused=True) if aux else None
    stats = dict(
        ce=float(ce.detach()),
        numerical=float(loss.detach()),
        crps=float(crps.detach()),
        validity_nll=float(invalid.detach()),
        ce_norm=float(ce_norm),
        aux_norm=float(norm(grads)) if aux else None,
    )
    return stats, grads


def calibrate(model, score, tok, train, fold, c):
    # No updates or validation labels. Quantile rule and target ratio fixed before training.
    records = []
    for i, rows in enumerate(
        balanced(train, fold + 900, c["calibration_batches"], c["batch"])
    ):
        record, g = gradients(model, score, tok, rows, 800000 + fold * 100 + i, True)
        records.append(record)
        del g
    model.zero_grad(set_to_none=True)
    weight = c["gradient_ratio"] * median(r["ce_norm"] / r["aux_norm"] for r in records)
    clip = float(torch.quantile(torch.tensor([r["ce_norm"] for r in records]), 0.9))
    return dict(weight=weight, clip=clip, batches=records)


def train_one(folder, model, score, tok, draws, seed, arm, cal, c):
    folder.mkdir(exist_ok=False)
    joint = arm == "token"
    weight = cal["weight"] if joint else 0.0
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=c["lr"],
        betas=(0.9, 0.95),
        weight_decay=0.1,
        foreach=False,
    )
    model.train()
    torch.cuda.reset_peak_memory_stats()
    history = []
    start = time.perf_counter()
    with (folder / "steps.jsonl").open("x", encoding="utf8") as log:
        for step, rows in enumerate(draws, 1):
            rec, g = gradients(model, score, tok, rows, seed * 1000 + step, joint)
            if joint:
                for p, grad in zip(model.parameters(), g):
                    if grad is not None:
                        if p.grad is None:
                            p.grad = weight * grad
                        else:
                            p.grad.add_(grad, alpha=weight)
                del g
            pre = float(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cal["clip"], error_if_nonfinite=True
                )
            )
            opt.step()
            rec.update(
                step=step,
                tokens=step * c["batch"] * 24,
                preclip=pre,
                clipped=pre > cal["clip"],
                weighted=weight * rec["numerical"],
                ratio=weight * rec["aux_norm"] / rec["ce_norm"] if joint else 0.0,
            )
            log.write(json.dumps(rec, allow_nan=False) + "\n")
            history.append(rec)
            if step % 19 == 0:
                log.flush()
                print(
                    folder,
                    step,
                    "CE / numerical / preclip",
                    *[round(rec[k], 4) for k in ("ce", "numerical", "preclip")],
                    flush=True,
                )
    meta = dict(
        arm=arm,
        seed=seed,
        model=asdict(model.cfg),
        checkpoint=c["checkpoint"],
        weight=weight,
        clip=cal["clip"],
        tokens=history[-1]["tokens"],
        seconds=time.perf_counter() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        schedule=hashlib.sha256(
            json.dumps([[r["question"] for r in b] for b in draws]).encode()
        ).hexdigest(),
        sums=Counter(r["answer"] for b in draws for r in b),
    )
    torch.save(dict(**meta, weights=model.state_dict()), folder / "model.pt")
    save_json(folder / "fit.json", meta)
    return history[0]


def run(root: Path, checkpoint: Path, tokenizer: Path, evaluate_only: bool):
    c = tomllib.loads(Path("configs/token_value.toml").read_text())
    if digest(checkpoint) != c["checkpoint"] or digest(tokenizer) != c["tokenizer"]:
        raise ValueError("source mismatch")
    if len(set(c["folds"])) != len(c["folds"]) or len(set(c["seeds"])) != len(
        c["seeds"]
    ):
        raise ValueError("duplicate seed")
    if (
        c["steps"] * c["batch"] % 19
        or len(c["folds"]) * len(c["seeds"]) * 2 * c["steps"] * c["batch"] * 24 > 76800
    ):
        raise ValueError("use complete sum cycles within the short diagnostic budget")
    torch.set_num_threads(2)
    tok = Tokenizer.from_file(str(tokenizer))
    score = DecimalScore(
        [tok.token_to_id(str(i)) for i in range(10)], 2, c["validity_weight"]
    ).cuda()
    groups = {f: partition(f) for f in c["folds"]}
    used = {r["id"] for r in partition(73)["test"]}
    for group in groups.values():
        test = {r["id"] for r in group["test"]}
        if used & test:
            raise ValueError("test combinations reused")
        used.update(test)
    if not evaluate_only:
        root.mkdir(parents=True, exist_ok=False)
        save_json(root / "protocol.json", dict(settings=c, hardware=hardware()))
        for fold, group in groups.items():
            path = root / str(fold)
            save_json(path / "data.json", group)
            model, state = load_model(checkpoint, "cuda")
            del state
            cal = calibrate(model.train(), score, tok, group["train"], fold, c)
            del model
            save_json(path / "calibration.json", cal)
            print(
                "training only calibration",
                fold,
                cal["weight"],
                cal["clip"],
                flush=True,
            )
            for seed in c["seeds"]:
                draws = balanced(group["train"], seed, c["steps"], c["batch"])
                initial = []
                for arm in ARMS:
                    model, state = load_model(checkpoint, "cuda")
                    del state
                    initial.append(
                        train_one(
                            path / f"{seed}-{arm}",
                            model,
                            score,
                            tok,
                            draws,
                            seed,
                            arm,
                            cal,
                            c,
                        )
                    )
                    del model
                    gc.collect()
                for key in ("ce", "numerical", "ce_norm"):
                    if initial[0][key] != initial[1][key]:
                        raise ValueError("first-step pairing failed")
    if json.loads((root / "protocol.json").read_text())["settings"] != c:
        raise ValueError("settings mismatch")
    for fold, group in groups.items():
        path = root / str(fold)
        if json.loads((path / "data.json").read_text()) != group:
            raise ValueError("split mismatch")
        controls = baselines(group["train"])
        save_json(
            path / "baselines.json",
            {
                k: dict(answer=v, **assess(tok, group["test"], answer=v))
                for k, v in controls.items()
            },
        )
        for seed in c["seeds"]:
            for arm in ARMS:
                folder = path / f"{seed}-{arm}"
                if (folder / "metrics.json").exists():
                    continue
                model, state = load_model(folder / "model.pt", "cuda")
                scores = score_model(model, tok, group)
                save_json(folder / "metrics.json", scores)
                print(
                    folder,
                    "train/val/test EM",
                    *[r["exact"] for r in scores.values()],
                    "digit",
                    scores["test"]["digit_accuracy"],
                    flush=True,
                )
                del model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/token-value"))
    p.add_argument(
        "--checkpoint", type=Path, default=Path("runs/pilot-1m/sft/tokens-1000000.pt")
    )
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("runs/arithmetic/data/single/tokenizer.json"),
    )
    p.add_argument("--evaluate-only", action="store_true")
    args = p.parse_args()
    run(args.out, args.checkpoint, args.tokenizer, args.evaluate_only)
