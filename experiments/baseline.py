"""One-pass baseline screen with validation-only LR selection, no auxiliary training."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import gc
import json
from pathlib import Path
import time
import tomllib

import torch
from tokenizers import Tokenizer
from baselines.factory import control
from data.graded import generate, SIZES
from data.synthetic import read
from data.tokenize import batch, encode, prompt, PAD
from evaluation.arithmetic import generate as predict, summarize
from experiments.corruption import optimizer, step
from minibasil.config import Model
from minibasil.modeling.network import Transformer
from minibasil.runtime import amp, digest, hardware, save_json, seed_all, sync
from training.objectives import objective

FAMILIES = ("ar", "ce", "duo")


def rank(row):
    val = row["validation"]
    # Native generation first. No cross-objective sorting by raw loss.
    return (val["exact"], val["digit_accuracy"], val["complete"], -row["lr"])


def evaluate(model, tok, rows):
    by_length = defaultdict(list)
    for r in rows:
        by_length[len(prompt(tok, r, 8, False))].append(r)
    predictions = {}
    for n, items in sorted(by_length.items()):
        for i in range(0, len(items), 32):
            block = items[i : i + 32]
            stats = predict(model, tok, block, 17000 + n * 100 + i, "bf16")
            for src, r in zip(block, stats["rows"]):
                predictions[r["id"]] = dict(**r, level=src["level"])
    ordered = [predictions[r["id"]] for r in rows]
    return summarize(ordered)


def scalar_loss(model, pairs, family):
    x, valid = batch(pairs, model.cfg.context, "cuda")
    with amp("cuda", "bf16"):
        per, _ = objective(
            model,
            x,
            valid,
            model.cfg.depth,
            0.9,
            ignore_pad=True,
            denoising_loss="duo" if family == "duo" else "ce",
        )
        return per.sum() / (valid & x.ne(PAD)).sum()


def model_for(family, c):
    seed_all(c["seed"])
    cfg = control(Model(), "ar") if family == "ar" else Model()
    return Transformer(cfg).cuda()


def fit(path, family, lr, c, tok, data, encoded, extend=False):
    model = model_for(family, c)
    opt = optimizer(model, lr)
    first = c["select_step"] if extend else 0
    last = c["milestones"][-1] if extend else c["select_step"]
    elapsed = 0.0
    if extend:
        state = torch.load(path / "step64.pt", map_location="cpu", weights_only=True)
        if state["family"] != family or state["lr"] != lr or state["step"] != first:
            raise ValueError("bad continuation")
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        elapsed = state["seconds"]
        del state
    else:
        path.mkdir(parents=True, exist_ok=False)
    torch.cuda.reset_peak_memory_stats()
    window = []
    b = c["batch"]
    for i in range(first + 1, last + 1):
        model.train()
        seed_all(92000 + i)
        sync("cuda")
        start = time.perf_counter()
        loss = scalar_loss(model, encoded["train"][(i - 1) * b : i * b], family)
        rec = step(model, opt, loss, c["clip"])
        sync("cuda")
        elapsed += time.perf_counter() - start
        window.append(rec)
        if i not in c["milestones"]:
            continue
        model.eval()
        seed_all(439)
        with torch.no_grad():
            val = encoded["validation"]
            weights = [
                sum(len(x[s:]) - x[s:].count(PAD) for x, s in val[j : j + b])
                for j in range(0, len(val), b)
            ]
            val_loss = sum(
                float(scalar_loss(model, val[j : j + b], family)) * w
                for j, w in zip(range(0, len(val), b), weights)
            ) / sum(weights)
        train = evaluate(model, tok, data["train"][:128])
        validation = evaluate(model, tok, data["validation"])
        row = dict(
            family=family,
            lr=lr,
            step=i,
            tokens=i * b * 24,
            seconds=elapsed,
            tokens_s=i * b * 24 / elapsed,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            model=asdict(model.cfg),
            parameters=model.cfg.parameters(),
            mean_loss=sum(r["loss"] for r in window) / len(window),
            validation_loss=val_loss,
            clipped=sum(r["grad_norm"] > c["clip"] for r in window),
            updates=len(window),
            train=train,
            validation=validation,
        )
        save_json(path / f"curve-{i}.json", row)
        print(
            family,
            lr,
            i,
            "train/val EM",
            train["exact"],
            validation["exact"],
            "digit",
            round(validation["digit_accuracy"], 3),
            "loss",
            round(val_loss, 3),
            "tok/s",
            round(row["tokens_s"]),
            flush=True,
        )
        window.clear()
    torch.save(
        dict(
            weights=model.state_dict(),
            optimizer=opt.state_dict(),
            step=last,
            model=asdict(model.cfg),
            family=family,
            lr=lr,
            seconds=elapsed,
        ),
        path / f"step{last}.pt",
    )
    return row


def run(root: Path, tokfile: Path):
    c = tomllib.loads(Path("configs/baseline.toml").read_text())
    if (
        c["batch"] != 32
        or c["milestones"] != [16, 32, 64, 128]
        or c["select_step"] != 64
        or len(set(c["rates"])) != len(c["rates"])
        or len(c["rates"]) > 3
    ):
        raise ValueError("bounded one-pass screen only")
    if not json.loads((root / "memorize/checks.json").read_text())["passed"]:
        raise RuntimeError("resolve the generation fit check first")
    if digest(tokfile) != c["tokenizer"]:
        raise ValueError("tokenizer mismatch")
    tok = Tokenizer.from_file(str(tokfile))
    torch.set_num_threads(2)
    data_root = root / "graded"
    if not data_root.exists():
        generate(data_root, tok, c["data_seed"])
    manifest = json.loads((data_root / "manifest.json").read_text())
    if manifest["seed"] != c["data_seed"] or any(
        digest(data_root / (p + ".jsonl")) != manifest["splits"][p]["sha256"]
        for p in SIZES
    ):
        raise ValueError("dataset mismatch")
    data = {p: read(data_root, p) for p in ("train", "validation")}
    encoded = {p: [encode(tok, r, 8, "sft") for r in rows] for p, rows in data.items()}
    out = root / "sweep"
    out.mkdir(exist_ok=False)
    save_json(
        out / "protocol.json",
        dict(settings=c, data=digest(data_root / "manifest.json"), hardware=hardware()),
    )
    winners = {}
    for family in FAMILIES:
        trials = []
        for lr in c["rates"]:
            trial = out / f"{family}-{lr}"
            trials.append(fit(trial, family, lr, c, tok, data, encoded))
            gc.collect()
        winners[family] = max(trials, key=rank)["lr"]
    save_json(out / "rates.json", winners)
    final = []
    for family, lr in winners.items():
        path = out / f"{family}-{lr}"
        final.append(fit(path, family, lr, c, tok, data, encoded, True))
    preferred = max(final, key=rank)
    diffusion = max((r for r in final if r["family"] != "ar"), key=rank)
    save_json(
        out / "selection.json",
        dict(overall=preferred["family"], diffusion=diffusion["family"], rates=winners),
    )
    # All decisions frozen before evaluating ID test or OOD.
    for family, lr in winners.items():
        path = out / f"{family}-{lr}"
        model = model_for(family, c)
        state = torch.load(path / "step128.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["weights"])
        del state
        for split in ("test", "ood_range", "ood_template"):
            rows = read(data_root, split)
            scores = evaluate(model, tok, rows)
            save_json(path / (split + ".json"), scores)
            print(family, split, scores["exact"], scores["digit_accuracy"], flush=True)
        del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/baseline"))
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("runs/arithmetic/data/single/tokenizer.json"),
    )
    args = parser.parse_args()
    run(args.root, args.tokenizer)
