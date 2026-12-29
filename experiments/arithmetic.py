"""Short, paired, fixed-four learning controls; no adaptive search or harder-level training."""

import argparse
import gc
import json
from pathlib import Path
import random
import time
import tomllib
from dataclasses import asdict, replace

from tokenizers import Tokenizer
import torch

from data.synthetic import read, problem
from data.tokenize import batch, encode, PAD
from evaluation.arithmetic import generate, probe
from minibasil.config import config
from minibasil.modeling.network import Transformer
from minibasil.runtime import amp, check_data, digest, save_json, seed_all, sync
from training.train import load_model
from training.objectives import objective

ARMS = ("ar", "fresh-ce", "pilot-ce", "fresh-duo", "pilot-duo")


def reversed_pair(row: dict) -> dict:
    a, b, c, d = row["args"]
    return dict(problem("add", b, a, c, d), reasoning=False, split=row["split"])


def evaluate(model, tok, rows, mode, seeds, reference=False):
    scores = [
        generate(model, tok, rows, seed, mode, reference=reference and i == 0)
        for i, seed in enumerate(seeds)
    ]
    return dict(
        **{
            k: sum(r[k] for r in scores) / len(scores)
            for k in ("exact", "digit_accuracy", "eos", "complete")
        },
        repeats=scores,
    )


def fit(root: Path, pilot: Path, arm: str, c: dict, source: dict):
    data = root / "data/single"
    fingerprint = check_data(data, "train", "validation")
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    rows = read(data, "train")
    validation = read(data, "validation")
    mode = "bf16"
    device = "cuda"
    path = root / arm
    path.mkdir(exist_ok=False)
    seed_all(c["seed"])
    if arm == "ar":
        m, _ = config("configs/debug.toml")
        model = Transformer(replace(m, family="ar")).to(device)
    elif arm.startswith("pilot"):
        model, state = load_model(pilot / "sft/tokens-1000000.pt", device)
        del state
    else:
        m, _ = config("configs/mini.toml")
        model = Transformer(m).to(device)
    m = model.cfg
    loss_name = "duo" if arm.endswith("duo") else "ce"
    lr = c["ar_lr"] if arm == "ar" else c["lr"]
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, foreach=False
    )
    train_rows = [
        (encode(tok, row, 8, "sft"), encode(tok, reversed_pair(row), 8, "sft"))
        for row in rows
    ]
    val = [encode(tok, r, 8, "sft") for r in validation]
    params = dict(
        model=asdict(m),
        parameters=m.parameters(),
        arm=arm,
        settings=c,
        data=fingerprint,
        lr=lr,
        source=source["checkpoint"] if arm.startswith("pilot") else None,
    )
    save_json(path / "config.json", params)

    def loss_on(pairs):
        x, valid = batch(pairs, m.context, device)
        with amp(device, mode):
            per, _ = objective(
                model,
                x,
                valid,
                m.depth,
                c["self_cond"],
                ignore_pad=True,
                denoising_loss=loss_name,
            )
            return per.sum() / (valid & (x != PAD)).sum()

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    losses = []
    tokens = 0
    for step in range(c["steps"] + 1):
        if step:
            seed_all(c["seed"] + step)
            model.train()
            opt.zero_grad(set_to_none=True)
            pairs = [
                random.choice(random.choice(train_rows)) for _ in range(c["batch"])
            ]
            tokens += sum(len(x) for x, _ in pairs)
            loss = loss_on(pairs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            losses.append(float(loss.detach()))
        if step % c["every"] and step != c["steps"]:
            continue
        model.eval()
        with torch.no_grad():
            seed_all(800)
            val_loss = sum(float(loss_on(val)) for _ in range(4)) / 4
        generated = generate(model, tok, validation, 811, mode)
        seen = generate(model, tok, rows, 811, mode)
        record = dict(
            step=step,
            tokens=tokens,
            mean_loss=sum(losses) / len(losses) if losses else None,
            validation_loss=val_loss,
            train=seen,
            validation=generated,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            elapsed=time.perf_counter() - start,
        )
        with (path / "history.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")
        losses.clear()
        print(
            arm,
            step,
            "loss",
            record["mean_loss"],
            "val",
            val_loss,
            "EM train/val",
            seen["exact"],
            generated["exact"],
            "digit",
            generated["digit_accuracy"],
            "EOS",
            generated["eos"],
            "MiB",
            round(record["peak_mib"]),
            ascii(generated["rows"][0]["output"]),
            flush=True,
        )
    torch.save(dict(weights=model.state_dict(), **params), path / "model.pt")
    sync(device)


def compare(root: Path, arm: str, c: dict):
    data = root / "data/single"
    folder = root / arm
    model, state = load_model(folder / "model.pt", "cuda")
    if (
        state["data"] != check_data(data, "train", "validation", "test")
        or state["settings"] != c
    ):
        raise ValueError("incompatible run")
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    result = {}
    for part in ("validation", "test"):
        rows = read(data, part)
        out = evaluate(
            model,
            tok,
            rows,
            "bf16",
            c["decoding_seeds"] if arm != "ar" else [811],
            reference=part == "test",
        )
        if model.cfg.diffusion:
            out["known"] = {
                str(t): [
                    probe(model, tok, rows, "bf16", t, seed)
                    for seed in c["decoding_seeds"]
                ]
                for t in (0.5, 0.9, 1.0)
            }
        result[part] = out
        print("final", arm, part, out["exact"], out["digit_accuracy"], flush=True)
    save_json(folder / "metrics.json", result)


def run(root: Path, pilot: Path):
    c = tomllib.loads(Path("configs/arithmetic.toml").read_text())
    if not 0 < c["steps"] <= 200 or not 0 < c["batch"] <= 16:
        raise ValueError("short diagnostics only")
    source = json.loads((root / "source.json").read_text())
    if digest(pilot / "sft/tokens-1000000.pt") != source["checkpoint"] or digest(
        root / "data/single/tokenizer.json"
    ) != digest(pilot / "data/tokenizer.json"):
        raise ValueError("pilot weights or tokenizer changed")
    torch.set_num_threads(2)
    for arm in ARMS:
        fit(root, pilot, arm, c, source)
        gc.collect()
        torch.cuda.empty_cache()
    # All five weights fixed before any test answers are scored.
    for arm in ARMS:
        compare(root, arm, c)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/arithmetic"))
    parser.add_argument("--pilot", type=Path, default=Path("runs/pilot-1m"))
    args = parser.parse_args()
    run(args.root, args.pilot)
