"""One matched full-corruption diagnostic followed by a native-generation fit check."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tomllib
from statistics import mean
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from data.synthetic import problem
from data.token_value import balanced
from data.tokenize import batch, encode, PAD
from evaluation.arithmetic import generate
from evaluation.trajectory import inspect_passes
from minibasil.config import Model
from minibasil.modeling.network import Transformer
from minibasil.runtime import amp, digest, save_json, seed_all
from training.objectives import objective
from training.token_value import DecimalScore, start_logits
from training.train import load_model


def optimizer(model, lr):
    return torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, foreach=False
    )


def step(model, opt, loss, clip):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), clip, error_if_nonfinite=True
    )
    opt.step()
    return dict(loss=float(loss.detach()), grad_norm=float(norm))


def complete_ce(model, tok, rows, mode):
    # Block shape, conditioning and inputs never depend on response length.
    with amp(next(model.parameters()).device.type, mode):
        logits = start_logits(model, tok, [r["question"] for r in rows])
    replies = [ids[s:] for ids, s in (encode(tok, r, 8, "sft") for r in rows)]
    if any(len(x) != 8 for x in replies):
        raise ValueError("one aligned reply block required")
    labels = torch.tensor(replies, device=logits.device)
    return F.cross_entropy(
        logits.float().transpose(1, 2), labels, ignore_index=PAD
    ), logits


def diagnostic(root: Path, tok, checkpoint: Path, source: Path):
    root.mkdir(exist_ok=False, parents=True)
    groups = json.loads((source / "data.json").read_text())
    ref = json.loads((source / "211-ce/fit.json").read_text())
    cal = json.loads((source / "calibration.json").read_text())
    batches = balanced(groups["train"], 211, 76, 5)
    raw = json.dumps([[r["question"] for r in rows] for rows in batches]).encode()
    if (
        hashlib.sha256(raw).hexdigest() != ref["schedule"]
        or digest(checkpoint) != ref["checkpoint"]
    ):
        raise ValueError("unmatched schedule or initial checkpoint")
    score = DecimalScore([tok.token_to_id(str(i)) for i in range(10)]).cuda()
    for name in ("ce", "full", "full_existing_score"):
        if name == "ce":
            model, _ = load_model(source / "211-ce/model.pt", "cuda")
        else:
            model, _ = load_model(checkpoint, "cuda")
            model.train()
            opt = optimizer(model, 0.0004)
            log = []
            for i, rows in enumerate(batches, 1):
                seed_all(211000 + i)
                ce, logits = complete_ce(model, tok, rows, "bf16")
                loss = ce
                if name == "full_existing_score":
                    labels = torch.tensor(
                        [int(r["answer"]) for r in rows], device="cuda"
                    )
                    loss = ce + cal["weight"] * score(logits, labels)[0]
                entry = step(model, opt, loss, cal["clip"])
                log.append(dict(step=i, ce=float(ce.detach()), **entry))
            save_json(root / (name + "-steps.json"), log)
            torch.save(
                dict(weights=model.state_dict(), model=asdict(model.cfg), tokens=9120),
                root / (name + ".pt"),
            )
            del opt
        report = {}
        for part in ("validation", "test"):
            passes = inspect_passes(model, tok, groups[part], 47000)
            report[part] = passes
            print(
                name,
                part,
                "EM/digit by pass",
                [
                    (
                        r["accuracy"] if "accuracy" in r else r["exact"],
                        round(r["digit_accuracy"], 3),
                    )
                    for r in passes
                ],
                flush=True,
            )
        if name == "ce":
            old = json.loads((source / "211-ce/metrics.json").read_text())["test"][
                "rows"
            ]
            if [r["output"] for r in old] != [
                r["output"] for r in report["test"][-1]["rows"]
            ]:
                raise RuntimeError("reference replay mismatch")
        save_json(root / (name + ".json"), report)
        del model


def fixed_examples():
    return [
        dict(problem("add", a, b, 1, 1), reasoning=False)
        for a, b in [(1, 2), (4, 1), (2, 5), (6, 3), (7, 3), (8, 4), (5, 9), (9, 8)]
    ]


def memorize(root: Path, tok):
    root.mkdir(exist_ok=False, parents=True)
    seed_all(321)
    model = Transformer(Model()).cuda()
    opt = optimizer(model, 0.0004)
    rows = fixed_examples()
    x, valid = batch([encode(tok, r, 8, "sft") for r in rows] * 2, 256, "cuda")
    losses = []
    checks = []
    for i in range(1, 251):
        seed_all(321000 + i)
        model.train()
        with amp("cuda", "bf16"):
            per, _ = objective(
                model, x, valid, 4, 0.9, ignore_pad=True, denoising_loss="ce"
            )
            loss = per.sum() / (valid & x.ne(PAD)).sum()
        losses.append(step(model, opt, loss, 10.0))
        if i % 25 == 0:
            free = [generate(model, tok, rows, seed, "bf16") for seed in (91, 92, 93)]
            hits = sum(r["correct"] for p in free for r in p["rows"])
            entry = dict(
                step=i,
                loss=mean(x["loss"] for x in losses[-25:]),
                batched=free,
                hits=hits,
            )
            if hits >= 22 or i == 250:
                native = [
                    inspect_passes(model, tok, rows, seed * 100)
                    for seed in (91, 92, 93)
                ]
                verified = sum(r["correct"] for p in native for r in p[-1]["rows"])
                entry.update(native=native, verified=verified)
            checks.append(entry)
            passed = entry.get("verified", 0) >= 23
            print(
                "memorization",
                i,
                entry["loss"],
                hits,
                entry.get("verified"),
                flush=True,
            )
            save_json(
                root / "checks.json", dict(passed=passed, checks=checks, losses=losses)
            )
            if passed or i == 250:
                torch.save(
                    dict(weights=model.state_dict(), model=asdict(model.cfg), step=i),
                    root / "model.pt",
                )
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/baseline"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    source = Path("runs/token-value/120")
    tokfile = Path("runs/arithmetic/data/single/tokenizer.json")
    if (
        digest(tokfile)
        != tomllib.loads(Path("configs/token_value.toml").read_text())["tokenizer"]
    ):
        raise ValueError("tokenizer mismatch")
    tokenizer = Tokenizer.from_file(str(tokfile))
    diagnostic(
        args.root / "corruption",
        tokenizer,
        Path("runs/pilot-1m/sft/tokens-1000000.pt"),
        source,
    )
    memorize(args.root / "memorize", tokenizer)
