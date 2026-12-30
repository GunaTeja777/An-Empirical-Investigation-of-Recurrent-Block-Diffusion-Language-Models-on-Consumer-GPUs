"""Frozen-gradient variance and the final native DUO positive control."""

import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import mean, variance
import tomllib

import torch
from tokenizers import Tokenizer

from data.stories import load
from data.tokenize import batch, encode, PAD
from evaluation.arithmetic import generate
from experiments.baseline import model_for
from experiments.corruption import fixed_examples, optimizer, step
from minibasil.runtime import amp, save_json, seed_all, digest
from scripts.baseline_report import read
from training.objectives import objective
from training.train import load_model


def loss_on_batch(model, x, valid, family, sampler):
    with amp(x.device.type, "bf16"):
        per, _ = objective(
            model,
            x,
            valid,
            4,
            0.9,
            ignore_pad=True,
            denoising_loss=family,
            timestep_sampler=sampler,
        )
        return per.sum() / (valid & x.ne(PAD)).sum()


def variance_probe(model, x, valid, family, sampler, draws):
    """Sum of coordinate sample variances (not merely variance of global norm)."""
    model.train()
    center = None
    norms = []
    losses = []
    m2 = 0.0
    for i in range(1, draws + 1):
        seed_all(89000 + i)
        model.zero_grad(set_to_none=True)
        loss = loss_on_batch(model, x, valid, family, sampler)
        loss.backward()
        g = torch.nn.utils.parameters_to_vector([p.grad for p in model.parameters()])
        if center is None:
            center = torch.zeros_like(g)
        diff = g - center
        center.add_(diff, alpha=1 / i)
        m2 += float(torch.dot(diff, g - center))
        norms.append(float(g.norm()))
        losses.append(float(loss.detach()))
    model.zero_grad(set_to_none=True)
    return dict(
        draws=draws,
        trace=m2 / (draws - 1),
        mean_gradient_norm=float(center.norm()),
        mean_norm=mean(norms),
        norm_variance=variance(norms),
        loss_variance=variance(losses),
        norms=norms,
        losses=losses,
    )


def run(out: Path):
    torch.set_num_threads(2)
    cfg = tomllib.loads(Path("configs/story_pilot.toml").read_text())
    sweep = Path("runs/story-sweep")
    choices = read(sweep / "selection.json")["winners"]
    _, panels = load(Path("runs/stories/data"), ("train",))
    x, valid = batch([(r["ids"], 8) for r in panels["train"][:8]], 256, "cuda")
    out.mkdir(parents=True, exist_ok=False)
    for family, key in choices.items():
        path = sweep / key / "step128.pt"
        if digest(path) != read(path.parent / "finished.json")["sha256"]:
            raise ValueError("changed control")
        model, _ = load_model(path, "cuda")
        stats = {}
        for sampler in ("independent", "stratified"):
            data = variance_probe(
                model, x, valid, family, sampler, cfg["gradient_draws"]
            )
            print(
                family,
                sampler,
                "trace",
                data["trace"],
                "norm variance",
                data["norm_variance"],
                flush=True,
            )
            stats[sampler] = data
        save_json(
            out / f"{family}-variance.json", dict(checkpoint=digest(path), stats=stats)
        )
        del model
    tokfile = Path("runs/arithmetic/data/single/tokenizer.json")
    if digest(tokfile) != read(Path("runs/paired-fit/protocol.json"))["tokenizer"]:
        raise ValueError("changed arithmetic tokenizer")
    tok = Tokenizer.from_file(str(tokfile))
    rows = fixed_examples()
    x, valid = batch([encode(tok, r, 8, "sft") for r in rows] * 2, 256, "cuda")
    model = model_for("duo", dict(seed=321))
    opt = optimizer(model, 0.0004)
    logs = []
    checks = []
    for i in range(1, cfg["overfit_steps"][-1] + 1):
        seed_all(321000 + i)
        model.train()
        loss = loss_on_batch(model, x, valid, "duo", "stratified")
        logs.append(step(model, opt, loss, 10.0))
        if i not in cfg["overfit_steps"]:
            continue
        native = [
            generate(model, tok, rows, j * 100, "bf16", reference=True)
            for j in (91, 92, 93)
        ]
        hits = sum(r["correct"] for g in native for r in g["rows"])
        checks.append(
            dict(
                step=i,
                loss=mean(r["loss"] for r in logs[-75:]),
                hits=hits,
                native=native,
            )
        )
        print("native", i, hits, checks[-1]["loss"], flush=True)
        save_json(
            out / "overfit.json", dict(passed=hits >= 23, checks=checks, updates=logs)
        )
        if hits >= 23:
            break
    torch.save(
        dict(model=asdict(model.cfg), weights=model.state_dict(), step=i),
        out / "overfit.pt",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/story-pilot/checks"))
    run(p.parse_args().out)
