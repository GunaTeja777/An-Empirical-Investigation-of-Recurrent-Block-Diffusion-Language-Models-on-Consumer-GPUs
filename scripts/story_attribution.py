"""Follow-up: factorial intervention on replay inputs, not candidate decoders."""

import argparse
from itertools import permutations
from pathlib import Path
from time import perf_counter

import torch

from data.stories import load
from evaluation.commit_metrics import paired
from evaluation.story_decoding import ARMS, block, measure, trace
from experiments.story_decoding import DATA, SOURCE
from minibasil.inference.decode import live_inputs
from minibasil.modeling.cost import ops
from minibasil.runtime import amp, digest, save_json, seed_all, sync
from scripts.baseline_report import read
from training.train import load_model


def decompose(values: dict[int, torch.Tensor]) -> dict:
    """Average marginal contrasts over all six orders of adding three factors."""
    terms = {bit: torch.zeros_like(values[0]) for bit in (1, 2, 4)}
    for order in permutations(terms):
        state = 0
        for bit in order:
            terms[bit] += (values[state | bit] - values[state]) / 6
            state |= bit
    return dict(zip(("writes", "time", "feedback"), terms.values(), strict=True))


@torch.inference_mode()
def factorial(model, initial, gold, frames):
    """Local contrasts at the factual selection masks with the same recurrent RNG."""
    x = initial.clone()
    latent = None
    scores = {i: torch.zeros((*gold.shape, 2), device=x.device) for i in range(8)}
    for j, frame in enumerate(frames):
        current = live_inputs(x, 8, 8 - 2 * j)
        full = live_inputs(x, 8, 8)

        def capture(bits, logits):
            data = measure(logits, gold)
            scores[bits].add_(
                torch.stack([data["hit"], data["nll"]], -1) * frame["new"][..., None]
            )

        if j:
            for bits in range(7):
                with torch.random.fork_rng(devices=[x.device.index]):
                    inputs = x if bits & 1 else initial
                    kw = current if bits & 2 else full
                    out = model(
                        inputs, loops=4, latent=latent if bits & 4 else None, **kw
                    )
                    capture(bits, out.logits)
        out = model(x, loops=4, latent=latent, **current)
        capture(7, out.logits)
        if not j:
            for bits in range(7):
                scores[bits].copy_(scores[7])
        latent = out.latent
        x[:, -8:] = torch.where(frame["new"], frame["pred"], x[:, -8:])
    return scores


@torch.inference_mode()
def oracle_passes(model, initial, gold, frames):
    """Time only the fixed-order oracle replay, never emit it as text."""
    x = initial.clone()
    latent = None
    for j, frame in enumerate(frames):
        out = model(x, loops=4, latent=latent, **live_inputs(x, 8, 8 - 2 * j))
        latent = out.latent
        out.logits.float().softmax(-1).max(-1)
        x[:, -8:] = torch.where(frame["new"], gold, x[:, -8:])


@torch.inference_mode()
def analyze(model, ids, reference):
    batches = []
    first = []
    cost = {k: dict(seconds=0.0, flops=0, layers=0) for k in [*ARMS, "oracle_replay"]}
    for start in range(8, 96, 8):
        gold = ids[:, start : start + 8]
        seed_all(674 + start)
        x = torch.cat([ids[:, :start], torch.randint_like(gold, 4096)], 1)
        seed_all(45000 + start)
        frames, _ = trace(model, x, gold, ARMS["reference"], 9000 + start)
        first.append(torch.stack([frames[0]["hit"], frames[0]["nll"]], -1))
        seed_all(45000 + start)
        with amp("cuda", "bf16"):
            batches.append(factorial(model, x, gold, frames))
        # Identical full-block workload, no quality logging. Rotate order across starts.
        keys = list(cost)
        shift = (start // 8) % len(keys)
        for key in keys[shift:] + keys[:shift]:
            seed_all(45000 + start)
            sync("cuda")
            then = perf_counter()
            if key == "oracle_replay":
                with amp("cuda", "bf16"):
                    oracle_passes(model, x, gold, frames)
                passes = 4
            else:
                block(model, x, ARMS[key], 9000 + start)
                passes = 8 // ARMS[key].k
            sync("cuda")
            cost[key]["seconds"] += perf_counter() - then
            cost[key]["layers"] += 12 * passes * len(gold)
            cost[key]["flops"] += len(gold) * sum(
                ops(model.cfg, x.shape[1], 8, 4, 1, feedback=p > 0) + 6 * 8 * 4096 + 64
                for p in range(passes)
            )
    values = {i: torch.cat([b[i] for b in batches]).cpu() for i in range(8)}
    baseline = torch.cat(first).cpu()
    for k, z in [("first", baseline), ("selected", values[7])]:
        if (
            abs(float(z[..., 0].mean()) - reference[k]["accuracy"]) > 1e-6
            or abs(float(z[..., 1].mean()) - reference[k]["nll"]) > 1e-5
        ):
            raise ValueError("replay mismatch")
    delta = dict(
        state_redraw=values[0] - baseline,
        **decompose(values),
        total=values[7] - baseline,
    )
    return dict(
        panel_cost=cost,
        combinations={i: v.mean((0, 1)).tolist() for i, v in values.items()},
        effects={
            k: dict(accuracy=paired(v[..., 0]), nll=paired(v[..., 1]))
            for k, v in delta.items()
        },
    )


def run(root: Path):
    torch.set_num_threads(2)
    _, panels = load(DATA, ("validation",))
    rows = panels["validation"]
    if [r["id"] for r in rows] != read(root / "protocol.json")["ids"]:
        raise ValueError("different validation panel")
    ids = torch.tensor([r["ids"] for r in rows], device="cuda")
    for f in ("ce", "duo"):
        panel = read(root / f"{f}-panel.json")
        path = SOURCE / f / "tokens-1000000.pt"
        if digest(path) != panel["checkpoint"]:
            raise ValueError("different weights")
        model, _ = load_model(path, "cuda")
        result = analyze(model, ids, panel["arms"]["reference"])
        save_json(root / f"{f}-attribution.json", result)
        print(f, result["effects"], flush=True)
        del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/story-decoding"))
    run(parser.parse_args().root)
