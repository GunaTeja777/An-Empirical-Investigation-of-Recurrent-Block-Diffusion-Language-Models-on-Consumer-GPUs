"""Exploratory native batch-one depth comparison on development stories only."""

import argparse
from pathlib import Path
import random
from statistics import mean

import numpy as np
import torch

from data.stories import load
from evaluation.stories import quality, training_stats
from experiments.story_alignment import MILESTONES, OFFSETS, ROOT
from experiments.story_noise import DATA, ROOT as NOISE_ROOT
from minibasil.inference.decode import decode
from minibasil.inference.policy import Policy
from minibasil.runtime import digest, seed_all, save_json
from scripts.baseline_report import read
from training.train import load_model


def calibrate(net, rows):
    """Choose a compute operating point, not a validation accuracy winner."""
    scores = []

    def observe(ids, active, latent, remaining, logits, choice):
        scores.append(float(logits.softmax(-1).amax(-1)[active].mean()))

    for j, row in enumerate(rows):
        seed_all(32200 + j)
        decode(net, row["ids"][:32], 8, 1, "bf16", commit=2, observe=observe)
    return float(np.quantile(scores, 1 / 3)), scores


def sample(net, ids, support, depth, policy, seed):
    # Keep scoring outside the timed decoder. Only save first-block writes.
    writes = []

    def collect(ids, active, latent, remaining, logits, choice):
        if len(writes) < 4:
            writes.append((logits, choice))

    seed_all(seed)
    answer, cost = decode(net, ids[:32], 24, depth, "bf16", policy, 2, collect)
    target = torch.tensor(ids[32:40], device=writes[0][0].device).reshape(1, 8, 1)
    losses = [
        -z.log_softmax(-1).gather(-1, target).squeeze(-1).gather(1, pos)
        for z, pos in writes
    ]
    nll = float(torch.cat(losses, 1).mean())
    hits = sum(a == b for a, b in zip(answer[:8], ids[32:40]))
    return dict(
        seed=seed,
        answer=answer,
        cost=cost,
        metrics=dict(
            accuracy=hits / 8,
            nll=nll,
            **quality(answer, support),
            length=len(answer),
            latency_ms=1000 * cost["seconds"],
            gflops=cost["flops"] / 1e9,
        ),
    )


def summarize(rows):
    totals = {
        k: sum(r["cost"][k] for r in rows)
        for k in (
            "passes",
            "loops",
            "layers",
            "reads",
            "checks",
            "flops",
            "probe_flops",
            "seconds",
            "tokens",
        )
    }
    means = {k: mean(r["metrics"][k] for r in rows) for k in rows[0]["metrics"]}
    return dict(
        totals=totals,
        means=means,
        avg_loops=totals["loops"] / totals["passes"],
        tokens_s=totals["tokens"] / totals["seconds"],
        layers_per_pass=totals["layers"] / totals["passes"],
    )


def contrast(rows, base):
    if [r["seed"] for r in rows] != [r["seed"] for r in base]:
        raise ValueError("unmatched seeds")
    n = len(rows) // len(OFFSETS)
    rng = np.random.default_rng(8334)
    w = rng.multinomial(n, [1 / n] * n, size=10000) / n
    result = {}
    for key in rows[0]["metrics"]:
        diff = (
            np.array(
                [
                    a["metrics"][key] - b["metrics"][key]
                    for a, b in zip(rows, base, strict=True)
                ]
            )
            .reshape(n, len(OFFSETS))
            .mean(1)
        )
        result[key] = dict(
            delta=float(diff.mean()),
            interval=np.quantile(w @ diff, [0.025, 0.975]).tolist(),
        )
    return result


def run(root: Path, *, target=MILESTONES[-1], arm="generated", adaptive=True):
    torch.set_num_threads(2)
    _, data = load(DATA, ("train", "validation"))
    support = training_stats(data["train"])[1]
    scoring = data["validation"][:24]
    cal = read(NOISE_ROOT / "calibration.json")["tuning"]
    if {r["id"] for r in cal} & {r["id"] for r in scoring}:
        raise ValueError("overlapping story IDs")
    path = root / arm / f"tokens-{target}.pt"
    checksum = digest(path)
    summary = read(root / "summary.json")
    record = (
        summary[str(target)][arm]
        if str(target) in summary
        else summary[f"{arm}-{target}"]
    )
    if checksum != record["checkpoint"]:
        raise ValueError("changed weights")
    net, state = load_model(path, "cuda")
    if (
        state["arm"] != arm
        or state["tokens"] != target
        or net.cfg.parameters() != 14896768
    ):
        raise ValueError("unexpected model")
    options = {f"fixed-{k}": (k, None) for k in range(1, 5)}
    threshold = None
    if adaptive:
        threshold, scores = calibrate(net, cal)
        save_json(
            root / "exit-calibration.json",
            dict(
                checkpoint=checksum,
                threshold=threshold,
                scores=scores,
                ids=[r["id"] for r in cal],
            ),
        )
        options["adaptive"] = (4, Policy("probability", threshold, (1,)))
    else:
        sample(net, data["validation"][-1]["ids"], support, 4, None, 33281)
    rows = {k: [] for k in options}
    rng = random.Random(77231)
    for i, r in enumerate(scoring):
        for offset in OFFSETS:
            order = list(options)
            rng.shuffle(order)
            for name in order:
                rows[name].append(
                    sample(
                        net, r["ids"], support, *options[name], seed=51000 + i + offset
                    )
                )
        if (i + 1) % 6 == 0:
            print("matched prompts", i + 1, flush=True)
    report = {name: summarize(records) for name, records in rows.items()}
    for name, records in rows.items():
        report[name]["vs_four"] = contrast(records, rows["fixed-4"])
    if adaptive:
        report["adaptive"]["vs_fixed"] = {
            k: contrast(rows["adaptive"], v)
            for k, v in rows.items()
            if k.startswith("fixed-")
        }
    save_json(
        root / "depth.json",
        dict(
            arm=arm,
            target=target,
            checkpoint=checksum,
            threshold=threshold,
            ids=[r["id"] for r in scoring],
            summary=report,
            rows=rows,
        ),
    )
    for k, v in report.items():
        print(k, v["means"], v["avg_loops"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    run(p.parse_args().root)
