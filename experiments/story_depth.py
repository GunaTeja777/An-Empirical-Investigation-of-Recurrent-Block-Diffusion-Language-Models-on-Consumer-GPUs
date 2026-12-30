"""Conditional, generation-quality-matched TinyStories depth study. Never fits model weights."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from data.stories import load
from evaluation.stories import generations, ready, training_stats
from minibasil.inference.policy import Policy
from minibasil.runtime import digest, hardware, save_json
from training.train import load_model


def comparable(candidate: dict, baseline: dict) -> bool:
    """All safeguards must hold. These lexical proxies are not human ratings."""
    a, b = candidate["quality"], baseline["quality"]
    return (
        a["repeat3"] <= b["repeat3"] + 0.02
        and a["distinct2"] >= b["distinct2"] - 0.02
        and a["supported"] >= b["supported"] - 0.02
        and a["ordinary"] >= b["ordinary"] - 1
    )


def select(scores: dict) -> str:
    """Calibration only. An expensive candidate can be a negative result."""
    fixed = scores["fixed-4"]
    eligible = [k for k, v in scores.items() if k != "fixed-4" and comparable(v, fixed)]
    return min(
        eligible, key=lambda k: (scores[k]["totals"]["flops"], k), default="fixed-4"
    )


def run(root: Path, family: str):
    source = root / family
    last = json.loads((source / "curve-128.json").read_text(encoding="utf8"))
    if not ready(last):
        raise ValueError(
            "Quality screen failed; do not open calibration or assessment."
        )
    protocol = json.loads((source / "protocol.json").read_text())
    if (
        protocol["manifest"] != digest(root / "data/manifest.json")
        or protocol["family"] != family
    ):
        raise ValueError("checkpoint protocol mismatch")
    checkpoint = source / "step128.pt"
    model, state = load_model(checkpoint, "cuda")
    if (
        state["family"] != family
        or state["step"] != 128
        or model.cfg.parameters() != 14896768
    ):
        raise ValueError("wrong checkpoint")
    c = protocol["settings"]
    folder = source / "depth"
    folder.mkdir(exist_ok=False)
    tok, data = load(root / "data", ("train", "validation", "calibration"))
    support = training_stats(data["train"])[1]
    grid = {
        f"{metric}-{threshold}": Policy(metric, threshold, probes)
        for metric, thresholds, probes in (
            ("probability", (0.05, 0.3), (1,)),
            ("entropy", (0.10, 0.4), (2,)),
            ("stability", (0.5, 0.875), (1, 2)),
        )
        for threshold in thresholds
    }

    def score(rows, depth, policy=None):
        torch.cuda.reset_peak_memory_stats()
        result = generations(model, tok, rows, support, c, depth, policy)
        result["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
        result["latency_ms"] = 1000 * result["totals"]["wall_seconds"] / len(rows)
        return result

    # Warm up on development prompts, excluding these calls from measured totals.
    score(data["validation"][:1], 4)
    calibration = {"fixed-4": score(data["calibration"], 4)}
    for name, policy in grid.items():
        calibration[name] = score(data["calibration"], 4, policy)
    winner = select(calibration)
    save_json(
        folder / "frozen.json",
        dict(
            checkpoint=digest(checkpoint),
            hardware=hardware(),
            protocol=protocol,
            grid={k: asdict(v) for k, v in grid.items()},
            winner=winner,
            scores=calibration,
        ),
    )
    if winner == "fixed-4":
        print(
            "No adaptive policy met the calibration constraints; assessment untouched."
        )
        return
    _, all_data = load(root / "data", ("train", "validation", "calibration", "test"))
    rows = all_data["test"]
    scores = {f"fixed-{d}": score(rows, d) for d in range(1, 5)}
    scores["adaptive"] = score(rows, 4, grid[winner])
    fixed, adaptive = scores["fixed-4"], scores["adaptive"]
    save_json(
        folder / "assessment.json",
        dict(
            scores=scores,
            comparable=comparable(adaptive, fixed),
            savings={
                k: 1 - adaptive["totals"][k] / fixed["totals"][k]
                for k in ("flops", "layers", "wall_seconds")
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/stories"))
    parser.add_argument("--family", choices=("ce", "duo"), required=True)
    args = parser.parse_args()
    run(args.root, args.family)
