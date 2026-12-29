"""One-process validation smoke to keep Windows CUDA startup overhead small."""

import argparse
from dataclasses import replace
from pathlib import Path
import torch

from data.synthetic import generate
from minibasil.config import config
from minibasil.runtime import hardware, save_json
from training.train import train
from evaluation.benchmark import benchmark
from evaluation.report import report


def smoke(out: Path, device: str):
    torch.set_num_threads(2)
    data = out / "data"
    generate(data, 180, 18)
    m, c = config("configs/debug.toml")
    save_json(out / "hardware.json", hardware())
    checkpoint = None
    for stage in ("pretrain", "sft", "short"):
        train(
            m,
            replace(
                c,
                stage=stage,
                tokens=512 if stage == "pretrain" else 256,
                auxiliary=0.2,
            ),
            data,
            out / stage,
            device,
            init=checkpoint,
        )
        checkpoint = out / stage / "last.pt"
    kwargs = dict(
        checkpoint=checkpoint,
        data=data,
        device=device,
        split="validation",
        limit=3,
        budget=16,
        reasoning=True,
        commit=2,
    )
    benchmark(out=out / "calibration", calibrate=True, fast=True, **kwargs)
    benchmark(
        out=out / "evaluation", policy_file=out / "calibration/policy.json", **kwargs
    )
    print(report([out / "evaluation"], out / "figures")["paired"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/smoke"))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    smoke(args.out, args.device)
