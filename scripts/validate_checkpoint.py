"""A validation-only, bounded smoke comparison for an existing MiniBasil checkpoint."""

import argparse
from pathlib import Path
import torch
from evaluation.benchmark import benchmark
from evaluation.report import report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    settings = dict(
        checkpoint=args.checkpoint,
        data=args.data,
        device="cuda" if torch.cuda.is_available() else "cpu",
        split="validation",
        limit=3,
        budget=16,
        reasoning=False,
        commit=2,
    )
    benchmark(out=args.out / "calibration", calibrate=True, fast=True, **settings)
    scores = benchmark(
        out=args.out / "evaluation",
        policy_file=args.out / "calibration/policy.json",
        **settings,
    )
    print(scores)
    report([args.out / "evaluation"], args.out / "figures")


if __name__ == "__main__":
    main()
