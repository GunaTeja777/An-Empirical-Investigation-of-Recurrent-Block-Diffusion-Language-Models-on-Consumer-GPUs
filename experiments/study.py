"""Explicit multi-seed runs. Train/calibrate first; testing consumes existing policies."""

import argparse
from dataclasses import replace
from pathlib import Path
import torch

from baselines.factory import control
from evaluation.benchmark import benchmark
from evaluation.report import report
from minibasil.config import config
from training.train import train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["fit", "calibrate", "evaluate"])
    p.add_argument("--config", default="configs/mini.toml")
    p.add_argument("--data", type=Path, default=Path("artifacts/data"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument(
        "--families",
        nargs="+",
        choices=["mini", "ar", "loop-ar", "diffusion"],
        default=["mini"],
    )
    budgets = p.add_mutually_exclusive_group()
    budgets.add_argument("--tokens", type=int, nargs=3, metavar=("PRE", "SFT", "SHORT"))
    budgets.add_argument(
        "--flops", type=float, nargs=3, metavar=("PRE", "SFT", "SHORT")
    )
    p.add_argument(
        "--split",
        default="validation",
        choices=[
            "validation",
            "test",
            "ood_range",
            "ood_template",
            "ood_composition",
            "gsm8k",
        ],
    )
    p.add_argument("--commit", default=1, type=int)
    p.add_argument("--budget", default=48, type=int)
    p.add_argument("--limit", default=0, type=int)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--direct", action="store_true")
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = p.parse_args()
    if args.action == "fit" and not (args.tokens or args.flops):
        p.error("set three explicit --tokens or --flops budgets")
    if args.action == "calibrate" and args.split != "validation":
        p.error("validation only")
    torch.set_num_threads(2)
    target, c = config(args.config)
    folders = []
    for seed in args.seeds:
        for family in args.families:
            root = args.root / f"{family}-{seed}"
            if args.action == "fit":
                model = control(
                    target, family, "compute" if args.flops else "parameters"
                )
                init = None
                for stage, amount in zip(
                    ("pretrain", "sft", "short"), args.tokens or args.flops
                ):
                    run = replace(
                        c,
                        stage=stage,
                        seed=seed,
                        tokens=amount if args.tokens else c.tokens,
                        flops=amount if args.flops else 0.0,
                    )
                    train(model, run, args.data, root / stage, args.device, init=init)
                    init = root / stage / "last.pt"
                continue
            calibration = args.action == "calibrate"
            if family != "mini" and calibration:
                continue
            folder = root / ("calibration" if calibration else args.split)
            policy = (
                root / "calibration/policy.json"
                if not calibration and family == "mini"
                else None
            )
            benchmark(
                root / "short/last.pt",
                args.data,
                folder,
                args.device,
                args.split,
                args.limit,
                args.budget,
                not args.direct,
                args.commit,
                calibration,
                policy,
                args.fast,
            )
            folders.append(folder)
    if args.action == "evaluate":
        report(folders, args.root / f"report-{args.split}")


if __name__ == "__main__":
    main()
