"""Command-line entry points. Training is never triggered by inspection."""

import argparse
from pathlib import Path
import json
import torch

from minibasil.config import config
from minibasil.runtime import hardware


def main():
    parser = argparse.ArgumentParser(prog="minibasil")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    data = sub.add_parser("data")
    data.add_argument("--train", type=int, default=2000)
    data.add_argument("--held", type=int, default=180)
    data.add_argument("--seed", type=int, default=17)
    train = sub.add_parser("train")
    train.add_argument("--config", default="configs/debug.toml")
    train.add_argument(
        "--family", choices=["mini", "diffusion", "ar", "loop-ar"], default="mini"
    )
    train.add_argument(
        "--match", choices=["parameters", "compute"], default="parameters"
    )
    train.add_argument("--stage", choices=["pretrain", "sft", "short"])
    train.add_argument("--init", type=Path)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"])
    for opt in ("tokens", "batch", "accum", "seed", "fixed", "validate_every"):
        train.add_argument("--" + opt.replace("_", "-"), type=int)
    for opt in ("auxiliary", "self_cond", "lr", "flops"):
        train.add_argument("--" + opt.replace("_", "-"), type=float)
    calibrate = sub.add_parser("calibrate")
    calibrate.add_argument("--fast", action="store_true")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument(
        "--split",
        choices=[
            "validation",
            "test",
            "ood_range",
            "ood_template",
            "ood_composition",
            "gsm8k",
        ],
        default="validation",
    )
    evaluate.add_argument("--policy", type=Path)
    for p in (calibrate, evaluate):
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--budget", type=int, default=48)
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--commit", type=int, default=1)
        p.add_argument("--direct", action="store_true")
    report = sub.add_parser("report")
    report.add_argument("dirs", nargs="+", type=Path)
    for p in (data, train, evaluate, calibrate):
        p.add_argument("--data", type=Path, default=Path("artifacts/data"))
    for p in (train, evaluate, calibrate, report):
        p.add_argument("--out", type=Path, required=True)
    for p in (train, evaluate, calibrate):
        p.add_argument(
            "--device",
            choices=["cpu", "cuda"],
            default="cuda" if torch.cuda.is_available() else "cpu",
        )
    args = parser.parse_args()
    if getattr(args, "device", "cpu") == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.command == "doctor":
        print(json.dumps(hardware(), indent=2))
    elif args.command == "data":
        from data.synthetic import generate

        generate(args.data, args.train, args.held, args.seed)
    elif args.command == "train":
        from training.train import train as fit
        from baselines.factory import control

        m, c = config(args.config)
        for k in vars(c):
            if getattr(args, k, None) is not None:
                setattr(c, k, getattr(args, k))
        if args.match == "compute" and not c.flops:
            parser.error("--match compute needs --flops for a shared work budget")
        fit(
            control(m, args.family, args.match),
            c,
            args.data,
            args.out,
            args.device,
            resume=args.resume,
            init=args.init,
        )
    elif args.command == "report":
        from evaluation.report import report as plot

        print(json.dumps(plot(args.dirs, args.out)["paired"], indent=2))
    else:
        from evaluation.benchmark import benchmark

        scores = benchmark(
            args.checkpoint,
            args.data,
            args.out,
            args.device,
            getattr(args, "split", "validation"),
            args.limit,
            args.budget,
            not args.direct,
            args.commit,
            args.command == "calibrate",
            getattr(args, "policy", None),
            getattr(args, "fast", False),
        )
        print(json.dumps(scores, indent=2))
