"""Bounded single-seed 1M pilot. Calibration and ID generation follow the last update."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

from tokenizers import Tokenizer
import torch

from data.synthetic import generate, read
from data.tokenize import prompt
from evaluation.benchmark import benchmark, grade, summarize
from evaluation.report import report
from minibasil.config import config
from minibasil.inference.decode import decode
from minibasil.runtime import check_data, seed_all, save_json, digest
from scripts.pilot_check import distribution
from training.train import train

BUDGET = 16
COMMIT = 2


def sample(model, tok, examples, record, checkpoint, root, offset):
    """Use the same nine validation questions after every optimizer milestone."""
    rows = []
    for row in examples:
        seed_all((42 + int.from_bytes(row["id"].encode(), "little")) % (2**63 - 1))
        ids, stats = decode(
            model, prompt(tok, row, 8, False), BUDGET, 4, "bf16", commit=COMMIT
        )
        rows.append(
            dict(
                id=row["id"],
                question=row["question"],
                answer=row["answer"],
                **grade(tok, ids, row["answer"], False),
                **stats,
                overflow=False,
            )
        )
    total = offset + record["tokens"]
    summary = summarize(rows)
    record.update(
        sample_accuracy=summary["accuracy"],
        sample_padding=summary["padding_rate"],
        sample_completion=summary["completion"],
        sample_eos=summary["eos_rate"],
    )
    save_json(
        root / "samples" / f"{total:07d}.json",
        dict(
            total_tokens=total,
            checkpoint=str(checkpoint.relative_to(root)),
            sha256=digest(checkpoint),
            training=record,
            validation=summary,
            rows=rows,
        ),
    )
    print(
        "validation",
        total,
        ascii([(r["question"], r["output"]) for r in rows]),
        flush=True,
    )


def run(root: Path, resume: bool):
    m, c = config("configs/pilot.toml")
    if c.tokens != 1_000_000 or c.checkpoint_tokens != 100_000:
        raise ValueError(
            "this experiment is limited to exactly 1M tokens in 100K intervals"
        )
    seed_all(c.seed)
    torch.set_num_threads(2)
    data = root / "data"
    if not (data / "manifest.json").exists():
        generate(data, 20000, 180, 29)
    fingerprint = check_data(data, "train", "validation")
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    validation = read(data, "validation")
    rows = read(data, "train")
    info = {stage: distribution(tok, rows, stage) for stage in ("pretrain", "sft")}
    save_json(root / "distribution.json", info)
    print("Data", fingerprint, ascii(info), flush=True)
    init = None
    start = time.perf_counter()
    for stage, offset, tokens, lr in [
        ("pretrain", 0, 600000, c.lr),
        ("sft", 600000, 400000, 0.00015),
    ]:
        folder = root / stage
        settings = replace(c, stage=stage, tokens=tokens, lr=lr)
        continuing = resume and (folder / "last.pt").exists()

        def monitor(model, record, checkpoint):
            sample(model, tok, validation[:9], record, checkpoint, root, offset)

        train(
            m,
            settings,
            data,
            folder,
            "cuda",
            init=None if continuing else init,
            resume=continuing,
            on_checkpoint=monitor,
        )
        init = folder / "last.pt"
    print(
        "All training stages complete. Invocation seconds:",
        time.perf_counter() - start,
        flush=True,
    )
    sample_files = [
        root / "samples" / f"{i:07d}.json" for i in range(100000, 1000001, 100000)
    ]
    if not all(p.exists() for p in sample_files):
        raise RuntimeError("missing checkpoint sample")
    args = dict(
        checkpoint=init,
        data=data,
        device="cuda",
        budget=BUDGET,
        reasoning=False,
        commit=COMMIT,
    )
    lock = root / "calibration/policy.json"
    if not resume or not lock.exists():
        benchmark(
            out=lock.parent,
            split="validation",
            limit=18,
            calibrate=True,
            pilot=True,
            **args,
        )
    print(
        "Selected on validation", json.loads(lock.read_text())["selected"], flush=True
    )
    scores = benchmark(
        out=root / "heldout", split="test", limit=45, policy_file=lock, **args
    )
    print(json.dumps(scores), flush=True)
    report([root / "heldout"], root / "figures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/pilot-1m"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.out, args.resume)
