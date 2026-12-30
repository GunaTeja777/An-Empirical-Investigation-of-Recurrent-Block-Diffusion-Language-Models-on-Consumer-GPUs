"""A fixed exposure replay of the eight-example memorization check, crossing only CE/DUO."""

import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import time
import tomllib

import torch
from tokenizers import Tokenizer
from data.tokenize import encode
from evaluation.arithmetic import generate
from experiments.baseline import model_for, scalar_loss
from experiments.corruption import fixed_examples, optimizer, step
from minibasil.runtime import digest, hardware, save_json, seed_all, sync


def fingerprint(model) -> str:
    h = hashlib.sha256()
    for param in model.parameters():
        h.update(param.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run(root: Path) -> None:
    original = Path("runs/baseline/memorize/model.pt")
    source = Path("runs/arithmetic/data/single/tokenizer.json")
    if (
        digest(source)
        != tomllib.loads(Path("configs/baseline.toml").read_text())["tokenizer"]
    ):
        raise ValueError("wrong tokenizer")
    torch.set_num_threads(2)
    tok = Tokenizer.from_file(str(source))
    rows = fixed_examples()
    pairs = [encode(tok, r, 8, "sft") for r in rows] * 2
    if any(len(ids) != 24 or prefix != 16 for ids, prefix in pairs):
        raise ValueError("unexpected format")
    root.mkdir(parents=True, exist_ok=False)
    save_json(
        root / "protocol.json",
        dict(
            hardware=hardware(),
            examples=rows,
            tokenizer=digest(source),
            lr=0.0004,
            clip=10,
            steps=75,
            batch=16,
            tokens_per_fit=28800,
            seeds=[321, 322],
        ),
    )
    summary = {}
    for seed in (321, 322):
        init = None
        for family in ("ce", "duo"):
            net = model_for(family, dict(seed=seed))
            signature = fingerprint(net)
            if init is not None and signature != init:
                raise RuntimeError("initial weights differ")
            init = signature
            opt = optimizer(net, 0.0004)
            records, curve = [], []
            seconds = 0.0
            torch.cuda.reset_peak_memory_stats()
            key = f"{seed}-{family}"
            for i in range(1, 76):
                seed_all(seed * 1000 + i)
                net.train()
                sync("cuda")
                start = time.perf_counter()
                records.append(step(net, opt, scalar_loss(net, pairs, family), 10.0))
                sync("cuda")
                seconds += time.perf_counter() - start
                if i % 25:
                    continue
                batched = [generate(net, tok, rows, j, "bf16") for j in (91, 92, 93)]
                hits = sum(row["correct"] for b in batched for row in b["rows"])
                curve.append(
                    dict(
                        step=i,
                        batched=batched,
                        hits=hits,
                        loss=sum(r["loss"] for r in records[-25:]) / 25,
                    )
                )
                print(key, i, curve[-1]["loss"], hits, flush=True)
            native = [
                generate(net, tok, rows, j * 100, "bf16", reference=True)
                for j in (91, 92, 93)
            ]
            verified = sum(row["correct"] for b in native for row in b["rows"])
            replay = None
            if seed == 321 and family == "ce" and original.exists():
                reference = torch.load(original, weights_only=True, map_location="cpu")[
                    "weights"
                ]
                replay = all(
                    torch.equal(v.cpu(), reference[k])
                    for k, v in net.state_dict().items()
                )
                del reference
            summary[key] = dict(
                initial=signature,
                batched_hits=[x["hits"] for x in curve],
                stock_hits=verified,
                passed=verified >= 23,
                replay_identical=replay,
                seconds=seconds,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                clipped=sum(r["grad_norm"] > 10 for r in records),
            )
            print(key, summary[key], flush=True)
            save_json(
                root / key / "metrics.json",
                dict(records=records, curve=curve, native=native),
            )
            torch.save(
                dict(weights=net.state_dict(), model=asdict(net.cfg), step=75),
                root / key / "step75.pt",
            )
            save_json(root / "summary.json", summary)
            del opt, net


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/paired-fit"))
    run(p.parse_args().root)
