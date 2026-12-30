"""Audit the paired training schedules and estimate conditional uncertainty on validation."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from statistics import mean

from scripts.baseline_report import read, metrics


def paired_interval(deltas: list[float]) -> dict:
    """One delta per question, averaged over training seeds before resampling."""
    rng = random.Random(1230)
    n = len(deltas)
    draws = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(10000))
    return dict(delta=mean(deltas), bootstrap95=[draws[249], draws[9749]])


def report(root: Path):
    protocol = read(root / "protocol.json")
    panel = root / "panels.json"
    if hashlib.sha256(panel.read_bytes()).hexdigest() != protocol["panels"]:
        raise ValueError("question panels have changed")
    data = read(panel)
    groups, val = data["groups"], data["validation"]
    shared = [g[0] for g in groups]
    all_ids = {r["id"] for group in groups for r in group}
    counts = Counter(r["answer"] for r in shared)
    if (
        len(all_ids) != 512
        or len(shared) != 64
        or len(val) != 128
        or len(all_ids.union(r["id"] for r in val)) != 640
        or not all(r["answer"] in counts for r in val)
        or any(len({r["answer"] for r in g}) != 1 for g in groups)
    ):
        raise ValueError("invalid repetition or validation panels")
    seeds = protocol["seeds"]
    fits = read(root / "summary.json")
    total_seconds = 0.0
    total_tokens = 0
    hits = {}
    for seed in seeds:
        order = read(root / f"schedule-{seed}.json")
        if Counter(map(tuple, order)) != Counter(
            {(i, j): 8 for i in range(64) for j in range(8)}
        ):
            raise ValueError("unmatched exposures")
        for size in (64, 512):
            key = f"duo-{seed}-{size}"
            row = read(root / key / "curve-128.json")
            last = fits[key][-1]
            if (
                row["tokens"] != 98304
                or row["parameters"] != 14896768
                or row["family"] != "duo"
                or row["lr"] != 0.0008
            ):
                raise ValueError("unexpected protocol")
            total_seconds += row["seconds"]
            total_tokens += row["tokens"]
            for split, panel_rows, metric in (
                ("train", shared, "shared"),
                ("validation", val, "validation"),
            ):
                scores = row[split]
                expected = metrics(scores, panel_rows)
                # JSON stores Counter.most_common tuples as arrays.
                expected["common"] = [list(pair) for pair in expected["common"]]
                if expected != last[metric]:
                    raise ValueError("metric mismatch")
                hits[split, seed, size] = [r["correct"] for r in scores["rows"]]
    differences = {}
    for split, rows in (("train", shared), ("validation", val)):
        differences[split] = paired_interval(
            [
                mean(hits[split, s, 512][i] - hits[split, s, 64][i] for s in seeds)
                for i in range(len(rows))
            ]
        )
    # Ties use the numerically smallest sum, never a validation-selected constant.
    constant = min(counts, key=lambda a: (-counts[a], int(a)))
    return dict(
        aligned_tokens=total_tokens,
        seconds=total_seconds,
        train_sums=len(counts),
        validation_sums=len({r["answer"] for r in val}),
        train_mode=constant,
        tied_modes=sum(n == max(counts.values()) for n in counts.values()),
        constant_validation_hits=sum(r["answer"] == constant for r in val),
        difference_512_minus_64=differences,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/repetition"))
    root = parser.parse_args().root
    summary = json.dumps(report(root), indent=2, allow_nan=False)
    (root / "paired.json").write_text(summary, encoding="utf8")
    print(summary)
