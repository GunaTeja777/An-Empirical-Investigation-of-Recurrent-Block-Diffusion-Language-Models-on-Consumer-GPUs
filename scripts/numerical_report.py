"""Verify the numerical experiment and analyze paired outcomes without fitting."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import random


def read(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def lines(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def diversity(rows: list[dict], test: list[dict], seed: int, c: dict) -> dict:
    # Reconstruct the exact paired draws and verify against their saved fingerprint.
    rng = random.Random(seed)
    choices = []
    for row in rows:
        a, b = row["args"][:2]
        choices.append((row["question"], f"Compute {b}+{a}."))
    samples = [
        [rng.choice(rng.choice(choices)) for _ in range(c["batch"])]
        for _ in range(c["steps"])
    ]
    counts = Counter(q for batch in samples for q in batch)
    exposure = [sum(counts[q] for q in set(orientations)) for orientations in choices]
    support = Counter(r["answer"] for r in rows)
    training = {r["id"] for r in rows}
    if training & {r["id"] for r in test}:
        raise ValueError("test overlap")
    return dict(
        schedule=hashlib.sha256(json.dumps(samples).encode()).hexdigest(),
        unique_ordered=len(counts),
        seen_pairs=sum(v > 0 for v in exposure),
        min_draws=min(exposure),
        max_draws=max(exposure),
        median_draws=median(exposure),
        distinct_sums=len(support),
        singleton_sums=sum(n == 1 for n in support.values()),
        test_singleton=sum(support[r["answer"]] == 1 for r in test),
    )


def optimization(steps):
    out = []
    for i in range(0, len(steps), 25):
        w = steps[i : i + 25]
        cos = [r["cosine"] for r in w if r["cosine"] is not None]
        out.append(
            dict(
                step=w[-1]["step"],
                **{
                    k: mean(r[k] for r in w)
                    for k in (
                        "ce",
                        "mse",
                        "weighted_mse",
                        "ce_embedding_norm",
                        "aux_embedding_norm",
                    )
                },
                clipped=sum(r["grad_norm"] > 1 for r in w),
                mean_cosine=mean(cos) if cos else None,
                opposing=sum(x < 0 for x in cos),
                validation={
                    k: v for k, v in w[-1]["validation"].items() if k != "sample"
                },
            )
        )
    return out


def stats(s):
    output = {k: v for k, v in s.items() if k not in ("rows", "interventions")}
    rows = s["rows"]
    output["correct"] = sum(r["correct"] for r in rows)
    output["unique_outputs"] = len(set(r["output"] for r in rows))
    output["reg_correct_native_wrong"] = sum(
        r["reg_correct"] and not r["correct"] for r in rows
    )
    output["correct_units_digit"] = sum(
        r["complete"] and r["prediction"][-1:] == r["answer"][-1:] for r in rows
    )
    output["by_answer_length"] = {}
    for length in (1, 2):
        sub = [r for r in rows if len(r["answer"]) == length]
        output["by_answer_length"][length] = dict(
            n=len(sub),
            correct=sum(r["correct"] for r in sub),
            reg_correct=sum(r["reg_correct"] for r in sub),
            matched_length=sum(
                r["complete"] and len(r["prediction"]) == length for r in sub
            ),
            dominant=Counter(r["output"] for r in sub).most_common(1),
        )
    return output


def paired_uncertainty(pairs_by_seed):
    """Average seeds within question, resample questions, never individual seed rows."""
    rng = random.Random(97)
    output = {}
    for key in ("correct", "reg_correct", "absolute_error"):
        effects = [
            mean(b[key] - a[key] for a, b in group)
            for group in zip(*pairs_by_seed, strict=True)
        ]
        # Equal strata, as in the partition design.
        strata = [
            [
                effect
                for (a, _), effect in zip(pairs_by_seed[0], effects)
                if len(a["answer"]) == size
            ]
            for size in (1, 2)
        ]
        if list(map(len, strata)) != [5, 5]:
            raise ValueError("expected five questions per answer length")
        samples = sorted(
            mean(rng.choices(strata[0], k=5) + rng.choices(strata[1], k=5))
            for _ in range(4000)
        )
        output[key] = dict(
            joint_minus_control=mean(effects),
            question_bootstrap95=[samples[100], samples[3899]],
        )
    return output


def main(root: Path, data: Path):
    c = read(root / "protocol.json")["settings"]
    manifest = data / "manifest.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != c["data_sha256"]:
        raise ValueError("data changed")
    for name, expected in read(manifest)["sha256"].items():
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != expected:
            raise ValueError(name)
    splits = {s: lines(data / (s + ".jsonl")) for s in ("train", "validation", "test")}
    results = {}
    pairs_by_seed = []
    for seed in c["seeds"]:
        run = diversity(splits["train"], splits["test"], seed, c)
        paired = {}
        for arm in ("control", "joint"):
            folder = root / f"{seed}-{arm}"
            fit = read(folder / "fit.json")
            steps = lines(folder / "steps.jsonl")
            m = read(folder / "metrics.json")
            if (
                fit["settings"] != c
                or fit["schedule"] != run["schedule"]
                or fit["tokens"] != 19200
                or [s["tokens"] for s in steps] != list(range(192, 19201, 192))
            ):
                raise ValueError("budget or schedule mismatch")
            for part, rows in splits.items():
                if [(r["id"], r["answer"]) for r in rows] != [
                    (r["id"], r["answer"]) for r in m[part]["rows"]
                ]:
                    raise ValueError("unmatched questions")
            paired[arm] = m["test"]["rows"]
            run[arm] = dict(
                optimization=optimization(steps),
                peak_mib=fit["peak_mib"],
                seconds=fit["seconds"],
                **{part: stats(m[part]) for part in splits},
            )
        pairs = list(zip(paired["control"], paired["joint"]))
        pairs_by_seed.append(pairs)
        run["paired"] = dict(
            gains=sum(b["correct"] and not a["correct"] for a, b in pairs),
            losses=sum(a["correct"] and not b["correct"] for a, b in pairs),
            same_output=sum(a["output"] == b["output"] for a, b in pairs),
        )
        results[seed] = run
    gate = all(
        r["joint"]["test"]["correct"] >= 9
        and r["joint"]["validation"]["correct"] >= 9
        and r["paired"]["gains"] > r["paired"]["losses"]
        for r in results.values()
    )
    out = dict(
        total_tokens=76800,
        gate=gate,
        runs=results,
        effects=paired_uncertainty(pairs_by_seed),
    )
    (root / "summary.json").write_text(
        json.dumps(out, allow_nan=False, indent=2), encoding="utf8"
    )
    print("advance:", gate)
    for seed, r in results.items():
        for arm in ("control", "joint"):
            t = r[arm]["test"]
            print(
                seed,
                arm,
                "EM/digit/reg/MAE",
                t["exact"],
                t["digit_accuracy"],
                t["reg_exact"],
                t["mae"],
                t["sensitivity"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/numerical"))
    p.add_argument("--data", type=Path, default=Path("runs/arithmetic/data/single"))
    args = p.parse_args()
    main(args.root, args.data)
