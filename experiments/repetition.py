"""Fixed-budget DUO development check: vary coverage, match every target token."""

import argparse
from collections import defaultdict
from itertools import combinations_with_replacement
import json
from pathlib import Path
import random
import tomllib

from tokenizers import Tokenizer
import torch

from data.graded import carry
from data.synthetic import problem, verify
from data.tokenize import encode
from evaluation.arithmetic import probe, summarize
from experiments.baseline import fit
from minibasil.runtime import digest, hardware, save_json
from scripts.baseline_report import dependence, metrics
from training.train import load_model


def reserved_ids(runs: Path) -> set[str]:
    """Read only identifiers from older holdouts, never score on them."""
    ids = set()
    for folder, parts in (
        (
            "pilot-1m/data",
            ("validation", "test", "ood_range", "ood_template", "ood_composition"),
        ),
        ("baseline/graded", ("validation", "test", "ood_range", "ood_template")),
        ("arithmetic/data/no_carry", ("validation", "test")),
    ):
        for part in parts:
            source = runs / folder / (part + ".jsonl")
            ids.update(
                json.loads(line)["id"]
                for line in source.read_text(encoding="utf8").splitlines()
            )
    return ids


def build(excluded: set[str], seed: int = 1230):
    """Choose disjoint, nested training sets and a common seen-sum validation panel."""
    rng = random.Random(seed)
    bank = defaultdict(list)
    for a, b in combinations_with_replacement(range(10, 100), 2):
        if carry(a, b):
            continue
        if rng.getrandbits(1):
            a, b = b, a
        r = dict(problem("add", a, b, 1, 1), level="add2_easy", reasoning=False)
        if r["id"] not in excluded:
            bank[r["answer"]].append(r)
    candidates = []
    for pool in bank.values():
        rng.shuffle(pool)
        candidates.extend([pool[i : i + 8] for i in range(0, len(pool) - 7, 8)])
    rng.shuffle(candidates)
    groups = candidates[:64]
    train = {r["id"] for g in groups for r in g}
    sums = {g[0]["answer"] for g in groups}
    remaining = [r for s in sorted(sums) for r in bank[s] if r["id"] not in train]
    if len(train) != 512 or len(remaining) < 128:
        raise ValueError("not enough disjoint pairs; check historical splits")
    val = rng.sample(remaining, 128)
    if not all(verify(r) for r in [*val, *(x for group in groups for x in group)]):
        raise ValueError("invalid arithmetic")
    return groups, val


def schedule(groups: list, seed: int) -> list[tuple[int, int]]:
    """Every 16 updates complete one pass over all 512 pairs in the diverse arm."""
    rng = random.Random(seed)
    order = [(i, j) for i in range(len(groups)) for j in range(8)]
    return [slot for _ in range(8) for slot in rng.sample(order, len(order))]


def run(out: Path) -> None:
    runs = Path("runs")
    cfg = tomllib.loads(Path("configs/baseline.toml").read_text())
    tokfile = runs / "arithmetic/data/single/tokenizer.json"
    choice = json.loads((runs / "baseline/sweep/selection.json").read_text())
    if choice["diffusion"] != "duo" or choice["rates"]["duo"] != 0.0008:
        raise ValueError("prior validation selection changed")
    if (
        digest(tokfile) != cfg["tokenizer"]
        or cfg["batch"] != 32
        or cfg["milestones"] != [16, 32, 64, 128]
    ):
        raise ValueError("expected the recorded baseline budget and tokenizer")
    tok = Tokenizer.from_file(str(tokfile))
    torch.set_num_threads(2)
    groups, val = build(reserved_ids(runs))
    shared = [g[0] for g in groups]
    rows = [r for g in groups for r in g] + val
    pairs = {r["id"]: encode(tok, r, 8, "sft") for r in rows}
    if len(pairs) != 640 or any(len(x) != 24 or n != 16 for x, n in pairs.values()):
        raise ValueError("alignment or overlap")
    for group in groups:
        if len({tuple(pairs[r["id"]][0][16:]) for r in group}) != 1:
            raise ValueError("unmatched target tokens")
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "panels.json", dict(groups=groups, validation=val))
    cfg.update(select_step=128)
    seeds = [42, 43]
    save_json(
        out / "protocol.json",
        dict(
            settings={
                k: v for k, v in cfg.items() if k not in ("seed", "rates", "data_seed")
            },
            hardware=hardware(),
            seeds=seeds,
            lr=0.0008,
            data_seed=1230,
            family="duo",
            panels=digest(out / "panels.json"),
        ),
    )
    summary = {}
    for seed in seeds:
        order = schedule(groups, seed)
        save_json(out / f"schedule-{seed}.json", order)
        for size in (64, 512):
            key = f"duo-{seed}-{size}"
            path = out / key
            encoded = dict(
                train=[
                    pairs[groups[i][0 if size == 64 else j]["id"]] for i, j in order
                ],
                validation=[pairs[r["id"]] for r in val],
            )
            # fit uses encoded for optimization and data for generation panels only.
            fit(
                path,
                "duo",
                0.0008,
                dict(cfg, seed=seed),
                tok,
                dict(train=shared, validation=val),
                encoded,
            )
            curve = []
            for i in cfg["milestones"]:
                entry = json.loads(
                    (path / f"curve-{i}.json").read_text(encoding="utf8")
                )
                record = {
                    k: v
                    for k, v in entry.items()
                    if k not in ("train", "validation", "model")
                }
                record.update(
                    shared=metrics(entry["train"], shared),
                    validation=metrics(entry["validation"], val),
                    rotated=dependence({"add2_easy": entry["validation"]["rows"]}),
                )
                curve.append(record)
            summary[key] = curve
            save_json(out / "summary.json", summary)


def inspect(out: Path) -> None:
    """Read-only checkpoint diagnostics. Match the evaluation batching and initial draws."""
    protocol = json.loads((out / "protocol.json").read_text())
    tokfile = Path("runs/arithmetic/data/single/tokenizer.json")
    if (
        digest(tokfile) != protocol["settings"]["tokenizer"]
        or digest(out / "panels.json") != protocol["panels"]
    ):
        raise ValueError("changed panels or tokenizer")
    tok = Tokenizer.from_file(str(tokfile))
    panel = json.loads((out / "panels.json").read_text())
    torch.set_num_threads(2)
    results = {}
    for seed in protocol["seeds"]:
        for size in (64, 512):
            key = f"duo-{seed}-{size}"
            path = out / key
            model, _ = load_model(path / "step128.pt", "cuda")
            curve = json.loads((path / "curve-128.json").read_text(encoding="utf8"))
            results[key] = {}
            for split, rows in (
                ("train", [g[0] for g in panel["groups"]]),
                ("validation", panel["validation"]),
            ):
                item = {}
                for name, t, shift in (
                    ("partial", 0.5, False),
                    ("uniform", 1.0, False),
                    ("shuffled", 1.0, True),
                ):
                    parts = [
                        probe(model, tok, rows[i : i + 32], "bf16", t, 18600 + i, shift)
                        for i in range(0, len(rows), 32)
                    ]
                    answers = [r for p in parts for r in p["answers"]]
                    item[name] = dict(
                        **metrics(summarize(answers), rows),
                        digit_ids=[x for p in parts for x in p["digit_ids"]],
                        counts={
                            region: {
                                k: sum(p[region][k] for p in parts)
                                for k in ("hits", "n")
                            }
                            for region in ("all", "changed", "retained")
                        },
                        outputs=[r["output"] for r in answers],
                    )
                ids = item["uniform"]["digit_ids"]
                item["changed_argmax_slots"] = sum(
                    a != b
                    for a, b in zip(ids, item["shuffled"]["digit_ids"], strict=True)
                )
                item["native_two_digit"] = sum(
                    r["complete"] and len(r["prediction"]) == 2
                    for r in curve[split]["rows"]
                )
                results[key][split] = item
            del model
    save_json(out / "noise.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/repetition"))
    parser.add_argument(
        "--inspect", action="store_true", help="only probe existing checkpoints"
    )
    args = parser.parse_args()
    if args.inspect:
        inspect(args.root)
    else:
        run(args.root)
