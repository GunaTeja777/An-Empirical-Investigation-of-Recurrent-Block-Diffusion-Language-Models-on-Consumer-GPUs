"""Verified, difficulty-stratified arithmetic. One full, balanced training pass."""

from collections import Counter
import json
from pathlib import Path
import random

from data.synthetic import problem, verify
from data.tokenize import encode
from minibasil.runtime import save_json, digest

LEVELS = (
    "add2_easy",
    "add2_carry",
    "sub2_easy",
    "sub2_borrow",
    "mul2",
    "div2",
    "add3_easy",
    "add3_carry",
)
SIZES = {
    "train": 512,
    "validation": 16,
    "test": 32,
    "ood_range": 16,
    "ood_template": 16,
}


def carry(a: int, b: int) -> bool:
    while a or b:
        if a % 10 + b % 10 >= 10:
            return True
        a //= 10
        b //= 10
    return False


def sample(level: str, part: str, rng: random.Random) -> dict | None:
    outside = part == "ood_range"
    kind = {"add": "add", "sub": "subtract", "mul": "multiply", "div": "divide"}[
        level[:3]
    ]
    width = 3 if level.startswith("add3") else 2
    if outside:
        width = 4 if kind == "add" else 3
    a, b = [rng.randint(10 ** (width - 1), 10**width - 1) for _ in range(2)]
    if kind == "add" and carry(a, b) != level.endswith("carry"):
        return None
    if kind == "subtract":
        a, b = max(a, b), min(a, b)
        if (
            a % 10 < b % 10 or (width == 3 and a // 10 % 10 < b // 10 % 10)
        ) != level.endswith("borrow"):
            return None
    return dict(
        problem(kind, a, b, 1, 1, alternate=part == "ood_template"),
        split=part,
        level=level,
        reasoning=False,
    )


def generate(root: Path, tok, seed: int = 1701) -> dict:
    root.mkdir(parents=True, exist_ok=False)
    seen = set()
    questions = set()
    meta = {}
    for part, count in SIZES.items():
        buckets = []
        for level in LEVELS:
            rng = random.Random(f"{seed}/{part}/{level}")
            rows = []
            for _ in range(50000):
                row = sample(level, part, rng)
                if not row or row["id"] in seen or row["question"] in questions:
                    continue
                if not verify(row):
                    raise ValueError("verification failed")
                ids, n = encode(tok, row, 8, "sft")
                if len(ids) - n != 8 or (part != "ood_template" and n != 16):
                    raise ValueError(f"unexpected alignment: {row['question']} {n}")
                seen.add(row["id"])
                questions.add(row["question"])
                rows.append(row)
                if len(rows) == count:
                    break
            if len(rows) != count:
                raise ValueError(f"exhausted {part}/{level}")
            buckets.append(rows)
        # Each consecutive group of eight has one question of every difficulty.
        ordered = [r for group in zip(*buckets, strict=True) for r in group]
        file = root / (part + ".jsonl")
        file.write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in ordered),
            encoding="utf8",
        )
        meta[part] = dict(
            rows=len(ordered),
            sha256=digest(file),
            levels=Counter(r["level"] for r in ordered),
        )
    save_json(root / "manifest.json", dict(seed=seed, splits=meta))
    return meta
