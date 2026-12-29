"""Disjoint operand-pair curriculum; reuse the pilot's train-only tokenizer."""

from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path
import json
import random
import shutil
from data.synthetic import problem, read, SPLITS
from minibasil.runtime import check_data, digest, save_json

LEVELS = (
    "single",
    "no_carry",
    "carry",
    "three",
    "subtract",
    "multiply",
    "divide",
    "multi",
)
PARTS = ("train", "validation", "test")


def single(seed: int) -> dict[str, list]:
    """Stratify each held split by answer length; reserve all 19 sums for train coverage."""
    rng = random.Random(seed)
    pairs = list(combinations_with_replacement(range(10), 2))
    available = Counter(a + b for a, b in pairs)
    rng.shuffle(pairs)
    sets = {k: [] for k in PARTS}
    for part in ("validation", "test"):
        for carry in (False, True):
            for _ in range(5):
                pair = next(
                    (a, b)
                    for a, b in pairs
                    if (a + b >= 10) == carry
                    and available[a + b] > 1
                    and (a, b) not in {(2, 3), (3, 4)}
                )
                pairs.remove(pair)
                available[sum(pair)] -= 1
                sets[part].append(pair)
        rng.shuffle(sets[part])
    sets["train"] = pairs
    return sets


def generate(root: Path, pilot: Path, seed: int = 73, size: int = 640) -> None:
    if size < 10 or size > 900:
        raise ValueError("use 10 to 900 training pairs per harder level")
    original = pilot / "data"
    fingerprint = check_data(original, *SPLITS)
    seen = {r["id"] for part in SPLITS for r in read(original, part)}
    root.mkdir(parents=True, exist_ok=False)
    one = single(seed)
    for level in LEVELS:
        rng = random.Random(f"{seed}:{level}")
        path = root / level
        path.mkdir()
        shutil.copyfile(original / "tokenizer.json", path / "tokenizer.json")
        counts = {}
        for part in PARTS:
            rows = []
            n = (
                len(one[part])
                if level == "single"
                else size
                if part == "train"
                else size // 8
            )
            while len(rows) < n:
                kind = "add" if level in LEVELS[:4] else level
                if level == "single":
                    a, b = one[part][len(rows)]
                else:
                    lo, hi = (100, 999) if level == "three" else (10, 99)
                    a, b = rng.randint(lo, hi), rng.randint(lo, hi)
                    carry = a % 10 + b % 10 >= 10 or a + b >= 100
                    if level in ("carry", "no_carry") and carry != (level == "carry"):
                        continue
                if kind in ("add", "multiply") and rng.getrandbits(1):
                    a, b = b, a
                c, d = (
                    (rng.randint(2, 9), rng.randint(1, 20))
                    if kind == "multi"
                    else (1, 1)
                )
                row = problem(kind, a, b, c, d)
                if row["id"] in seen:
                    if level == "single":
                        raise ValueError(
                            "pilot contains a single-digit task; redesign partition"
                        )
                    continue
                seen.add(row["id"])
                rows.append(dict(**row, reasoning=False, split=part))
            counts[part] = len(rows)
            (path / f"{part}.jsonl").write_text(
                "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows),
                encoding="utf8",
            )
        save_json(
            path / "manifest.json",
            dict(
                seed=seed,
                level=level,
                counts=counts,
                pilot=fingerprint,
                sha256={p.name: digest(p) for p in sorted(path.iterdir())},
            ),
        )
