"""Additional single-digit splits and exactly balanced sum cycles."""

from collections import defaultdict
import random
from data.curriculum import single
from data.synthetic import problem
from experiments.arithmetic import reversed_pair


def partition(seed: int) -> dict[str, list[dict]]:
    rng = random.Random(f"orientation-{seed}")
    groups = {}
    for name, pairs in single(seed).items():
        rows = []
        for a, b in pairs:
            if rng.getrandbits(1):
                a, b = b, a
            rows.append(dict(problem("add", a, b, 1, 1), reasoning=False, split=name))
        groups[name] = rows
    return groups


def balanced(train: list[dict], seed: int, steps: int, batch: int) -> list[list[dict]]:
    rng = random.Random(seed)
    by_sum = defaultdict(list)
    for r in train:
        if r["split"] != "train":
            raise ValueError("training only")
        by_sum[int(r["answer"])].append(r)
    if set(by_sum) != set(range(19)):
        raise ValueError("need all single-digit sums")
    draws = []
    pools = defaultdict(list)
    while len(draws) < steps * batch:
        order = list(range(19))
        rng.shuffle(order)
        for y in order:
            if not pools[y]:
                pools[y] = by_sum[y].copy()
                rng.shuffle(pools[y])
            example = pools[y].pop()
            draws.append(reversed_pair(example) if rng.getrandbits(1) else example)
    return [draws[i : i + batch] for i in range(0, steps * batch, batch)]
