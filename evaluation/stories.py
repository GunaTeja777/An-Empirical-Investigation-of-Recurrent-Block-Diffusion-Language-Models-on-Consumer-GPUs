"""TinyStories held-out next-block diagnostics and native greedy generation."""

from collections import Counter
import math
from statistics import mean
from time import perf_counter

import torch
from torch.nn import functional as F

from data.tokenize import SPECIAL
from minibasil.diffusion.duo import corrupt, schedule
from minibasil.inference.decode import decode, live_inputs
from minibasil.runtime import amp, seed_all, sync


def ngrams(ids, n):
    return list(zip(*(ids[j:] for j in range(n))))


def training_stats(rows):
    counts = Counter(x for r in rows for x in r["ids"][8:])
    bigrams = {pair for r in rows for pair in ngrams(r["ids"], 2)}
    return counts, bigrams


def quality(ids: list[int], support: set) -> dict:
    pairs, triples = ngrams(ids, 2), ngrams(ids, 3)
    return dict(
        ordinary=sum(i >= len(SPECIAL) for i in ids),
        distinct2=len(set(pairs)) / max(1, len(pairs)),
        repeat3=1 - len(set(triples)) / len(triples) if triples else 0.0,
        supported=sum(x in support for x in pairs) / max(1, len(pairs)),
    )


def average(rows):
    return {k: mean(x[k] for x in rows) for k in rows[0]}


def ready(report: dict) -> bool:
    if "uniform" not in report["probe"]:
        return False
    p = report["probe"]
    q = report["generation"]["quality"]
    ref = report["generation"]["reference"]
    return (
        p["uniform"]["nll"] < p["unigram_nll"]
        and p["mismatched"]["nll"] - p["uniform"]["nll"] >= 0.05
        and q["repeat3"] <= 0.2
        and q["distinct2"] >= 0.65
        and q["ordinary"] >= 20
        and q["supported"] >= 0.75 * ref["supported"]
    )


@torch.no_grad()
def next_block(
    model,
    ids: torch.Tensor,
    counts: Counter,
    prefix: int = 32,
    mode: str = "bf16",
    *,
    seed: int = 706,
    per_story: bool = False,
):
    """AR is teacher forced. Diffusion probes never include a clean same-block stream."""
    model.eval()
    device = ids.device.type
    ctx = ids[:, :prefix]
    y = ids[:, prefix : prefix + 8]
    total = sum(counts.values()) + 0.1 * model.cfg.vocab
    result = {
        "unigram_nll": mean(
            -math.log((counts[t] + 0.1) / total) for t in y.flatten().tolist()
        )
    }

    def measure(label, logits, noisy=None):
        loss = F.cross_entropy(
            logits.float().flatten(0, 1), y.flatten(), reduction="none"
        ).view_as(y)
        hits = logits.argmax(-1) == y
        stats = dict(
            nll=float(loss.mean()),
            accuracy=float(hits.float().mean()),
            first_nll=float(loss[:, 0].mean()),
            first_accuracy=float(hits[:, 0].float().mean()),
        )
        if per_story:
            stats["story_nll"] = loss.mean(1).tolist()
        if noisy is not None:
            for k, mask in (("retained", noisy == y), ("changed", noisy != y)):
                stats[k] = dict(n=int(mask.sum()), hits=int((hits & mask).sum()))
        result[label] = stats

    for label in (
        ("uniform", "mismatched", "half")
        if model.cfg.diffusion
        else ("teacher", "mismatched")
    ):
        seed_all(seed)
        prefix_ids = ctx.roll(1, 0) if label == "mismatched" else ctx
        with amp(device, mode):
            if model.cfg.diffusion:
                if label == "half":
                    a, _ = schedule(torch.full_like(y, 0.5, dtype=torch.float32))
                    noise = corrupt(y, a, model.cfg.vocab)
                else:
                    noise = torch.randint_like(y, model.cfg.vocab)
                x = torch.cat((prefix_ids, noise), 1)
                z = model(
                    x,
                    loops=model.cfg.depth,
                    **live_inputs(x, 8, 4 if label == "half" else 8),
                ).logits
                measure(label, z, noise)
            else:
                x = torch.cat((prefix_ids, y[:, :-1]), 1)
                measure(label, model(x, loops=1, tail=8).logits)
    return result


@torch.no_grad()
def generations(model, tok, rows, support, cfg, depth: int, policy=None, mode="bf16"):
    """Stock batch-one decoding. Wall time includes decode bookkeeping and device sync."""
    device = next(model.parameters()).device.type
    model.eval()
    n, budget = cfg["prefix"], cfg["continuation"]
    outputs = []
    for i, row in enumerate(rows):
        prompt = row["ids"][:n]
        gold = row["ids"][n : n + budget]
        seed_all(4500 + i)
        sync(device)
        start = perf_counter()
        ids, stats = decode(
            model, prompt, budget, depth, mode, policy, commit=cfg["commit"]
        )
        sync(device)
        stats["wall_seconds"] = perf_counter() - start
        outputs.append(
            dict(
                id=row["id"],
                generated=tok.decode(ids, skip_special_tokens=False),
                prompt=tok.decode(prompt),
                reference_text=tok.decode(gold),
                ids=ids,
                quality=quality(ids, support),
                reference=quality(gold, support),
                stats=stats,
            )
        )
    totals = {k: sum(x["stats"][k] for x in outputs) for k in outputs[0]["stats"]}
    return dict(
        quality=average([x["quality"] for x in outputs]),
        reference=average([x["reference"] for x in outputs]),
        totals=totals,
        loops_per_pass=totals["loops"] / totals["passes"],
        tokens_s=totals["tokens"] / totals["wall_seconds"],
        rows=outputs,
    )
