"""Native four-loop generation and matched-noise operand interventions."""

import math
from statistics import mean
import torch
from tokenizers import Tokenizer

from data.synthetic import problem
from data.tokenize import prompt
from evaluation.arithmetic import result, summarize
from minibasil.inference.decode import decode
from minibasil.modeling.network import Transformer
from minibasil.runtime import amp, seed_all
from training.numerical import NumericalHead, Scaling, inputs


def interval(k: int, n: int) -> list[float]:
    """Two-sided 95% Clopper–Pearson reference interval (independent Bernoulli model)."""
    if not 0 <= k <= n or not n:
        raise ValueError("invalid counts")

    def lower(hits):
        if not hits:
            return 0.0
        lo, hi = 0.0, 1.0
        for _ in range(60):
            p = (lo + hi) / 2
            tail = sum(
                math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(hits, n + 1)
            )
            if tail < 0.025:
                lo = p
            else:
                hi = p
        return (lo + hi) / 2

    return [lower(k), 1 - lower(n - k)]


def neighbor(row: dict, axis: int, index: int) -> dict:
    a, b, *_ = row["args"]
    pair = [a, b]
    step = 1 if (index + axis) % 2 == 0 else -1
    if not 0 <= pair[axis] + step <= 9:
        step = -step
    pair[axis] += step
    return problem("add", *pair, 1, 1)


def contrast(original: dict, other: dict) -> dict:
    change = int(other["answer"]) - int(original["answer"])
    good = (
        original["complete"]
        and other["complete"]
        and all(r["prediction"].isdigit() for r in (original, other))
    )
    delta = int(other["prediction"]) - int(original["prediction"]) if good else None
    reg_delta = other["estimate"] - original["estimate"]
    return dict(
        question=original["question"],
        counterfactual=other["question"],
        before=original["output"],
        after=other["output"],
        expected=change,
        changed=original["output"] != other["output"],
        valid=good,
        delta=delta,
        correct_delta=delta == change,
        regression_delta=reg_delta,
        regression_direction=change * reg_delta > 0,
        regression_delta_error=abs(change - reg_delta),
    )


@torch.no_grad()
def assess(
    model: Transformer,
    head: NumericalHead,
    scaling: Scaling,
    tok: Tokenizer,
    rows: list[dict],
    intervene: bool,
) -> dict:
    device = next(model.parameters()).device.type
    mode = "bf16" if device == "cuda" else "fp32"
    model.eval()
    head.eval()

    def infer(r, seed):
        # Stock decoder runs first; it never receives a probe, estimate or answer.
        seed_all(seed)
        ids, _ = decode(model, prompt(tok, r, 8, False), 8, 4, mode, commit=2)
        record = result(tok, r, ids)
        seed_all(seed + 10000)
        with amp(device, mode):
            z = head(model, *inputs(tok, [r], device), joint=False)
        estimate = float(scaling.restore(z))
        record.update(
            estimate=estimate,
            reg_correct=round(estimate) == int(r["answer"]),
            absolute_error=abs(estimate - int(r["answer"])),
        )
        return record

    records = []
    changes = []
    for i, row in enumerate(rows):
        base = infer(row, 31000 + i)
        records.append(base)
        if intervene:
            for axis in (0, 1):
                other = infer(neighbor(row, axis, i), 31000 + i)
                changes.append(dict(axis=axis, **contrast(base, other)))
    report = summarize(records)
    report.update(
        reg_exact=mean(r["reg_correct"] for r in records),
        mae=mean(r["absolute_error"] for r in records),
        interval=interval(sum(r["correct"] for r in records), len(rows)),
    )
    if changes:
        report["sensitivity"] = {
            k: mean(r[k] for r in changes)
            for k in (
                "changed",
                "valid",
                "correct_delta",
                "regression_direction",
                "regression_delta_error",
            )
        }
        report["interventions"] = changes
    return report
