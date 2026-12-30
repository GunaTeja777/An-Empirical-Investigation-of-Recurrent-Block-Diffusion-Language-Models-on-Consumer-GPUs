"""Score held-out free commitments separately from label-assisted interventions."""

import numpy as np
import torch


def pool(rows: list[dict]) -> dict:
    return {k: torch.cat([x[k] for x in rows], dim=0).cpu() for k in rows[0]}


def paired(delta: torch.Tensor) -> dict:
    """Paired story bootstrap: 11 prefixes and 8 tokens stay together."""
    scores = delta.float().reshape(11, 64, 8).mean((0, 2)).numpy()
    rng = np.random.default_rng(293)
    sampled = rng.choice(scores, (10000, 64)).mean(1)
    return dict(
        delta=float(scores.mean()),
        interval=np.quantile(sampled, [0.025, 0.975]).tolist(),
    )


def metrics(data: dict, mask: torch.Tensor) -> dict | None:
    n = int(mask.sum())
    if not n:
        return None
    hit = data["hit"][mask].float()
    conf = data["confidence"][mask]
    idx = (conf * 20).long().clamp(max=19)
    bins = []
    ece = 0.0
    for i in idx.unique().tolist():
        select = idx == i
        diff = conf[select] - hit[select]
        ece += abs(float(diff.sum())) / n
        bins.append(
            dict(
                lower=i / 20,
                n=int(select.sum()),
                accuracy=float(hit[select].mean()),
                confidence=float(conf[select].mean()),
            )
        )
    return dict(
        n=n,
        accuracy=float(hit.mean()),
        confidence=float(conf.mean()),
        entropy=float(data["entropy"][mask].mean()),
        nll=float(data["nll"][mask].mean()),
        ece=ece,
        top1_brier=float((hit - conf).square().mean()),
        bins=bins,
    )


def trajectory(frames: list[dict], gold: torch.Tensor, ref: torch.Tensor) -> dict:
    summary = []
    empty = torch.zeros_like(gold, dtype=torch.bool)
    selected = torch.zeros_like(gold)
    for i, f in enumerate(frames):
        new = f["new"]
        active = f["active"]
        if (new & ~active).any() or not torch.equal(active, selected.eq(0)):
            raise ValueError("commit order is not a partition")
        selected += new.long()
        earlier = ~active
        remain = active & ~new
        summary.append(
            dict(
                pass_number=i + 1,
                open=metrics(f, active),
                new=metrics(f, new),
                remaining=metrics(f, remain),
                earlier_correct=int((earlier & f["before"].eq(gold)).sum()),
                proposed_accuracy=float(f["proposal"].float().mean()),
            )
        )
    if not selected.eq(1).all():
        raise ValueError("incomplete block")
    joined = pool(frames)
    final = frames[-1]["proposal"]
    first = frames[0]["hit"]
    return dict(
        passes=summary,
        selected=metrics(joined, joined["new"]),
        first=metrics(frames[0], ~empty),
        final=float(final.float().mean()),
        exact=int(final.all(1).sum()),
        final_minus_first=paired(final.float() - first.float()),
        final_minus_reference=paired(final.float() - ref.float()),
        lost=int((first & ~final).sum()),
        gained=int((~first & final).sum()),
    )


def counterfactuals(frames: list[dict], probes: list[dict], gold: torch.Tensor) -> dict:
    """Never score a supplied token. Reuse the same masks for every contrast."""
    facts = pool(frames)
    output = {}
    for name in probes[-1]:
        alt = pool([p.get(name, p["oracle"]) for p in probes])
        mask = facts["new"]

        def selected(d):
            return d["hit"].float().masked_fill(~mask, 0).reshape(4, *gold.shape).sum(0)

        rows = []
        for j in range(1, 4):
            f = frames[j]
            other = probes[j][name]
            bad = (frames[j - 1]["new"] & f["before"].ne(gold)).sum(-1)
            row = dict(
                pass_number=j + 1,
                open=metrics(other, f["active"]),
                new=metrics(other, f["new"]),
                by_previous_errors=[],
            )
            for errors in range(3):
                subset = (bad == errors)[:, None] & f["active"]
                if not subset.any():
                    continue
                row["by_previous_errors"].append(
                    dict(
                        errors=errors,
                        n=int(subset.sum()),
                        actual=float(f["hit"][subset].float().mean()),
                        intervened=float(other["hit"][subset].float().mean()),
                        nll_gain=float((f["nll"] - other["nll"])[subset].mean()),
                    )
                )
            rows.append(row)
        output[name] = dict(
            selected=metrics(alt, mask),
            passes=rows,
            delta=paired(selected(alt) - selected(facts)),
        )
    return output
