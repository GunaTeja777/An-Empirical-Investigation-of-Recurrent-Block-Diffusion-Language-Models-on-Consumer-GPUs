"""Validation diagnostics. No modifications to training, model outputs or decoding."""

from collections import Counter
from statistics import mean
import numpy as np
import torch
from torch.nn import functional as F

from minibasil.diffusion.duo import corrupt, schedule
from minibasil.inference.decode import live_inputs
from minibasil.runtime import amp, seed_all


def summarize_levels(levels: list[dict]) -> dict:
    # Resample whole validation stories, keeping all noise levels and both
    # predictors together. Macro-average after pooling positions within each level.
    d = np.array([x["per_story"] for x in levels], dtype=np.float64)
    totals = d.sum(axis=1)
    if (totals[:, 0] == 0).any():
        raise ValueError("noise level has no changed tokens")
    model, baseline = (float((totals[:, j] / totals[:, 0]).mean()) for j in (1, 2))
    n = d.shape[1]
    counts = np.random.default_rng(293).multinomial(n, [1 / n] * n, size=10000)
    pooled = counts @ d
    deltas = ((pooled[:, :, 1] - pooled[:, :, 2]) / pooled[:, :, 0]).mean(axis=0)
    return dict(
        recovery=model,
        frequency=baseline,
        advantage=model - baseline,
        interval=np.quantile(deltas, [0.025, 0.975]).tolist(),
    )


@torch.no_grad()
def probe_level(model, ids: torch.Tensor, counts: Counter, t: float, precision="bf16"):
    """All block starts. Compare identical noise/state with wrong context or no time."""
    model.eval()
    device = ids.device.type
    vocab = model.cfg.vocab
    mode = counts.most_common(1)[0][0]
    freqs = torch.tensor([counts[i] + 0.1 for i in range(vocab)], device=device)
    unll = -(freqs / freqs.sum()).log()
    alpha, _ = schedule(torch.tensor(t, device=device))
    records = []
    for start in range(8, ids.shape[1], 8):
        prefix, y = ids[:, :start], ids[:, start : start + 8]
        seed_all(674 + start)
        noisy = torch.randint_like(y, vocab) if t == 1 else corrupt(y, alpha, vocab)
        changed = noisy != y
        stats = [changed, mode == y, unll[y]]
        for intervention in ("real", "roll", "zero_time"):
            # Initial recurrent state must match even when the prompt changes.
            seed_all(45000 + start)
            ctx = prefix.roll(1, 0) if intervention == "roll" else prefix
            x = torch.cat((ctx, noisy), 1)
            kw = live_inputs(x, 8, 8)
            kw["sigma"][:, -8:] = 0.0 if intervention == "zero_time" else -alpha.log()
            with amp(device, precision):
                z = model(x, loops=4, **kw).logits.float()
            pred = z.argmax(-1)
            nll = F.cross_entropy(z.transpose(1, 2), y, reduction="none")
            stats.extend([pred == y, nll, pred])
        records.append(torch.stack(stats).cpu())
    (
        changed,
        base,
        unigram,
        hit,
        nll,
        pred,
        roll,
        roll_nll,
        roll_pred,
        zero,
        zero_nll,
        zero_pred,
    ) = torch.cat(records, dim=2)
    changed = changed.bool()

    def group(mask):
        n = int(mask.sum())
        if not n:
            return dict(n=0)
        return dict(
            n=n,
            hits=int(hit[mask].sum()),
            accuracy=float(hit[mask].mean()),
            mode=float(base[mask].mean()),
            mode_hits=int(base[mask].sum()),
            unigram_nll=float(unigram[mask].mean()),
            nll=float(nll[mask].mean()),
            prompt_gain=float((roll_nll - nll)[mask].mean()),
            rotated_accuracy=float(roll[mask].mean()),
            rotation_flips=float((pred != roll_pred)[mask].float().mean()),
            time_gain=float((zero_nll - nll)[mask].mean()),
            zero_accuracy=float(zero[mask].mean()),
            time_flips=float((pred != zero_pred)[mask].float().mean()),
        )

    paired = torch.stack(
        [changed.sum(1), (hit * changed).sum(1), (base * changed).sum(1)], 1
    )
    return dict(
        t=t,
        sigma=float(-alpha.log()),
        changed=group(changed),
        retained=group(~changed),
        per_story=paired.int().tolist(),
        token_accuracy=float(hit.mean()),
        block_hits=int(hit.bool().reshape(-1, 8).all(dim=1).sum()),
        blocks=hit.numel() // 8,
        all_nll=float(nll.mean()),
        all_unigram=float(unigram.mean()),
        context_gain=float((roll_nll - nll).mean()),
        mode_id=mode,
    )


def decision(levels: list[dict]) -> dict:
    scores = summarize_levels(levels)
    full = next(x for x in levels if x["t"] == 1.0)
    criteria = dict(
        above_frequency=scores["interval"][0] > 0,
        uses_context=full["context_gain"] > 0,
        beats_unigram_nll=full["all_nll"] < full["all_unigram"],
    )
    return dict(
        **scores,
        full_nll=full["all_nll"],
        unigram_nll=full["all_unigram"],
        context_gain=full["context_gain"],
        criteria=criteria,
        meaningful=all(criteria.values()),
    )


def norm_stats(values):
    return dict(
        mean=mean(values),
        median=float(np.median(values)),
        p95=float(np.quantile(values, 0.95)),
        maximum=max(values),
    )


def summarize_updates(logs: list[dict], clip: float):
    norm = [r["grad_norm"] for r in logs]
    total = sum(r["changed_loss"] + r["retained_loss"] for r in logs)
    if any(
        r["changed"] + r["retained"] != 704
        or abs((r["changed_loss"] + r["retained_loss"]) / 704 - r["loss"])
        > 1e-5 * max(1, r["loss"])
        for r in logs
    ):
        raise ValueError("loss reduction mismatch")
    result = dict(
        norm=norm_stats(norm),
        clipped=sum(x > clip for x in norm),
        time_norm=norm_stats([r["time_grad_norm"] for r in logs]),
        mean_loss=mean(r["loss"] for r in logs),
    )
    for part in ("changed", "retained"):
        count = sum(x[part] for x in logs)
        mass = sum(x[part + "_loss"] for x in logs)
        result[part] = dict(
            tokens=count, loss_per_token=mass / count, loss_share=mass / total
        )
    return result
