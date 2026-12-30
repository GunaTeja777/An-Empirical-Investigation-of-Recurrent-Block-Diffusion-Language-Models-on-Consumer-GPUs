"""Matched fixed-depth decoding diagnostics at 1M, 1.25M and 1.5M slots."""

import argparse
from pathlib import Path

import numpy as np
import torch

from data.stories import load
from data.tokenize import EOS
from evaluation.stories import average, quality, training_stats
from evaluation.story_decoding import ARMS, block, trace
from experiments.story_continue import ROOT, TARGETS
from experiments.story_decoding import benchmark, DATA, generate, score_panel, SOURCE
from minibasil.runtime import digest, save_json, seed_all
from scripts.baseline_report import read
from scripts.story_pilot_report import paired as recovery_delta
from training.train import load_model

KEYS = ("reference", "four", "all")
BASE = 1000000
ARCHIVE = Path("runs/story-decoding")


def story_means(x: torch.Tensor) -> list[float]:
    return x.float().reshape(11, 64, 8).mean((0, 2)).tolist()


def selected(frames, key, alternative=None):
    """One pre-write value per position, with no score for any previous write."""
    return sum(
        (alternative[j] if alternative else frame)[key].float() * frame["new"]
        for j, frame in enumerate(frames)
    )


def records(frames, probes):
    final = frames[-1]["proposal"].float()
    raw = selected(frames, "hit")
    nll = selected(frames, "nll")
    conf = selected(frames, "confidence")
    data = dict(
        first=frames[0]["hit"],
        final=final,
        raw=raw,
        gap=frames[0]["hit"].float() - final,
        nll=nll,
        first_nll=frames[0]["nll"],
        nll_penalty=nll - frames[0]["nll"],
        confidence=conf,
        entropy=selected(frames, "entropy"),
    )
    if probes:
        for name in ("repair_last", "oracle", "no_writes", "full_time", "no_latent"):
            alt = [frames[0]]
            for j in range(1, len(frames)):
                alt.append(
                    {
                        field: torch.cat([s[j][name][field] for s in probes]).cpu()
                        for field in ("hit", "nll")
                    }
                )
            data[name + "_gain"] = selected(frames, "hit", alt) - raw
            data[name + "_nll_gain"] = nll - selected(frames, "nll", alt)
    # Preserve signed bin totals by story so ECE is recomputed on each resample.
    idx = (conf * 20).long().clamp(max=19)
    bins = [story_means((conf - raw) * (idx == j)) for j in range(20)]
    return dict(scores={k: story_means(v) for k, v in data.items()}, bins=bins)


def interval(draws, estimate):
    return dict(
        delta=float(estimate), interval=np.quantile(draws, [0.025, 0.975]).tolist()
    )


def compare(now, old):
    weights = np.random.default_rng(293).multinomial(64, [1 / 64] * 64, size=10000) / 64
    keys = list(now["scores"])
    changes = np.array([np.subtract(now["scores"][k], old["scores"][k]) for k in keys])
    samples = weights @ changes.T
    result = {k: interval(samples[:, i], changes[i].mean()) for i, k in enumerate(keys)}

    def ece(x):
        return np.abs(weights @ np.array(x["bins"]).T).sum(1)

    def base(x):
        return np.abs(np.mean(x["bins"], axis=1)).sum()

    result["ece"] = interval(ece(now) - ece(old), base(now) - base(old))
    return result


def context(model, ids):
    """Rotate clean prefix only. Same initial uniform noise and recurrent state."""
    nll = []
    for start in range(8, 96, 8):
        y = ids[:, start : start + 8]
        seed_all(674 + start)
        x = torch.cat([ids[:, :start].roll(1, 0), torch.randint_like(y, 4096)], 1)
        seed_all(45000 + start)
        frames, _ = trace(model, x, y, ARMS["all"], 9000 + start)
        nll.append(frames[0]["nll"].cpu())
    return np.array(story_means(torch.cat(nll)))


@torch.inference_mode()
def continuations(model, tok, ids, support):
    """Secondary matched free-generation panel, not a teacher-forced probe."""
    results = {}
    for key in (*KEYS, "gold"):
        x = ids[:, :32]
        if key == "gold":
            replies = ids[:, 32:56].tolist()
        else:
            for j in range(3):
                seed_all(80640 + j)
                noise = torch.randint(4096, (len(ids), 8), device=ids.device)
                chunk = block(model, torch.cat((x, noise), 1), ARMS[key], j)
                x = torch.cat((x, chunk), 1)
            replies = x[:, 32:].tolist()
        rows = []
        for reply in replies:
            if EOS in reply:
                reply = reply[: reply.index(EOS) + 1]
            rows.append(
                dict(
                    text=tok.decode(reply, skip_special_tokens=False),
                    metrics=dict(
                        **quality(reply, support),
                        length=len(reply),
                        unique=len(set(reply)),
                    ),
                )
            )
        results[key] = dict(rows=rows, mean=average([r["metrics"] for r in rows]))
    return results


def quality_delta(new, base):
    weights = np.random.default_rng(293).multinomial(64, [1 / 64] * 64, size=10000) / 64
    result = {}
    for name in new["mean"]:
        diff = np.array(
            [
                a["metrics"][name] - b["metrics"][name]
                for a, b in zip(new["rows"], base["rows"], strict=True)
            ]
        )
        result[name] = interval(weights @ diff, diff.mean())
    return result


def evaluate(model, tok, rows, support, curve, family, slots):
    ids = torch.tensor([r["ids"] for r in rows], device="cuda")
    saved = {}

    def capture(key, frames, probes):
        saved[key] = records(frames, probes)

    original = (
        read(SOURCE / "block-replay.json")[family][str(BASE)] if slots == BASE else None
    )
    panel = score_panel(model, ids, original, keys=KEYS, observe=capture)
    scores = saved["reference"]["scores"]
    gains = context(model, ids) - scores["first_nll"]
    scores["context_gain"] = gains.tolist()
    if abs(gains.mean() - curve["metrics"]["context"]) > 1e-5:
        raise ValueError("rotated context replay changed")
    for k, rec in saved.items():
        arm = panel["arms"][k]
        if (
            abs(np.mean(rec["scores"]["first"]) - curve["metrics"]["uniform"]) > 1e-6
            or abs(np.mean(rec["scores"]["nll"]) - arm["selected"]["nll"]) > 1e-5
            or abs(np.abs(np.mean(rec["bins"], axis=1)).sum() - arm["selected"]["ece"])
            > 1e-6
        ):
            raise ValueError("per-story aggregation mismatch")
    if slots == BASE:
        old = read(ARCHIVE / f"{family}-panel.json")
        samples = read(ARCHIVE / f"{family}-generation.json")
        if old["checkpoint"] != curve["checkpoint"] or any(
            panel["arms"][k]["final"] != old["arms"][k]["final"] for k in KEYS
        ):
            raise ValueError("1M replay mismatch")
        samples = {k: samples[k] for k in KEYS}
    else:
        generate(model, rows[0]["ids"][:32], "reference", 0)
        samples = benchmark(model, tok, rows[:8], support, keys=KEYS)
    if any(
        [s["id"] for s in arm["samples"]] != [r["id"] for r in rows[:8]]
        for arm in samples.values()
    ):
        raise ValueError("prompt mismatch")
    return dict(
        **panel,
        stories=saved,
        generation=samples,
        continuations=continuations(model, tok, ids, support),
        validation_ids=[r["id"] for r in rows],
        checkpoint=curve["checkpoint"],
    )


def run(root: Path):
    torch.set_num_threads(2)
    tok, panels = load(DATA, ("train", "validation"))
    support = training_stats(panels["train"])[1]
    validation = panels["validation"]
    protocol = read(ARCHIVE / "protocol.json")
    if (
        [r["id"] for r in validation] != protocol["ids"]
        or protocol["pilot"] != digest(SOURCE / "protocol.json")
        or read(root / "protocol.json")["protocol"]["pilot"] != protocol["pilot"]
    ):
        raise ValueError("old and new panels differ")
    for slots in (BASE, *TARGETS):
        for f in ("ce", "duo"):
            source = SOURCE if slots == BASE else root
            folder = source / f
            path = folder / f"tokens-{slots}.pt"
            curve = read(folder / f"curve-{slots}.json")
            out = root / f / f"decoding-{slots}.json"
            if digest(path) != curve["checkpoint"] or curve["binding"] != digest(
                source / "protocol.json"
            ):
                raise ValueError("fit identity mismatch")
            if out.exists():
                if read(out)["checkpoint"] != curve["checkpoint"]:
                    raise ValueError("conflicting replay")
                continue
            model, state = load_model(path, "cuda")
            if (
                model.cfg.parameters() != 14896768
                or state["tokens"] != slots
                or state["family"] != f
            ):
                raise ValueError("wrong model")
            report = evaluate(model, tok, validation, support, curve, f, slots)
            if slots != BASE:
                base = read(root / f / f"decoding-{BASE}.json")
                start = read(SOURCE / f / f"curve-{BASE}.json")
                report["vs_1m"] = dict(
                    recovery=recovery_delta(curve["levels"], start["levels"]),
                    quality={
                        k: quality_delta(
                            report["continuations"][k], base["continuations"][k]
                        )
                        for k in KEYS
                    },
                    arms={
                        k: compare(report["stories"][k], base["stories"][k])
                        for k in KEYS
                    },
                )
            save_json(out, report)
            print(
                f,
                slots,
                {k: round(r["final"], 5) for k, r in report["arms"].items()},
                "repair",
                report["diagnostic_only"]["repair_last"]["delta"],
                flush=True,
            )
            del model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    run(p.parse_args().root)
