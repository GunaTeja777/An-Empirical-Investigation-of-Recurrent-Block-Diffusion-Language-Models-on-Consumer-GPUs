"""Aggregate training and paired decoding metrics and plot the native/one-pass gap."""

from collections import Counter
from pathlib import Path
import argparse
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from experiments.story_continue import ROOT, TARGETS, SOURCE
from experiments.story_progress import BASE, KEYS
from minibasil.runtime import save_json


def read(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def coverage(panel: dict) -> dict:
    """Count a word or phrase only once per prompt, independent of within-text repetition."""
    words = Counter()
    triples = Counter()
    for row in panel["rows"]:
        text = re.findall("[a-z]+", row["text"].lower())
        words.update(sorted(set(text)))
        triples.update(
            sorted({" ".join(text[i : i + 3]) for i in range(len(text) - 2)})
        )
    return dict(
        prompts=len(panel["rows"]), words=dict(words), triples=triples.most_common(10)
    )


def summarize(root: Path) -> dict:
    curves = {}
    for f in ("ce", "duo"):
        series = []
        previous = None
        for slots in (BASE, *TARGETS):
            fit = read((SOURCE if slots == BASE else root) / f / f"curve-{slots}.json")
            dec = read(root / f / f"decoding-{slots}.json")
            if dec["checkpoint"] != fit["checkpoint"] or (
                previous and fit["parent"] != previous["checkpoint"]
            ):
                raise ValueError("broken checkpoint chain")
            arms = {}
            for key in KEYS:
                arm = dec["arms"][key]
                stats = arm["selected"]
                gen = dec["generation"][key]
                q = dec["continuations"][key]["mean"]
                arms[key] = dict(
                    accuracy=arm["final"],
                    exact=arm["exact"],
                    gap=-arm["final_minus_first"]["delta"],
                    nll=stats["nll"],
                    ece=stats["ece"],
                    confidence=stats["confidence"],
                    entropy=stats["entropy"],
                    ms=gen["mean_ms"],
                    flops=gen["flops"],
                    quality=q,
                    coverage=coverage(dec["continuations"][key]),
                )
            interventions = dec["diagnostic_only"]
            item = dict(
                slots=slots,
                updates=fit["step"],
                targets=fit["supervised"],
                train=fit["train_loss"],
                validation=fit["validation_loss"],
                **fit["metrics"],
                gate=fit["quality_gate"],
                peak_mib=fit["peak_mib"],
                clipped=fit["clipped"],
                arms=arms,
                repairs={
                    k: dict(delta=v["delta"], nll=v["selected"]["nll"])
                    for k, v in interventions.items()
                },
                vs_1m=dec.get("vs_1m"),
                reference_quality=dec["continuations"]["gold"]["mean"],
                reference_coverage=coverage(dec["continuations"]["gold"]),
            )
            if previous is not None:
                item["interval_seconds"] = fit["seconds"] - previous["seconds"]
                item["interval_tokens_s"] = (slots - previous["tokens"]) / item[
                    "interval_seconds"
                ]
            series.append(item)
            previous = fit
        curves[f] = series
    return curves


def plot(rows, root):
    plt.rcParams.update(
        {"svg.fonttype": "none", "svg.hashsalt": "story-progress", "font.size": 10}
    )
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.3), layout="constrained")
    for row, family in enumerate(("ce", "duo")):
        data = rows[family]
        xs = [x["slots"] / 1e6 for x in data]
        for i, (field, title) in enumerate(
            [
                ("accuracy", "Final token accuracy"),
                ("nll", "Selection NLL · nats"),
                ("ece", "Calibration error"),
            ]
        ):
            ax = axes[row, i]
            for key, label, color, marker in zip(
                KEYS,
                ("2 (native)", "4", "8 (one pass)"),
                ("#006b78", "#ad500e", "#70579a"),
                ("o", "D", "s"),
                strict=True,
            ):
                ys = [x["arms"][key][field] for x in data]
                ax.plot(xs, ys, marker=marker, lw=2, label=label, color=color)
            if field != "nll":
                ax.yaxis.set_major_formatter(PercentFormatter(1, 1))
                ax.set_ylim(bottom=0)
            ax.set_title(family.upper() + "   |   " + title, loc="left", fontsize=11)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xticks(xs)
            ax.grid(axis="y", alpha=0.24)
            ax.set_xlabel("Cumulative input tokens (M)")
    axes[0, 0].legend(
        loc="lower right",
        frameon=False,
        ncols=3,
        fontsize=8,
        handlelength=1.3,
        columnspacing=0.8,
    )
    fig.suptitle(
        "TinyStories   /   Commitments per pass at fixed four-loop depth", fontsize=15
    )
    fig.text(
        0.5,
        -0.035,
        "704 paired validation blocks · one training seed · story-bootstrap intervals in summary.json",
        ha="center",
    )
    fig.savefig(root / "progress.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    out = p.parse_args().root
    rows = summarize(out)
    save_json(out / "summary.json", rows)
    plot(rows, out)
