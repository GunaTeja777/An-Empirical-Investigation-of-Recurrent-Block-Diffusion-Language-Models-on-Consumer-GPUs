"""Summarize matched schedule contrasts and marginal benefit of each extra loop."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from experiments.story_noise import ROOT
from experiments.story_progress import compare
from minibasil.runtime import save_json
from scripts.baseline_report import read


def summarize(root):
    result = {}
    for f in ("ce", "duo"):
        folder = root / f
        aliases = read(folder / "aliases.json")
        secondary = read(folder / "sentence-control.json")
        arms = {}
        for key in secondary:
            row = read(folder / (aliases.get(key, key) + ".json"))
            panel = row["panel"]
            arms[key] = dict(
                equivalent_to=aliases.get(key),
                depth=row["depth"],
                times=row["times"],
                passes=[
                    dict(
                        accuracy=p["new"]["accuracy"],
                        confidence=p["new"]["confidence"],
                        repaired=p["repaired_new"],
                        proposal=p["proposed_accuracy"],
                    )
                    for p in panel["passes"]
                ],
                first=panel["first"]["accuracy"],
                final=panel["final"],
                repair=panel["repair"],
                context=panel["context_nll"],
                timing=panel["timing"],
                nll=panel["selected"]["nll"],
                ece=panel["selected"]["ece"],
                quality=row["generation"]["mean"],
                facts=row["deterministic"]["metrics"],
                sentence_control=secondary[key]["metrics"],
                vs_original=row.get("vs_original"),
            )
        increments = {}
        prev = None
        for key in ("depth-1", "depth-2", "depth-3", "original-2"):
            now = read(folder / (key + ".json"))
            if prev:
                a, b = (np.array(item["hits"]) for item in (prev, now))
                increments[key] = dict(
                    gained=int((b > a).sum()),
                    lost=int((b < a).sum()),
                    changes=compare(now["stats"], prev["stats"]),
                )
            prev = now
        result[f] = dict(arms=arms, incremental_loops=increments)
    return result


def plot(result, root):
    plt.rcParams.update(
        {"svg.fonttype": "none", "svg.hashsalt": "frozen-noise", "font.size": 10}
    )
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for i, f in enumerate(("ce", "duo")):
        arms = result[f]["arms"]
        a, b, c = axes[i]
        for name, label, color in (
            ("original", "Decreasing", "#126b7a"),
            ("full", "Full = calibrated", "#ad500e"),
            ("mid", "Half", "#745497"),
        ):
            rows = arms[name + "-2"]["passes"]
            for ax, field in [(a, "proposal"), (b, "confidence")]:
                ax.plot(
                    range(1, 5),
                    [r[field] for r in rows],
                    color=color,
                    lw=2,
                    marker="o",
                    label=label,
                )
        depths = [arms[k] for k in ("depth-1", "depth-2", "depth-3", "original-2")]
        for key, label, color in [
            ("first", "First proposal", "#ad500e"),
            ("final", "Final", "#126b7a"),
        ]:
            c.plot(
                range(1, 5),
                [r[key] for r in depths],
                label=label,
                color=color,
                lw=2,
                marker="s",
            )
        for ax, title, lim in [
            (a, "Proposal accuracy", 0.12),
            (b, "Confidence at selection", 0.55 if not i else 0.25),
            (c, "Accuracy by fixed depth", 0.12),
        ]:
            ax.set_title(f.upper() + "   |   " + title, loc="left", fontsize=11)
            ax.set_ylim(0, lim)
            ax.set_xticks([1, 2, 3, 4])
            ax.set_xlabel("Recurrent loops" if ax is c else "Denoising pass")
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.22)
        c.legend(loc="lower left", frameon=False, fontsize=9)
        if not i:
            b.legend(loc="upper right", frameon=False, fontsize=9)
    fig.suptitle(
        "Frozen 1.5M checkpoints  /  two commitments per pass · 704 validation blocks",
        fontsize=15,
    )
    fig.text(
        0.5,
        -0.03,
        "Left and center: four loops. Right: original decreasing schedule. Calibration used separate validation stories.",
        ha="center",
    )
    fig.savefig(root / "noise-depth.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    root = p.parse_args().root
    results = summarize(root)
    save_json(root / "summary.json", results)
    plot(results, root)
