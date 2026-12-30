"""Render archived decoding contrasts. Does not run model inference."""

import argparse
from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(root: Path):
    plt.rcParams.update(
        {"svg.fonttype": "none", "svg.hashsalt": "story-decode", "font.size": 10}
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    keys = ["one", "reference", "four", "all", "random", "ltr", "revise"]
    labels = ["1", "2 (ref)", "4", "8", "Random", "L → R", "Revise"]
    for j, f in enumerate(("ce", "duo")):
        data = json.loads((root / f"{f}-panel.json").read_text())
        arms = data["arms"]
        passes = arms["reference"]["passes"]
        oracle = data["diagnostic_only"]["oracle"]["passes"]
        a, b = axes[j]
        a.set_title(f.upper() + "   |   At selection, before the write", loc="left")
        for name, field, color in [
            ("Confidence", "confidence", "#bb5414"),
            ("Accuracy", "accuracy", "#086c7b"),
        ]:
            a.plot(
                range(1, 5),
                [r["new"][field] for r in passes],
                "o-",
                color=color,
                lw=2,
                label=name,
            )
        a.plot(
            range(1, 5),
            [r["new"]["accuracy"] for r in [passes[0], *oracle]],
            "s--",
            color="#725394",
            label="Corrected history (diagnostic)",
        )
        a.set_xticks([1, 2, 3, 4])
        a.set_xlabel("Denoising pass  ·  two writes per pass")
        a.set_ylim(0, 0.34 if not j else 0.16)
        a.yaxis.set_major_formatter(PercentFormatter(1, 0))
        a.legend(frameon=False, fontsize=9, loc="best")
        b.set_title(f.upper() + "   |   Final token accuracy vs. reference", loc="left")
        for i, key in enumerate(keys):
            d = arms[key]["final_minus_reference"]
            low, high = d["interval"]
            b.vlines(i, 100 * low, 100 * high, color="#314857", lw=1.8)
            b.scatter(
                i,
                100 * d["delta"],
                color="#086c7b" if i < 4 else "#bb5414",
                s=48,
                zorder=3,
            )
        b.axhline(0, ls="--", color="#607481", lw=1)
        b.set_xticks(range(len(keys)), labels)
        b.set_ylim(-2.6, 4)
        b.set_ylabel("Percentage points")
        b.set_xlabel("Confidence writes per pass (1–8)  ·  alternatives (2)")
        for ax in (a, b):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
    fig.suptitle(
        "TinyStories  /  Frozen 1M checkpoints  ·  704 validation blocks  ·  fixed four loops",
        fontsize=15,
    )
    fig.text(
        0.5,
        -0.035,
        "Intervals: 95% paired bootstrap over 64 stories. Corrected history is not a generation result.",
        ha="center",
    )
    fig.savefig(root / "decoding.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/story-decoding"))
    plot(p.parse_args().root)
