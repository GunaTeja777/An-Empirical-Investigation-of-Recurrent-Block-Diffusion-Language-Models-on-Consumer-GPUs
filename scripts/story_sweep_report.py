"""Plot validation recovery against the matched frequency baseline and audit the decision."""

import argparse
from pathlib import Path

from scripts.baseline_report import read


def plot(root: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = read(root / "selection.json")
    colors = ("#3974c4", "#ac5106", "#067964")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex="col", sharey="col")
    for row, family in enumerate(("ce", "duo")):
        ax, grad = axes[row]
        trials = sorted(
            (t for t in s["trials"].values() if t["family"] == family),
            key=lambda t: t["lr"],
        )
        for color, trial in zip(colors, trials, strict=True):
            levels = trial["levels"]
            times = [p["t"] for p in levels]
            selected = trial["key"] == s["winners"][family]
            label = f"{trial['lr']:.4f}" + (" · selected" if selected else "")
            ax.plot(
                times,
                [100 * p["changed"]["accuracy"] for p in levels],
                marker="o",
                color=color,
                label=label,
                linewidth=2.3 if selected else 1.5,
            )
            logs = read(root / trial["key"] / "updates.json")
            grad.plot(
                range(1, len(logs) + 1),
                [r["grad_norm"] for r in logs],
                color=color,
                lw=1,
                alpha=0.85,
            )
        ax.plot(
            times,
            [100 * p["changed"]["mode"] for p in levels],
            "--",
            lw=1.8,
            color="#111827",
            label="Frequency mode",
        )
        ax.set_xticks(times)
        grad.axhline(10, color="#111827", ls="--", lw=1.5)
        grad.set_xticks([1, 32, 64, 96, 128])
        grad.set_yscale("log")
        name = "Denoising CE" if row == 0 else "Original DUO"
        ax.set_ylabel(name + "\nChanged-token hits (%)")
        grad.set_ylabel("Pre-clip L2 norm (log)")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, ncols=2, fontsize=8, loc="lower left")
        for p in (ax, grad):
            p.grid(axis="y", alpha=0.2)
            p.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_title("Held-out recovery by noise level")
    axes[0, 1].set_title("Training gradients · dashed line: clip at 10")
    axes[1, 0].set_xlabel("Corruption time (1 = uniform input)")
    axes[1, 1].set_xlabel("Optimizer update")
    fig.suptitle(
        "MiniBasil   /   TinyStories learning-rate sweep", fontsize=16, weight="bold"
    )
    fig.text(
        0.5,
        0.016,
        "64 validation stories · fixed four loops · one initialization. Overlapping series can coincide.",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "sweep"})
    fig.savefig(root / "recovery.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/story-sweep"))
    plot(parser.parse_args().root)
