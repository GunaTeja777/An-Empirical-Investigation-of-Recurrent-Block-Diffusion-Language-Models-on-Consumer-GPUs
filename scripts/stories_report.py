"""Check matched TinyStories curves, export a compact audit and plot (no training)."""

import argparse
import json
from pathlib import Path

from data.stories import load
from evaluation.stories import ready
from minibasil.runtime import digest, save_json


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def summarize(root: Path):
    _, panels = load(root / "data", ("train", "validation"))
    manifest = digest(root / "data/manifest.json")
    summary = {}
    for arm in ("ar", "ce", "duo"):
        folder = root / arm
        meta = read(folder / "protocol.json")
        if meta["manifest"] != manifest or meta["family"] != arm:
            raise ValueError("protocol changed")
        cfg = meta["settings"]
        if arm != "ar" and cfg != summary["ar"]["protocol"]["settings"]:
            raise ValueError("different training settings")
        curves = []
        for i in cfg["milestones"]:
            row = read(folder / f"curve-{i}.json")
            gen = row.pop("generation")
            if [r["id"] for r in gen["rows"]] != [
                r["id"] for r in panels["validation"][: cfg["generations"]]
            ]:
                raise ValueError("unpaired generation")
            if (
                row["step"] != i
                or row["tokens"] != i * 768
                or row["targets"] != i * 704
            ):
                raise ValueError("unexpected training exposure")
            if ready(dict(row, generation=gen)) != row["passes_gate"]:
                raise ValueError("gate changed")
            probe = row["probe"]
            main = probe["teacher" if arm == "ar" else "uniform"]
            row.update(
                quality=gen["quality"],
                reference=gen["reference"],
                totals=gen["totals"],
                prefix_gain=probe["mismatched"]["nll"] - main["nll"],
                minutes_per_million=1e6 / row["tokens_s"] / 60,
            )
            curves.append(row)
        summary[arm] = dict(
            protocol=meta, curves=curves, checkpoint=digest(folder / "step128.pt")
        )
    if summary["ce"]["protocol"]["initial"] != summary["duo"]["protocol"]["initial"]:
        raise ValueError("unpaired MiniBasil initialization")
    return summary


def plot(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update(
        {"svg.fonttype": "none", "svg.hashsalt": "stories", "font.size": 10}
    )
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    for col, (name, title, color) in enumerate(
        [
            ("ar", "Autoregressive", "#244dc3"),
            ("ce", "Denoising CE", "#b1510c"),
            ("duo", "Original DUO", "#07775b"),
        ]
    ):
        c = summary[name]["curves"]
        xs = [r["tokens"] / 1024 for r in c]
        ax = axes[0, col]
        ax.set_title(title, weight="bold", color=color, pad=12)
        for key, style, label in (
            ("train_loss", "--", "Training window"),
            ("validation_loss", "-", "Validation"),
        ):
            ax.plot(
                xs, [r[key] for r in c], style, color=color, marker="o", label=label
            )
        ax.set_ylabel("Native objective / token")
        if col == 0:
            ax.legend(frameon=False, fontsize=8)
        ax = axes[1, col]
        for key, style, label in (
            ("repeat3", "-", "Repeated trigrams"),
            ("distinct2", "--", "Distinct bigrams"),
        ):
            ax.plot(
                xs,
                [r["quality"][key] * 100 for r in c],
                style,
                color=color,
                marker="o",
                label=label,
            )
        ax.set_ylabel("Generated text (%)")
        ax.set_ylim(-3, 103)
        ax.set_xlabel("Training tokens (× 1,024)")
        if col == 0:
            ax.legend(frameon=False, fontsize=8, loc="center right")
    for ax in axes.flat:
        ax.set_xticks([24, 48, 96])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "TinyStories   /   one pass · fixed four-loop diffusion",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.5,
        0.019,
        "Compare losses within columns only. Generation: eight matched prompts, greedy, 24-token cap.",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.97))
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/stories"))
    root = p.parse_args().root
    summary = summarize(root)
    save_json(root / "summary.json", summary)
    plot(summary, root / "learning.svg")
    for arm, entry in summary.items():
        last = entry["curves"][-1]
        print(arm, last["validation_loss"], last["prefix_gain"], last["passes_gate"])
