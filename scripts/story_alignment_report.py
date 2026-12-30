"""Make the alignment learning curves, cost table and masked qualitative review sheet."""

import argparse
from pathlib import Path
import random
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.story_alignment import ARMS, ROOT, MILESTONES, OFFSETS
from minibasil.runtime import save_json
from scripts.baseline_report import read


def costs(root: Path) -> dict:
    totals = {}
    for arm in ARMS:
        folder = root / arm
        logs = [row for t in MILESTONES for row in read(folder / f"updates-{t}.json")]
        seconds = sum(r["seconds"] for r in logs)
        slots = sum(r["slots"] for r in logs)
        if slots != 500000 or len(logs) != 652:
            raise ValueError("missing updates")
        rows = {}
        for flag, kind in [(False, "standard"), (True, "alignment")]:
            group = [r for r in logs if r["proposal"] == flag]
            if not group:
                continue
            rows[kind] = dict(
                updates=len(group),
                clipped=sum(r["grad_norm"] > 10 for r in group),
                median_norm=median(r["grad_norm"] for r in group),
                seconds=sum(r["seconds"] for r in group),
                loss=sum(r["loss"] * r["targets"] for r in group)
                / sum(r["targets"] for r in group),
            )
        totals[arm] = dict(
            slots=slots,
            targets=sum(r["targets"] for r in logs),
            seconds=seconds,
            tokens_s=slots / seconds,
            GPU_hours=seconds / 3600,
            peak_mib=max(
                read(folder / f"train-{t}.json")["interval"]["peak_mib"]
                for t in MILESTONES
            ),
            flops=sum(r["flops"] + r["proposal_flops"] for r in logs),
            proposal_flops=sum(r["proposal_flops"] for r in logs),
            groups=rows,
        )
    return totals


def review(root: Path):
    """First four validation prompts, all three draws, each final branch. No cherry-picking."""
    rows = []
    for arm in ARMS:
        for offset in OFFSETS:
            raw = read(root / arm / f"eval-{MILESTONES[-1]}-{offset}.json")
            for i, row in enumerate(raw["generation"]["rows"][:4]):
                rows.append(
                    (
                        dict(prompt=row["prompt"], text=row["text"]),
                        dict(arm=arm, offset=offset, index=i),
                    )
                )
    random.Random(3367).shuffle(rows)
    save_json(root / "review.json", [r[0] for r in rows])
    save_json(root / "key.json", [r[1] for r in rows])


def plot(root: Path):
    data = read(root / "summary.json")
    plt.rcParams.update(
        {"svg.fonttype": "none", "svg.hashsalt": "alignment", "font.size": 10}
    )
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7))
    fig.subplots_adjust(
        top=0.78, bottom=0.1, hspace=0.5, wspace=0.3, left=0.065, right=0.975
    )
    fig.text(
        0.065,
        0.928,
        "MiniBasil  |  Native decoding after CE continuation",
        size=17,
        weight="bold",
        color="#183149",
    )
    fig.text(
        0.065,
        0.884,
        "64 validation stories  /  3 paired decoding seeds  /  4 recurrent loops  /  2 writes per pass",
        color="#455f70",
    )
    for ax, (k, title, scale) in zip(
        axes.flat,
        [
            ("final", "Final accuracy (%)", 100),
            ("gap", "First minus final (pp)", 100),
            ("repair", "Gain from repairing prior writes (pp)", 100),
            ("nll", "Predictive NLL (nats)", 1),
            ("ece", "Calibration error (%)", 100),
            ("repeat3", "Repeated trigrams (%)", 100),
        ],
        strict=True,
    ):
        for arm, label, color, marker in zip(
            ARMS,
            ("Original CE", "Correct observations", "Model commitments"),
            ("#244c7a", "#a55215", "#008272"),
            ("o", "s", "^"),
            strict=True,
        ):
            series = [data["parent-1500000"]] + [data[f"{arm}-{t}"] for t in MILESTONES]
            ax.plot(
                [1.5, 1.75, 2],
                [scale * r["metrics"][k] for r in series],
                color=color,
                marker=marker,
                lw=2,
                ms=6,
                label=label,
            )
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_xticks([1.5, 1.75, 2], ["1.50M", "1.75M", "2.00M"])
        ax.set_xlim(1.47, 2.03)
        ax.set_title(title, loc="left", size=11, weight="bold", color="#183149")
        ax.tick_params(length=0, pad=5)
        if ax.get_ylim()[0] < 0:
            ax.axhline(0, lw=0.8, c="#637382")
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.883),
        frameon=False,
        ncol=3,
    )
    fig.savefig(root / "alignment.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    root = p.parse_args().root
    save_json(root / "compute.json", costs(root))
    review(root)
    plot(root)
