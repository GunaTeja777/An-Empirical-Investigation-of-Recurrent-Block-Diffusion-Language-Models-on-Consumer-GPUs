"""Verify saved results, summarize by unique question and render diagnostic curves."""

import argparse
from collections import Counter
import json
from pathlib import Path
import math
from statistics import mean
from data.curriculum import LEVELS, PARTS
from data.synthetic import read, verify
from minibasil.runtime import check_data, save_json, digest
from experiments.arithmetic import ARMS


def checks(root: Path):
    seen = set()
    tokenizer = digest(root / "data/single/tokenizer.json")
    for level in LEVELS:
        folder = root / "data" / level
        check_data(folder, *PARTS)
        if digest(folder / "tokenizer.json") != tokenizer:
            raise ValueError("tokenizer mismatch")
        for part in PARTS:
            for row in read(folder, part):
                if not verify(row) or row["id"] in seen or row["split"] != part:
                    raise ValueError("bad answer or duplicate")
                seen.add(row["id"])
    return len(seen)


def probe_summary(probes):
    def ratio(k):
        n = sum(p[k]["n"] for p in probes)
        return dict(n=n, hits=sum(p[k]["hits"] for p in probes))

    rows = [r for p in probes for r in p["answers"]]
    return dict(
        all=ratio("all"),
        changed=ratio("changed"),
        retained=ratio("retained"),
        exact=mean(r["correct"] for r in rows),
        ones=sum(p["ones"] for p in probes),
    )


def collect(root: Path):
    n = checks(root)
    history = {}
    table = {}
    for arm in ARMS:
        folder = root / arm
        logs = [
            json.loads(line)
            for line in (folder / "history.jsonl")
            .read_text(encoding="utf8")
            .splitlines()
        ]
        history[arm] = logs
        if [r["step"] for r in logs] != [0, 50, 100, 150, 200] or not all(
            math.isfinite(r["validation_loss"]) for r in logs
        ):
            raise ValueError("incomplete run")
        end = logs[-1]
        a = dict(
            train_exact=end["train"]["exact"],
            train_loss=end["mean_loss"],
            val_loss=end["validation_loss"],
            tokens=end["tokens"],
            seconds=end["elapsed"],
            peak_mib=end["peak_mib"],
        )
        scores = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
        for part, s in scores.items():
            expected = [
                (r["id"], r["answer"]) for r in read(root / "data/single", part)
            ]
            digs = Counter()
            for repeat in s["repeats"]:
                if [(r["id"], r["answer"]) for r in repeat["rows"]] != expected:
                    raise ValueError("different evaluation questions")
                digs.update(repeat["digits"])
            a[part] = dict(
                exact=s["exact"],
                digit=s["digit_accuracy"],
                eos=s["eos"],
                complete=s["complete"],
                digits=dict(digs),
                stock_exact=s["repeats"][0]["exact"],
                correct_each=[
                    sum(r["correct"] for r in q["rows"]) for q in s["repeats"]
                ],
                known={k: probe_summary(ps) for k, ps in s.get("known", {}).items()},
            )
        table[arm] = a
    controls = json.loads((root / "readouts.json").read_text())["controls"]
    save_json(
        root / "summary.json",
        dict(
            rows=n,
            generation=table,
            readouts={
                arm: dict(
                    validation=s["validation"]["exact"],
                    test=s["test"]["exact"],
                    leave_pair_out=s["leave_pair_out"],
                )
                for arm, s in controls.items()
            },
        ),
    )
    return history, table


def figures(root: Path, history, table):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    with plt.rc_context(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
            "pdf.fonttype": 42,
        }
    ):
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
        for i, (arm, records) in enumerate(history.items()):
            color = ["#374151", "#007f80", "#6c4eac", "#c55213", "#2165a4"][i]
            for ax, key in zip(axes, ("train", "validation")):
                ax.plot(
                    [r["step"] for r in records],
                    [r[key]["exact"] * 100 for r in records],
                    label=arm,
                    color=color,
                    marker=["o", "s", "^", "D", "x"][i],
                    ms=4,
                )
            test = table[arm]["test"]
            axes[2].barh(arm, test["digit"] * 100, color=color, height=0.6)
        for ax, label in zip(axes, ("Training", "Validation")):
            ax.set(
                xlabel="Optimizer updates",
                title=label + " exact match",
                ylim=(-3, 103),
                ylabel="Correct (%)",
            )
            ax.grid(axis="y", alpha=0.2)
        axes[2].set(
            title="Held-out generation", xlabel="Digit accuracy (%)", xlim=(0, 100)
        )
        axes[2].invert_yaxis()
        axes[2].bar_label(axes[2].containers[0], fmt="%.1f")
        for bars in axes[2].containers[1:]:
            axes[2].bar_label(bars, fmt="%.1f")
        fig.suptitle(
            "Single-digit addition   /   35 training pairs, 10 validation, 10 test",
            fontsize=12,
        )
        for ext in ("png", "pdf"):
            fig.savefig(root / f"learning.{ext}", dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/arithmetic"))
    root = parser.parse_args().root
    figures(root, *collect(root))
