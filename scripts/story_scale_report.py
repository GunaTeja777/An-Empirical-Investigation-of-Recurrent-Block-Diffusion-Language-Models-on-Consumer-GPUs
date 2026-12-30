"""Audit matched continuations, produce review material, learning curves and Pareto fronts."""

import argparse
from collections import Counter
from pathlib import Path
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.story_alignment_depth import run as depth_run
from experiments.story_progress import compare
from experiments.story_scale import (
    ARMS,
    BASE,
    CONTINUE,
    END,
    NOISE,
    OFFSETS,
    ROOT,
    START,
    STEP,
    decision,
)
from minibasil.runtime import digest, save_json
from scripts.baseline_report import read
from scripts.story_pilot_report import paired


def frontier(points):
    """Names of non-dominated points: lower compute, higher accuracy."""
    return sorted(
        [
            name
            for name, (cost, acc) in points.items()
            if not any(
                c <= cost and a >= acc and (c < cost or a > acc)
                for c, a in points.values()
            )
        ],
        key=lambda name: points[name][0],
    )


def screen(row):
    m, f = row["metrics"], row["facts"]
    return dict(
        stories=m["final"] >= 0.1,
        confirmation=row["confirm"]["final"] >= 0.1,
        free=f["free"] >= 0.1,
        both=f["both"] >= 0.05,
        forced=f["forced"] >= 0.55,
        repetition=m["repeat3"] <= 0.05,
    )


def audit(root, history):
    spec = read(root / "protocol.json")["protocol"]
    binding = digest(root / "protocol.json")
    stop = decision(history["3000000"], history["4000000"])
    if read(root / "decision.json") != stop or max(map(int, history)) != (
        4000000 if stop["stop"] else END
    ):
        raise ValueError("stopping rule or run incomplete")
    if (
        digest(root / "data/windows.json") != spec["windows"]
        or digest(NOISE / "calibration.json") != spec["calibration"]
    ):
        raise ValueError("changed source")
    for f in ("duo", "ce"):
        if (
            digest(CONTINUE / f / "tokens-1500000.pt")
            != read(NOISE / "calibration.json")["checkpoints"][f]
        ):
            raise ValueError("changed 1.5M reference")
    pairs = read(NOISE / "sentence-pairs.json")
    responses = []
    table = {}
    for arm in ARMS:
        src = BASE / arm / f"tokens-{START}.pt"
        parent = digest(src)
        if parent != spec["parents"][arm]:
            raise ValueError("changed 2M parent")
        folder = root / arm
        cumulative = 0
        for token in sorted(map(int, history)):
            logs = []
            peak = 0
            for t in range(token - 1000000 + STEP, token + 1, STEP):
                record = read(folder / f"train-{t}.json")
                if (
                    record["parent"] != parent
                    or record["binding"] != binding
                    or digest(folder / f"tokens-{t}.pt") != record["checkpoint"]
                ):
                    raise ValueError("changed checkpoint chain")
                parent = record["checkpoint"]
                logs.extend(read(folder / f"updates-{t}.json"))
                peak = max(peak, record["interval"]["peak_mib"])
            row = history[str(token)][arm]
            if (
                row["checkpoint"] != parent
                or len(logs) != 1304
                or sum(update["slots"] for update in logs) != 1000000
            ):
                raise ValueError("unmatched exposure")
            seconds = sum(update["seconds"] for update in logs)
            flops = sum(update["flops"] + update["proposal_flops"] for update in logs)
            cumulative += flops
            hits = Counter()
            for off in OFFSETS:
                draw = read(folder / f"eval-{token}-{off}.json")
                if draw["checkpoint"] != parent or draw["offset"] != off:
                    raise ValueError("unmatched draw")
                for pred, pair in zip(draw["tasks"]["predictions"], pairs, strict=True):
                    hits.update(
                        q["word"]
                        for w, q in zip(pred, pair["variants"], strict=True)
                        if w == q["answer"]
                    )
                for j, sample in enumerate(draw["generation"]["rows"][:4]):
                    responses.append(
                        (
                            dict(prompt=sample["prompt"], text=sample["text"]),
                            dict(arm=arm, token=token, offset=off, index=j),
                        )
                    )
            targets = sum(update["targets"] for update in logs)
            table.setdefault(str(token), {})[arm] = dict(
                seconds=seconds,
                tokens_s=1000000 / seconds,
                peak_mib=peak,
                targets=targets,
                flops=flops,
                cumulative_flops=cumulative,
                proposal_flops=sum(update["proposal_flops"] for update in logs),
                proposals=sum(update["proposal"] for update in logs),
                clipped=sum(update["grad_norm"] > 10 for update in logs),
                loss=sum(update["loss"] * update["targets"] for update in logs)
                / targets,
                correct_words=dict(hits),
                criteria=screen(row),
            )
    random.Random(7638).shuffle(responses)
    for token, arms in history.items():
        confirmation = {}
        for arm in ARMS:
            draw = read(root / arm / f"confirmation-{token}.json")
            if (
                draw["checkpoint"] != arms[arm]["checkpoint"]
                or draw["offset"] != 300000
            ):
                raise ValueError("wrong confirmation panel")
            confirmation[arm] = draw["stats"]
        table[token]["generated"]["vs_original"] = dict(
            recovery=paired(arms["generated"]["levels"], arms["original"]["levels"]),
            confirmation=compare(confirmation["generated"], confirmation["original"]),
        )
    save_json(root / "review.json", [s for s, k in responses])
    save_json(root / "key.json", [k for s, k in responses])
    save_json(root / "audit.json", table)
    return table


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)


def curves(root, history):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), layout="constrained")
    fig.suptitle(
        "MiniBasil   /   CE scaling on TinyStories validation",
        weight="bold",
        color="#19344e",
    )
    fields = [
        ("recovery", "Changed-token recovery (%)"),
        ("final", "Native accuracy (%)"),
        ("nll", "Predictive NLL (nats)"),
        ("repair", "Previous-write repair gain (pp)"),
        ("ece", "Calibration error (%)"),
        ("repeat3", "Repeated trigrams (%)"),
    ]
    prior = read(BASE / "summary.json")
    for ax, (key, label) in zip(axes.flat, fields, strict=True):
        for arm, color, marker, desc in zip(
            ARMS,
            ["#235381", "#bc501a"],
            ["o", "s"],
            ["Original CE", "Generated CE"],
            strict=True,
        ):
            values = {int(t) // 1000000: d[arm] for t, d in history.items()}
            if key != "recovery":
                values = {2: prior[f"{arm}-{START}"], **values}
            scores = [
                v["recovery"]["recovery"] if key == "recovery" else v["metrics"][key]
                for v in values.values()
            ]
            ax.plot(
                list(values),
                np.array(scores) * (1 if key == "nll" else 100),
                marker=marker,
                color=color,
                label=desc,
                lw=2,
            )
        ax.set_title(label, loc="left", weight="bold", size=11)
        ax.set_xticks(list(values), [f"{x}M" for x in values])
        ax.margins(y=0.25)
        style(ax)
    axes[0, 0].legend(frameon=False, fontsize=9)
    save(fig, root / "curves")


def save(fig, path):
    fig.savefig(path.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def pareto(root, history, costs):
    depth = read(root / "depth.json")
    prior = read(BASE / "depth.json")
    if depth["ids"] != prior["ids"] or depth["target"] != max(map(int, history)):
        raise ValueError("unmatched depth comparison")
    series = {}
    for tag, row in [("current", depth), ("historical", prior)]:
        points = {
            k: (v["means"]["gflops"], 100 * v["means"]["accuracy"])
            for k, v in row["summary"].items()
        }
        series[tag] = dict(points=points, frontier=frontier(points))
    points = {
        f"{arm}-{t}": (
            costs[t][arm]["cumulative_flops"] / 1e15,
            100 * history[t][arm]["metrics"]["final"],
        )
        for t in history
        for arm in ARMS
    }
    series["training"] = dict(points=points, frontier=frontier(points))
    save_json(root / "pareto.json", series)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.15), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.21, top=0.75, wspace=0.13)
    fig.text(
        0.065,
        0.91,
        "MiniBasil   /   Accuracy versus inference work",
        fontsize=17,
        color="#183149",
        weight="bold",
    )
    fig.text(
        0.065,
        0.837,
        "Matched batch-one prompts  ·  24 stories × 3 seeds  ·  first-block accuracy  ·  24-token decoding budget",
        fontsize=10,
    )
    labels = [
        "Historical  /  2M generated CE",
        f"Scaling endpoint  /  {depth['target'] // 1000000}M {depth['arm']} CE",
    ]
    for ax, tag, title in zip(axes, ["historical", "current"], labels, strict=True):
        pts = series[tag]["points"]
        front = series[tag]["frontier"]
        ax.plot(
            *zip(*(pts[k] for k in front)), color="#388577", ls="--", lw=1.6, zorder=1
        )
        for name, (x, y) in pts.items():
            adaptive = name == "adaptive"
            color = "#b24b19" if adaptive else "#244c77"
            ax.scatter(x, y, c=color, marker="D" if adaptive else "o", s=70, zorder=3)
            ax.annotate(
                "Adaptive" if adaptive else "Fixed " + name[-1],
                (x, y),
                xytext=(0, -18 if adaptive else 10),
                textcoords="offset points",
                ha="center",
                size=9,
                color=color,
            )
        ax.set_title(title, weight="bold", size=11, loc="left", color="#183149")
        ax.set_xlabel("Estimated GFLOPs per continuation", labelpad=10)
        ax.set_xlim(12, 30.5)
        ax.margins(y=0.25)
        style(ax)
    axes[0].set_ylabel("First-block token accuracy (%)")
    fig.text(
        0.065,
        0.045,
        "Dashed line: non-dominated point estimates within each panel. All coda reads and stopping checks included.",
        size=9,
    )
    save(fig, root / "pareto")


def run(root, mode):
    plt.rcParams.update(
        {"svg.fonttype": "none", "svg.hashsalt": "ce-scale", "font.size": 10}
    )
    history = read(root / "summary.json")
    if mode == "audit":
        audit(root, history)
        curves(root, history)
        return
    if mode == "plot":
        pareto(root, history, read(root / "audit.json"))
        return
    t = max(map(int, history))
    last = history[str(t)]
    eligible = [arm for arm in ARMS if all(screen(last[arm]).values())]
    if eligible:
        # IDs are zero-based indices from the shuffled review, not arm names.
        key = read(root / "key.json")
        coherent = set(read(root / "coherent.json"))
        eligible = [
            a
            for a in eligible
            if sum(
                k["arm"] == a and k["token"] == t and i in coherent
                for i, k in enumerate(key)
            )
            >= 6
        ]
    arm = max(eligible or ARMS, key=lambda a: last[a]["metrics"]["final"])
    if (root / "depth.json").exists():
        raise FileExistsError("do not overwrite completed timing runs")
    depth_run(root, target=t, arm=arm, adaptive=bool(eligible))
    pareto(root, history, read(root / "audit.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["audit", "depth", "plot"])
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    run(args.root, args.mode)
