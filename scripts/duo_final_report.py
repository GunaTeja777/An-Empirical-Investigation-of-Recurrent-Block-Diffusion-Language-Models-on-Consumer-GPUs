"""Verify the bounded DUO series, mask excerpts and plot fixed-depth operating points."""

from collections import Counter
from pathlib import Path
import argparse
import random
from statistics import mean

from experiments.duo_final import (
    CE,
    CONTINUE,
    NOISE,
    OFFSETS,
    PARENT,
    RAW,
    ROOT,
    START,
    STEP,
    TARGETS,
    gate,
    prefix,
)
from experiments.story_progress import compare
from minibasil.runtime import digest, save_json
from scripts.baseline_report import read
from scripts.story_scale_report import frontier, plt, save, screen, style


def check_chain(root: Path, history: dict) -> dict:
    folder = root / "duo"
    binding = digest(root / "protocol.json")
    manifest = read(root / "data/manifest.json")
    prefix()
    if digest(root / "data/train.part") != RAW or len(manifest["files"]) != 60:
        raise ValueError("incomplete source")
    for name, sha in manifest["files"].items():
        if digest(root / "data" / name) != sha:
            raise ValueError(name)
    previous = digest(CONTINUE / "duo" / f"tokens-{START}.pt")
    if previous != PARENT:
        raise ValueError("DUO parent changed")
    ce = read(CE / "summary.json")["5000000"]
    for arm in ("original", "generated"):
        if digest(CE / arm / "tokens-5000000.pt") != ce[arm]["checkpoint"]:
            raise ValueError("CE endpoint changed")
    if tuple(map(int, history)) != TARGETS[: len(history)]:
        raise ValueError("missing milestone")
    start, step, streak = START, 1957, 0
    results = {}
    for token, row in history.items():
        end = int(token)
        records, logs = [], []
        for t in range(start + STEP, end + 1, STEP):
            r = read(folder / f"train-{t}.json")
            log = read(folder / f"updates-{t}.json")
            if (r["parent"], r["binding"], r["tokens"], r["checkpoint"]) != (
                previous,
                binding,
                t,
                digest(folder / f"tokens-{t}.pt"),
            ) or [x["step"] for x in log] != list(range(step + 1, step + 327)):
                raise ValueError(f"broken checkpoint chain: {t}")
            step += 326
            if r["step"] != step or sum(x["targets"] for x in log) != 229160:
                raise ValueError(f"exposure: {t}")
            previous = r["checkpoint"]
            records.append(r)
            logs.extend(log)
        if row["checkpoint"] != previous:
            raise ValueError("checkpoint used for scoring changed")
        if end > START:
            old = history[str(start)]
            decision = gate(old, row, streak)
            if old.get("decision", {}).get("stop") or decision != row["decision"]:
                raise ValueError("stopping decision")
            streak = decision["streak"]
            seconds = sum(r["interval_seconds"] for r in records)
            targets = sum(x["targets"] for x in logs)
            results[token] = dict(
                seconds=seconds,
                tokens_s=(end - start) / seconds,
                peak_mib=max(r["peak_mib"] for r in records),
                steps=len(logs),
                targets=targets,
                flops=sum(r["flops"] for r in records),
                loss=sum(x["loss"] * x["targets"] for x in logs) / targets,
                max_grad=max(x["grad_norm"] for x in logs),
                clipped=sum(x["grad_norm"] > 10 for x in logs),
                max_loss=max(x["loss"] for x in logs),
                total_seconds=records[-1]["seconds"],
            )
        start = end
    return results


def review(root: Path, history: dict) -> dict:
    folder = root / "duo"
    pairs = read(NOISE / "sentence-pairs.json")
    cases, results = [], {}
    prev = None
    for token, row in history.items():
        hits = Counter()
        tasks = []
        for depth in range(1, 5):
            for offset in OFFSETS:
                draw = read(folder / f"eval-{token}-{depth}-{offset}.json")
                if (draw["checkpoint"], draw["offset"], draw["depth"]) != (
                    row["checkpoint"],
                    offset,
                    depth,
                ):
                    raise ValueError("misaligned draw")
                if depth != 4:
                    continue
                tasks.append(draw["tasks"]["metrics"])
                for prediction, pair in zip(
                    draw["tasks"]["predictions"], pairs, strict=True
                ):
                    hits.update(
                        v["word"]
                        for y, v in zip(prediction, pair["variants"], strict=True)
                        if y == v["answer"]
                    )
                for j, s in enumerate(draw["generation"]["rows"][:4]):
                    cases.append(
                        (
                            dict(prompt=s["prompt"], text=s["text"]),
                            dict(token=token, offset=offset, index=j),
                        )
                    )
        confirm = read(folder / f"confirmation-{token}.json")
        if confirm["checkpoint"] != row["checkpoint"] or confirm["offset"] != 300000:
            raise ValueError("misaligned confirmation")
        points = {
            d: (v["timing"]["flops"], v["metrics"]["final"])
            for d, v in row["depths"].items()
        }
        results[token] = dict(
            criteria=screen(row),
            correct_words=dict(hits),
            frontier=frontier(points),
            by_kind={
                kind: {k: mean(t[kind][k] for t in tasks) for k in tasks[0][kind]}
                for kind in tasks[0]
            },
            confirmation_delta=compare(confirm["stats"], prev) if prev else None,
        )
        prev = confirm["stats"]
    random.Random(54217).shuffle(cases)
    save_json(root / "review.json", [x for x, _ in cases])
    save_json(root / "key.json", [key for _, key in cases])
    scores = root / "coherent.json"
    if scores.exists():
        ratings = read(scores)
        if ratings["review_sha256"] != digest(root / "review.json"):
            raise ValueError("review set changed")
        passed = ratings["passed_one_based"]
        if len(passed) != len(set(passed)) or not set(passed) <= set(
            range(1, len(cases) + 1)
        ):
            raise ValueError("invalid review indices")
        counts = Counter(cases[i - 1][1]["token"] for i in passed)
        for token, r in results.items():
            r["coherent"] = counts[token]
            r["criteria"]["coherence"] = counts[token] >= 6
            r["eligible"] = all(r["criteria"].values())
    return results


def plots(root: Path, history: dict) -> None:
    x = [int(t) / 1e6 for t in history]
    rows = list(history.values())
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), layout="constrained")
    fig.suptitle(
        "MiniBasil   /   DUO at four loops   •   TinyStories validation",
        weight="bold",
        color="#17344e",
    )
    fields = [
        ("Changed-token recovery (%)", "recovery", "recovery", "frequency", "Mode"),
        ("Native accuracy (%)", "metrics", "final", "final", "Confirmation"),
        ("Write NLL (nats)", "metrics", "nll", "nll", "Confirmation"),
        ("Fact completion (%)", "facts", "free", "both", "Both correct"),
        ("Calibration error (%)", "metrics", "ece", None, None),
        ("Repeated trigrams (%)", "metrics", "repeat3", None, None),
    ]
    for ax, (label, group, key, extra, name) in zip(axes.flat, fields, strict=True):
        scale = 1 if key == "nll" else 100
        ax.plot(
            x,
            [r[group][key] * scale for r in rows],
            "o-",
            color="#215685",
            lw=2,
            label="Free" if group == "facts" else "Main",
        )
        if extra:
            other = "confirm" if group == "metrics" else group
            ax.plot(
                x,
                [r[other][extra] * scale for r in rows],
                "s--",
                color="#b24d27",
                label=name,
            )
            ax.legend(frameon=False, fontsize=8)
        ax.set_title(label, loc="left", size=11, weight="bold")
        ax.set_xticks(x, [f"{n:g}M" for n in x])
        ax.margins(y=0.22)
        style(ax)
    save(fig, root / "curves")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    fig.suptitle(
        "Fixed-depth DUO   /   Native decoding • four passes per block",
        weight="bold",
        color="#17344e",
    )
    for ax, key, label in zip(
        axes,
        ["final", "nll"],
        [
            "Story token accuracy (%) • higher is better",
            "Write NLL (nats) • lower is better",
        ],
        strict=True,
    ):
        for n, r, color, marker in zip(
            x, rows, ["#647486", "#357a91", "#477339", "#8b4893", "#b24d27"], "os^DX"
        ):
            vals = [r["depths"][str(d)] for d in range(1, 5)]
            costs = [a["timing"]["flops"] / 704 / 1e9 for a in vals]
            scale = 100 if key == "final" else 1
            scores = [a["metrics"][key] * scale for a in vals]
            ax.plot(costs, scores, marker=marker, color=color, label=f"{n:g}M", lw=1.6)
        ax.set_xticks(costs, [f"{v:.2f}\n{d}L" for d, v in enumerate(costs, 1)])
        ax.set_xlabel("Estimated GFLOPs per 8-token block   /   loops")
        ax.set_title(label, loc="left", weight="bold", size=11)
        ax.margins(y=0.2)
        style(ax)
    axes[0].legend(frameon=False, fontsize=9, ncols=2)
    save(fig, root / "pareto")


def main(root: Path) -> None:
    h = read(root / "summary.json")
    last = list(h)[-1]
    if int(last) != TARGETS[-1] and not h[last]["decision"]["stop"]:
        raise ValueError("not a terminal milestone")
    costs = check_chain(root, h)
    evaluation = review(root, h)
    save_json(root / "audit.json", dict(training=costs, evaluation=evaluation))
    plots(root, h)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    main(parser.parse_args().root)
