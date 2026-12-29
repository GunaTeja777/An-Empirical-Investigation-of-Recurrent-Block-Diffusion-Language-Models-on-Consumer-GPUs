"""Crossed, paired bootstrap over common question IDs and independent training seeds."""

from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from minibasil.runtime import save_json


def paired(pairs: list[tuple[dict, dict]], draws: int = 2000) -> dict:
    arrays = []
    seeds = set()
    keys = None
    for a, b in pairs:
        if (
            a["seed"] != b["seed"]
            or a["seed"] in seeds
            or a["binding"] != b["binding"]
            or a["split"] != b["split"]
            or a["mode"] != "fixed-4"
            or b["mode"] != "adaptive"
        ):
            raise ValueError("unpaired runs")
        seeds.add(a["seed"])
        left, right = ({r["id"]: r for r in obj["rows"]} for obj in (a, b))
        if keys is None:
            keys = sorted(left)
        if sorted(left) != keys or sorted(right) != keys:
            raise ValueError("unpaired prompts")
        arrays.append(
            [
                [
                    float(right[k]["correct"]) - float(left[k]["correct"]),
                    left[k]["flops"],
                    right[k]["flops"],
                    left[k]["seconds"],
                    right[k]["seconds"],
                ]
                for k in keys
            ]
        )
    x = np.asarray(arrays)

    def estimate(z):
        acc, f0, f1, t0, t1 = z.mean(axis=(0, 1))
        if f0 <= 0:
            raise ValueError("no measurable baseline work")
        return [100 * acc, 100 * (1 - f1 / f0), 100 * (1 - t1 / t0)]

    rng = np.random.default_rng(471)
    estimates = []
    for _ in range(draws):
        sample = x[rng.integers(len(x), size=len(x))][
            :, rng.integers(len(keys), size=len(keys))
        ]
        if sample[:, :, 1].sum() > 0:
            estimates.append(estimate(sample))
    lo, hi = np.percentile(estimates, [2.5, 97.5], axis=0)
    values = estimate(x)
    names = ["accuracy_delta_pp", "compute_saved_pct", "latency_saved_pct"]
    return dict(
        seeds=sorted(seeds),
        questions=len(keys),
        metrics={
            n: dict(value=v, ci95=[low, high])
            for n, v, low, high in zip(names, values, lo, hi)
        },
        meets_point_targets=bool(values[0] >= -2 and values[1] >= 20),
        floor_warning=not any(r["correct"] for a, _ in pairs for r in a["rows"]),
        exploratory=len(seeds) < 3 or pairs[0][0]["split"] != "test",
    )


def report(dirs: list[Path], out: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = defaultdict(list)
    pairs = []
    protocol = None
    for folder in dirs:
        runs = {
            p.stem: json.loads(p.read_text(encoding="utf8"))
            for p in folder.glob("*.json")
            if p.stem.startswith("fixed-") or p.stem == "adaptive"
        }
        for name, obj in runs.items():
            key = (
                obj["split"],
                {k: v for k, v in obj["binding"].items() if k != "checkpoint"},
                [r["id"] for r in obj["rows"]],
            )
            if protocol is not None and protocol != key:
                raise ValueError(
                    "report only common split, sample and generation settings"
                )
            protocol = key
            points[obj["family"] + " " + name].append(obj["summary"])
        if "adaptive" in runs:
            pairs.append((runs["fixed-4"], runs["adaptive"]))
    if not points:
        raise ValueError("no benchmark results")
    out.mkdir(parents=True, exist_ok=True)
    result = dict(
        split=protocol[0],
        paired=paired(pairs) if pairs else None,
        means={
            label: {
                k: float(np.mean([s[k] for s in rows]))
                for k in rows[0]
                if all(s[k] is not None for s in rows)
            }
            for label, rows in points.items()
        },
    )
    save_json(out / "comparison.json", result)
    with plt.rc_context(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    ):
        floor = all(row["accuracy"] == 0 for rows in points.values() for row in rows)
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(9, max(3.4, 0.34 * len(points) + 1.4)),
            layout="constrained",
            sharey=True,
        )
        for ax, metric, scale, label in zip(
            axes,
            ("flops", "latency_ms"),
            (1e-9, 1.0),
            ("Estimated GFLOP / question", "Wall time / question (ms)"),
        ):
            for i, (name, rows) in enumerate(sorted(points.items())):
                x = np.array([s[metric] * scale for s in rows])
                y = np.array([100 * s["accuracy"] for s in rows])
                if floor:
                    color = "#af5023" if "adaptive" in name else "#236480"
                    bars = ax.barh(
                        name,
                        x.mean(),
                        height=0.58,
                        color=color,
                        xerr=x.std() if len(rows) > 1 else None,
                    )
                    ax.bar_label(
                        bars, fmt="%.2f" if scale < 1 else "%.0f", padding=4, fontsize=8
                    )
                    continue
                ax.errorbar(
                    x.mean(),
                    y.mean(),
                    xerr=x.std() if len(rows) > 1 else None,
                    yerr=y.std() if len(rows) > 1 else None,
                    fmt="*" if "adaptive" in name else "o",
                    ms=10 if "adaptive" in name else 5,
                    capsize=2,
                    label=name,
                    color=plt.get_cmap("tab10")(i % 10),
                )
            ax.set_axisbelow(True)
            ax.grid(axis="x" if floor else "both", alpha=0.18)
            ax.set_xlabel(label)
            if floor:
                ax.margins(x=0.21)
            else:
                ax.set_ylim(0, min(100, max(5, ax.get_ylim()[1] * 1.1)))
        if floor:
            axes[0].invert_yaxis()
        else:
            axes[0].set_ylabel("Exact match (%)")
            axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
        subtitle = (
            "No correct answers in any condition"
            if floor
            else "Exact match vs. inference cost"
        )
        seeds = max(map(len, points.values()))
        fig.suptitle(
            f"{subtitle}\nMiniBasil  /  {protocol[0]}  /  n = {len(protocol[2])}  /  {seeds} seed(s)",
            fontsize=11,
        )
        for suffix in ("png", "pdf"):
            fig.savefig(out / f"tradeoff.{suffix}", dpi=320)
        plt.close(fig)
    return result
