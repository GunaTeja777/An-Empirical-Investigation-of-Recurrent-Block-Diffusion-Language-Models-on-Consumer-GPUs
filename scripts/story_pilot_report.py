"""Audit the paired recovery panel, quantify uncertainty and plot saved curves only."""

from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import math

import numpy as np


def read(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def paired(a: list[dict], b: list[dict]) -> dict:
    """Macro top-1 difference, with draws clustered by story (not token)."""
    x, y = [np.array([s["per_story"] for s in levels]) for levels in (a, b)]
    if [s["t"] for s in a] != [s["t"] for s in b] or not np.array_equal(
        x[:, :, ::2], y[:, :, ::2]
    ):
        raise ValueError("different noise panel, changed counts or mode hits")
    n = x.shape[1]
    weights = np.random.default_rng(293).multinomial(n, [1 / n] * n, size=10000)
    d = x[:, :, 1] - y[:, :, 1]
    m = x[:, :, 0]
    differences = ((weights @ d.T) / (weights @ m.T)).mean(axis=1)
    return dict(
        delta=float((d.sum(axis=1) / m.sum(axis=1)).mean()),
        interval=np.quantile(differences, [0.025, 0.975]).tolist(),
    )


def expanding_unigram(rows: list, panel: list, milestones: list[int]) -> dict:
    """Check whether lower NLL can be explained by better marginal frequencies."""
    counts = Counter()
    held_out = Counter(i for x in panel for i in x["ids"][8:])
    seen = 0
    scores = {}
    for row in rows:
        seen += len(row["ids"])
        counts.update(row["ids"][8:])
        if seen in milestones:
            total = counts.total() + 0.1 * 4096
            mode = counts.most_common(1)[0][0]
            scores[seen] = dict(
                mode_id=mode,
                accuracy=held_out[mode] / held_out.total(),
                nll=-sum(
                    n * math.log((counts[i] + 0.1) / total) for i, n in held_out.items()
                )
                / held_out.total(),
            )
    if set(scores) != set(milestones):
        raise ValueError("unmatched training prefixes")
    return scores


def inspect_curve(root: Path, family: str, entry: dict, panel: list, mode: int) -> dict:
    folder = root / family
    slots = entry["tokens"]
    r = read(folder / f"curve-{slots}.json")
    if r["binding"] != sha(root / "protocol.json") or r["checkpoint"] != sha(
        folder / f"tokens-{slots}.pt"
    ):
        raise ValueError("checkpoint or protocol changed")
    updates = read(folder / f"updates-{slots}.json")
    norms = [x["grad_norm"] for x in updates]
    if not all(
        math.isfinite(x["loss"]) and math.isfinite(x["grad_norm"]) for x in updates
    ):
        raise ValueError("non-finite training statistics")
    rows = r["generation"]["rows"]
    if [x["id"] for x in rows] != [x["id"] for x in panel[:8]]:
        raise ValueError("different generation prompts")
    tokens = Counter(i for x in rows for i in x["ids"])
    full = r["levels"][-1]
    half = next(x for x in r["levels"] if x["t"] == 0.5)
    return dict(
        **entry,
        retained_half=half["retained"]["accuracy"],
        changed_half=half["changed"]["accuracy"],
        full_rotated=full["changed"]["rotated_accuracy"],
        full_time_gain=full["changed"]["time_gain"],
        full_flips=full["changed"]["rotation_flips"],
        full_blocks=full["blocks"],
        full_mode=sum(i == mode for p in panel for i in p["ids"][8:])
        / (full["blocks"] * 8),
        generation_mode_share=tokens[mode] / max(1, tokens.total()),
        generation_top=tokens.most_common(3),
        generation_unique=len(tokens),
        generation_tokens=tokens.total(),
        generation_tokens_s=r["generation"]["tokens_s"],
        sample=rows[0]["generated"],
        gradient_p95=float(np.quantile(norms, 0.95)),
        gradient_max=max(norms),
        changed_by_t=[x["changed"]["accuracy"] for x in r["levels"]],
    )


def plot(report: dict, dest: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update(
        {"svg.fonttype": "none", "svg.hashsalt": "story-pilot", "font.size": 10}
    )
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), layout="constrained")
    fields = [
        ("recovery", "Changed-token recovery", True, report["mode"]),
        ("uniform", "Uniform start · token accuracy", True, report["uniform_mode"]),
        ("nll", "Uniform start · NLL (nats)", False, report["unigram_nll"]),
        ("context", "Rotated − real NLL (nats)", False, 0.0),
        ("repeat3", "Repeated trigrams", True, None),
        ("distinct2", "Distinct bigrams", True, None),
    ]
    for ax, (key, title, pct, line) in zip(axes.flat, fields, strict=True):
        for f, color, marker in [("ce", "#007272", "o"), ("duo", "#ac4915", "s")]:
            rows = report["curves"][f][1:]
            ax.plot(
                [r["tokens"] / 1000 for r in rows],
                [r["metrics"][key] for r in rows],
                color=color,
                marker=marker,
                label=f.upper(),
                linewidth=2,
            )
        if line is not None:
            ax.axhline(line, color="#596673", ls="--", lw=1)
        if pct:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(bottom=0)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xticks([100, 250, 500, 1000])
        ax.set_xlabel("Input tokens (thousands)")
        ax.grid(axis="y", alpha=0.23)
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[0].legend(frameon=False, loc="lower right")
    fig.suptitle(
        "TinyStories  ·  fixed four loops  /  64 validation stories  /  8 native continuations",
        fontsize=15,
    )
    fig.text(
        0.5,
        -0.04,
        "Dashed: frozen training mode, smoothed unigram NLL, or zero context gain. One training seed.",
        ha="center",
    )
    fig.savefig(dest, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def report(root: Path) -> dict:
    pilot = read(root / "summary.json")
    protocol = read(root / "protocol.json")["protocol"]
    base = Path("runs/story-sweep/selection.json")
    if sha(base) != protocol["independent"]:
        raise ValueError("control file changed")
    sweep = read(base)
    source = Path("runs/stories/data")
    panel = read(source / "validation.json")
    if (
        sha(source / "manifest.json") != protocol["data"]["source"]
        or sha(root / "data/extra.json") != protocol["data"]["sha256"]
        or any(
            sha(source / name) != read(source / "manifest.json")["sha256"][name]
            for name in ("validation.json", "train.json")
        )
    ):
        raise ValueError("data changed")
    all_steps = sorted({r["tokens"] for rows in pilot["curves"].values() for r in rows})
    unigram = expanding_unigram(
        read(source / "train.json") + read(root / "data/extra.json"), panel, all_steps
    )
    first = sweep["trials"][sweep["winners"]["ce"]]["levels"]
    mode = first[0]["mode_id"]
    result = dict(
        mode=pilot["curves"]["ce"][0]["macro"]["frequency"],
        unigram_nll=first[-1]["all_unigram"],
        expanding_unigram=unigram,
        plateau=pilot["plateau"],
        curves={},
        sampler={},
        duo_minus_ce={},
    )
    by_family = {}
    for f, history in pilot["curves"].items():
        reference = sweep["trials"][sweep["winners"][f]]
        stats = read(root / "checks" / f"{f}-variance.json")["stats"]
        arms = {k: v["trace"] for k, v in stats.items()}
        result["curves"][f] = []
        by_family[f] = {}
        for row in history:
            t = row["tokens"]
            info = inspect_curve(root, f, row, panel, mode)
            result["curves"][f].append(info)
            levels = read(root / f / f"curve-{t}.json")["levels"]
            by_family[f][t] = levels
            paired(levels, first)
            if t == 98304:
                result["sampler"][f] = dict(
                    trace=arms,
                    trace_reduction=1 - arms["stratified"] / arms["independent"],
                    independent=reference["decision"]["recovery"],
                    stratified=info["macro"]["recovery"],
                    stratified_minus_independent=paired(levels, reference["levels"]),
                )
    for t in sorted(by_family["duo"].keys() & by_family["ce"].keys()):
        result["duo_minus_ce"][t] = paired(by_family["duo"][t], by_family["ce"][t])
    result["uniform_mode"] = result["curves"]["ce"][0]["full_mode"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/story-pilot"))
    root = parser.parse_args().root
    summary = report(root)
    (root / "report.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    plot(summary, root / "learning.svg")
    print(json.dumps(summary["sampler"], indent=2))
