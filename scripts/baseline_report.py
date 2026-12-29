"""Audit the baseline screen, summarize learning curves and export a standalone plot."""

from collections import Counter, defaultdict
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

FAMILIES = ("ar", "ce", "duo")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def wilson(hits: int, n: int):
    z = 1.96
    p = hits / n
    center = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [
        max(0.0, (center - half) / (1 + z * z / n)),
        min(1.0, (center + half) / (1 + z * z / n)),
    ]


def metrics(obj, expected):
    rows = obj["rows"]
    if [(r["id"], r["answer"]) for r in rows] != [
        (r["id"], r["answer"]) for r in expected
    ]:
        raise ValueError("unpaired rows")
    n = len(rows)
    hits = sum(r["correct"] for r in rows)
    denom = sum(max(len(r["answer"]), len(r["prediction"])) for r in rows)
    digit = (
        sum(sum(x == y for x, y in zip(r["answer"], r["prediction"])) for r in rows)
        / denom
    )
    if hits / n != obj["exact"] or digit != obj["digit_accuracy"]:
        raise ValueError("incorrect aggregate")
    return dict(
        n=n,
        hits=hits,
        exact=hits / n,
        ci95=wilson(hits, n),
        digit=digit,
        complete=mean(r["complete"] for r in rows),
        eos=mean(r["eos"] for r in rows),
        distinct=len({r["output"] for r in rows}),
        common=Counter(r["output"] for r in rows).most_common(3),
    )


def rank(row):
    v = row["val"]
    return (v["exact"], v["digit"], v["complete"], -row["lr"])


def dependence(groups: dict[str, list[dict]]) -> dict:
    """Post-hoc null: pair each prediction with every other answer in its grade."""
    rows = [r for group in groups.values() for r in group]
    size = len(next(iter(groups.values())))
    if size < 2 or any(len(group) != size for group in groups.values()):
        raise ValueError("balanced levels required")
    shifts = []
    for offset in range(1, size):
        pairs = [
            (r["prediction"], group[(i + offset) % size]["answer"])
            for group in groups.values()
            for i, r in enumerate(group)
        ]
        hits = sum(p == a for p, a in pairs)
        matches = sum(sum(x == y for x, y in zip(p, a)) for p, a in pairs)
        shifts.append((hits, matches / sum(max(len(p), len(a)) for p, a in pairs)))

    def ones(key):
        digits = [c for r in rows for c in r[key] if c.isdigit()]
        return digits.count("1") / len(digits) if digits else None

    return dict(
        fraction_one=ones("prediction"),
        reference_fraction_one=ones("answer"),
        rotated_mean_hits=mean(h for h, _ in shifts),
        rotated_mean_digit=mean(d for _, d in shifts),
        rotations=len(shifts),
    )


def report(root: Path):
    out = root / "sweep"
    data = root / "graded"
    protocol = read(out / "protocol.json")
    selected = read(out / "selection.json")
    config = protocol["settings"]
    if (
        hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest()
        != protocol["data"]
    ):
        raise ValueError("manifest mismatch")
    seen = set()
    panels = {}
    for name, meta in read(data / "manifest.json")["splits"].items():
        file = data / (name + ".jsonl")
        if hashlib.sha256(file.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError("changed dataset")
        panels[name] = [
            json.loads(line) for line in file.read_text(encoding="utf8").splitlines()
        ]
        for r in panels[name]:
            if r["id"] in seen:
                raise ValueError("duplicate ID")
            seen.add(r["id"])
    curves = {}
    assessment = {}
    total_seconds = 0.0
    budget = 0
    final = []
    for family in FAMILIES:
        screen = []
        for lr in config["rates"]:
            key = family + "-" + str(lr)
            path = out / key
            rows = []
            winner = selected["rates"][family] == lr
            for step in [16, 32, 64] + ([128] if winner else []):
                entry = read(path / f"curve-{step}.json")
                if (
                    entry["tokens"] != step * 768
                    or entry["lr"] != lr
                    or entry["family"] != family
                ):
                    raise ValueError("wrong run metadata")
                row = {
                    k: v
                    for k, v in entry.items()
                    if k not in ("model", "train", "validation")
                }
                row.update(
                    train=metrics(entry["train"], panels["train"][:128]),
                    val=metrics(entry["validation"], panels["validation"]),
                )
                rows.append(row)
                if step == 64:
                    screen.append(row)
            if sum(r["updates"] for r in rows) != row["step"]:
                raise ValueError("bad continuation")
            total_seconds += row["seconds"]
            budget += row["tokens"]
            curves[key] = rows
            if not winner:
                continue
            final.append(row)
            evaluation = {}
            for split in ("test", "ood_range", "ood_template"):
                scores = read(path / (split + ".json"))
                panel = metrics(scores, panels[split])
                grouped = defaultdict(list)
                for r in scores["rows"]:
                    grouped[r["level"]].append(r)
                panel["levels"] = {
                    k: dict(n=len(v), hits=sum(r["correct"] for r in v))
                    for k, v in grouped.items()
                }
                panel["dependence"] = dependence(grouped)
                evaluation[split] = panel
            assessment[family] = dict(
                lr=lr,
                tokens_s=row["tokens_s"],
                peak_mib=max(r["peak_mib"] for r in rows),
                seconds_per_million=1e6 / row["tokens_s"],
                evaluations=evaluation,
            )
        if max(screen, key=rank)["lr"] != selected["rates"][family]:
            raise ValueError("rate selection mismatch")
    if (
        selected["overall"] != max(final, key=rank)["family"]
        or selected["diffusion"] != max(final[1:], key=rank)["family"]
    ):
        raise ValueError("family selection mismatch")
    return dict(
        settings=config,
        hardware=protocol["hardware"],
        choices=selected,
        aligned_tokens=budget,
        timed_seconds=total_seconds,
        curves=curves,
        final=assessment,
    )


def chart(summary: dict, path: Path):
    """No GUI dependencies. All series use the rate chosen at the 49K validation checkpoint."""
    colors = {"ar": "#1d4ed8", "ce": "#b45309", "duo": "#047857"}
    titles = {"ar": "Autoregressive", "ce": "Denoising CE", "duo": "DUO"}
    text = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="455" viewBox="0 0 1050 455">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial,sans-serif" fill="#17273e" font-size="14">',
    ]

    def label(x, y, s, size=14, anchor="start"):
        text.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{s}</text>'
        )

    def line(x, y, x2, y2, color, w=1):
        text.append(
            f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}"/>'
        )

    label(32, 34, "MiniBasil  /  generation as training budget increases", 22)
    label(
        32,
        59,
        "Validation-selected learning rates  ·  fixed four-loop diffusion  ·  one initialization seed",
    )
    data = {
        k: summary["curves"][f"{k}-{lr}"]
        for k, lr in summary["choices"]["rates"].items()
    }
    for i, family in enumerate(FAMILIES):
        lx = 48 + i * 335
        line(lx, 89, lx + 28, 89, colors[family], 3)
        label(lx + 36, 94, f"{titles[family]}   ({data[family][0]['lr']:g})")
    for col, (split, key, title) in enumerate(
        (
            ("train", "exact", "Seen panel · exact match"),
            ("val", "exact", "Validation · exact match"),
            ("val", "digit", "Validation · digit accuracy"),
        )
    ):
        x0 = 63 + col * 339
        label(x0, 130, title, 16)
        maximum = max(r[split][key] * 100 for rows in data.values() for r in rows)
        ceiling = max(2 if key == "exact" else 10, math.ceil(maximum / 2) * 2)
        for i in range(5):
            y = 358 - 50 * i
            line(x0, y, x0 + 264, y, "#dce3eb")
            label(x0 - 9, y + 5, f"{ceiling * i / 4:g}%", 12, "end")
        for j, t in enumerate(("12.3", "24.6", "49.2", "98.3")):
            label(x0 + 88 * j, 382, t, 13, "middle")
        for family in FAMILIES:
            points = [
                (x0 + i * 88, 358 - 200 * r[split][key] * 100 / ceiling)
                for i, r in enumerate(data[family])
            ]
            for (x, y), (x2, y2) in zip(points, points[1:]):
                line(x, y, x2, y2, colors[family], 2.4)
            for x, y in points:
                text.append(
                    f'<circle cx="{x}" cy="{y}" r="4" fill="{colors[family]}"/>'
                )
    label(525, 411, "Aligned training tokens (thousands, log₂ spacing)", 15, "middle")
    label(
        525,
        438,
        "128 questions per panel. Axes differ; overlapping series may coincide. No test questions used for selection.",
        13,
        "middle",
    )
    path.write_text("\n".join(text + ["</g></svg>"]), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/baseline"))
    root = parser.parse_args().root
    s = report(root)
    (root / "summary.json").write_text(
        json.dumps(s, indent=2, allow_nan=False), encoding="utf8"
    )
    chart(s, root / "curves.svg")
    print(s["choices"], s["aligned_tokens"], s["timed_seconds"])
