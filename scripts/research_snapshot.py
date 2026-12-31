"""Publish aggregate results and existing vector plots. Reads completed runs only."""

import hashlib
import json
from pathlib import Path

RUNS = Path("runs")
DOCS = Path("docs")


def snapshot() -> dict:
    sources = {}

    def read(name: str):
        path = RUNS / name
        data = path.read_bytes()
        sources[path.as_posix()] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    def scores(row: dict) -> dict:
        return {
            k: row[k]
            for k in (
                "checkpoint",
                "metrics",
                "facts",
                "passes",
                "exact_blocks",
                "confirm",
                "recovery",
                "timing",
                "decision",
            )
            if k in row
        }

    duo = read("duo-final/summary.json")
    audit = read("duo-final/audit.json")
    if tuple(map(int, duo)) != (1500000, 5000000, 10000000, 15000000, 20000000):
        raise ValueError("not the complete DUO series")
    results = {}
    for t, row in duo.items():
        if row["metrics"] != row["depths"]["4"]["metrics"]:
            raise ValueError("inconsistent reference depth")
        detail = audit["evaluation"][t]
        results[t] = dict(
            **scores(row),
            training_interval=audit["training"].get(t),
            changed_by_noise={
                str(x["t"]): x["changed"]["accuracy"] for x in row["levels"]
            },
            depths={
                d: dict(
                    **scores(v),
                    vs_four=v.get("vs_four", {}).get("story", {}).get("final"),
                )
                for d, v in sorted(row["depths"].items())
            },
            eligibility=detail["criteria"],
            coherent=detail["coherent"],
            by_task=detail["by_kind"],
            correct_words=detail["correct_words"],
            native_delta=row.get("vs_previous", {}).get("story", {}).get("final"),
        )
    return dict(
        notes="Fractions, nats, seconds, MiB and estimated FLOPs. See manuscript for panel sizes, sampling and denominators. No assessment examples included.",
        duo=results,
        ce_alignment={
            t: scores(r) for t, r in read("story-alignment/summary.json").items()
        },
        ce_depth_2m=read("story-alignment/depth.json")["summary"],
        ce_scaling={
            t: {arm: scores(r) for arm, r in arms.items()}
            for t, arms in read("story-scale/summary.json").items()
        },
        token_value=read("token-value/summary.json")["pooled"],
        source_sha256=sources,
    )


if __name__ == "__main__":
    data = snapshot()
    (DOCS / "results.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    for src, dest in [
        ("duo-final/curves.svg", "duo_learning.svg"),
        ("duo-final/pareto.svg", "duo_depth.svg"),
        ("story-scale/curves.svg", "ce_learning.svg"),
    ]:
        # Matplotlib emits trailing spaces on path-data lines. Preserve separators.
        lines = (RUNS / src).read_text(encoding="utf8").splitlines()
        (DOCS / dest).write_text(
            "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf8"
        )
