"""Verify the paired screen and bootstrap unique questions, not edits or seed rows."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from statistics import mean, median


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf8"))


def per_question(test: dict) -> dict:
    responses = defaultdict(list)
    for edit in test["edits"]:
        if abs(edit["expected"]) != 1:
            raise ValueError("not a one-unit edit")
        responses[edit["id"]].append(edit)
    by_id = {}
    for row in test["rows"]:
        key = row["id"]
        a, b = row["answer"], row["prediction"]
        changes = responses[key]
        if len(changes) != 2 or {r["axis"] for r in changes} != {0, 1}:
            raise ValueError("incomplete interventions")
        by_id[key] = (
            float(row["correct"]),
            sum(x == y for x, y in zip(a, b)),
            max(len(a), len(b)),
            mean(r["changed"] for r in changes),
            mean(r["responsive"] for r in changes),
        )
    return by_id


def aggregate(rows):
    totals = [sum(values) for values in zip(*rows)]
    n = len(rows)
    return dict(
        exact=totals[0] / n,
        digit=totals[1] / totals[2],
        changed=totals[3] / n,
        responsive=totals[4] / n,
    )


def uncertainty(observations: dict, strata: list[list[str]], draws: int = 4000) -> dict:
    """Sample paired IDs within split and answer length; retain all seeds for each ID."""
    rng = random.Random(8043)
    all_keys = sum(strata, [])

    def estimate(keys):
        scores = {
            name: aggregate([r for k in keys for r in group[k]])
            for name, group in observations.items()
        }
        scores["token_minus_ce"] = {
            k: scores["token"][k] - scores["ce"][k] for k in scores["ce"]
        }
        return scores

    base = estimate(all_keys)
    samples = defaultdict(list)
    for _ in range(draws):
        score = estimate([q for s in strata for q in rng.choices(s, k=len(s))])
        for arm, record in score.items():
            for k, v in record.items():
                samples[arm, k].append(v)
    for (arm, k), series in samples.items():
        series.sort()
        base[arm][k] = dict(
            value=base[arm][k],
            ci95=[series[int(0.025 * draws)], series[int(0.975 * draws) - 1]],
        )
    return base


def optimization(folder: Path) -> dict:
    fit = load(folder / "fit.json")
    steps = [
        json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()
    ]
    if [r["tokens"] for r in steps] != list(range(120, 9121, 120)) or fit[
        "tokens"
    ] != 9120:
        raise ValueError("incomplete budget")
    if fit["sums"] != {str(i): 20 for i in range(19)}:
        raise ValueError("unbalanced stream")
    windows = []
    for i in range(0, 76, 19):
        windows.append(
            {
                key: mean(r[key] for r in steps[i : i + 19])
                for key in ("ce", "numerical", "validity_nll", "crps", "weighted")
            }
        )
    return dict(
        **fit,
        windows=windows,
        clipped=sum(r["clipped"] for r in steps),
        over_one=sum(r["preclip"] > 1 for r in steps),
        median_preclip=median(r["preclip"] for r in steps),
        median_ratio=median(r["ratio"] for r in steps),
    )


def report(root: Path) -> dict:
    c = load(root / "protocol.json")["settings"]
    observations = defaultdict(lambda: defaultdict(list))
    unique = set()
    strata = []
    report = {}
    tokens = 0
    for fold in c["folds"]:
        path = root / str(fold)
        data = load(path / "data.json")
        full = [r for rows in data.values() for r in rows]
        if len({tuple(sorted(r["args"][:2])) for r in full}) != 55:
            raise ValueError("combination contamination")
        keys = [r["id"] for r in data["test"]]
        if unique.intersection(keys):
            raise ValueError("reused test pair")
        unique.update(keys)
        strata.extend(
            [[r["id"] for r in data["test"] if len(r["answer"]) == n] for n in (1, 2)]
        )
        fold_summary = dict(controls={}, models={})
        for name, m in load(path / "baselines.json").items():
            fold_summary["controls"][name] = dict(
                answer=m["answer"], exact=m["exact"], digit=m["digit_accuracy"]
            )
            for key, row in per_question(m).items():
                observations[name][key].append(row)
        for seed in c["seeds"]:
            match = []
            for arm in ("ce", "token"):
                folder = path / f"{seed}-{arm}"
                opt = optimization(folder)
                match.append((opt["schedule"], opt["clip"], opt["checkpoint"]))
                tokens += opt["tokens"]
                metrics = load(folder / "metrics.json")
                for split, record in metrics.items():
                    if [(r["id"], r["answer"]) for r in record["rows"]] != [
                        (r["id"], r["answer"]) for r in data[split]
                    ]:
                        raise ValueError("unpaired scores")
                per = per_question(metrics["test"])
                for key, row in per.items():
                    observations[arm][key].append(row)
                score = aggregate(list(per.values()))
                for k, j in (
                    ("exact", "exact"),
                    ("digit", "digit_accuracy"),
                    ("responsive", "responsive"),
                    ("changed", "changed"),
                ):
                    if not math.isclose(metrics["test"][j], score[k]):
                        raise ValueError("score mismatch")
                fold_summary["models"][folder.name] = dict(
                    optimization=opt,
                    train=metrics["train"]["exact"],
                    val=metrics["validation"]["exact"],
                    test=score,
                    predictions=Counter(r["output"] for r in metrics["test"]["rows"]),
                )
            if match[0] != match[1]:
                raise ValueError("training pairing failed")
        report[fold] = fold_summary
    if tokens != 72960 or len(unique) != 20 or [len(s) for s in strata] != [5] * 4:
        raise ValueError("unexpected study design")
    return dict(
        training_tokens=tokens,
        questions=len(unique),
        folds=report,
        pooled=uncertainty(observations, strata),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/token-value"))
    args = parser.parse_args()
    result = report(args.root)
    (args.root / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf8"
    )
    for name, row in result["pooled"].items():
        print(name, {k: round(v["value"], 4) for k, v in row.items()})
