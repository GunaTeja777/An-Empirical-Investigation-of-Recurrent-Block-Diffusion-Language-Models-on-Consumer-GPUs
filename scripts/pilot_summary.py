"""Verify checkpoint and evaluation artifacts without rerunning a model."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def history(root: Path, verify: bool) -> list[dict]:
    runs = {}
    common_ids = None
    result = []
    for p in sorted((root / "samples").glob("*.json")):
        item = read_json(p)
        t = item["total_tokens"]
        if t != 100000 * (len(result) + 1):
            raise ValueError("nonconsecutive checkpoint")
        snap = root / item["checkpoint"].replace(chr(92), "/")
        if verify and checksum(snap) != item["sha256"]:
            raise ValueError(f"changed weights at {t}")
        rows = item["rows"]
        ids = [row["id"] for row in rows]
        if common_ids is None:
            common_ids = ids
        if ids != common_ids or len(set(ids)) != 9:
            raise ValueError("validation questions changed")
        stage = snap.parent.name
        log = snap.parent / "train.jsonl"
        if stage not in runs:
            runs[stage] = [json.loads(line) for line in log.read_text().splitlines()]
        rec = item["training"]
        val = item["validation"]
        window = [
            step
            for step in runs[stage]
            if rec["tokens"] - 100000 < step["tokens"] <= rec["tokens"]
        ]
        if not window or window[-1]["tokens"] != rec["tokens"]:
            raise ValueError("incomplete milestone log")
        prev = window[0]["step"] - 1
        last = runs[stage][prev - 1]["supervised_tokens"] if prev else 0
        weight = 0
        total = 0.0
        for step in window:
            count = step["supervised_tokens"] - last
            if count <= 0 or not math.isfinite(step["loss"]):
                raise ValueError("bad supervised count or loss")
            total += count * step["loss"]
            weight += count
            last = step["supervised_tokens"]
        seconds = sum(step["step_seconds"] for step in window)
        if sum(step["step_tokens"] for step in window) != 100000:
            raise ValueError("incorrect checkpoint interval")
        result.append(
            dict(
                tokens=t,
                stage=stage,
                step=rec["step"],
                updates=len(window),
                supervised=weight,
                train_loss=total / weight,
                validation_loss=rec["validation_loss"],
                seconds=seconds,
                tokens_s=100000 / seconds,
                peak_mib=rec["peak_mib"],
                correct=sum(r["correct"] for r in rows),
                completed=sum(r["complete"] for r in rows),
                eos=sum(r["eos"] for r in rows),
                padding_rate=val["padding_rate"],
                sample=rows[0]["output"],
                checkpoint=snap.relative_to(root).as_posix(),
                sha256=item["sha256"],
            )
        )
    return result


def compare(root: Path, history_rows: list[dict]) -> dict:
    if len(history_rows) != 10:
        raise ValueError("training incomplete")
    lock = read_json(root / "calibration/policy.json")
    if (
        lock["split"] != "validation"
        or lock["binding"]["checkpoint"] != history_rows[-1]["sha256"]
    ):
        raise ValueError("wrong calibration data or weights")
    # Reconcile paired results against the actual manifest, not just one another.
    if checksum(root / "data/manifest.json") != lock["binding"]["data"]:
        raise ValueError("different manifest from calibration")
    manifest = read_json(root / "data/manifest.json")
    for name, expected in manifest["sha256"].items():
        if checksum(root / "data" / name) != expected:
            raise ValueError(f"changed data: {name}")
    test = [
        json.loads(line)
        for line in (root / "data/test.jsonl")
        .read_text(encoding="utf8")
        .splitlines()[:45]
    ]
    ids = [(r["id"], r["question"], r["answer"]) for r in test]
    table = {}
    matched = {}
    for name in ("fixed-1", "fixed-2", "fixed-3", "fixed-4", "adaptive"):
        data = read_json(root / "heldout" / (name + ".json"))
        rows = data["rows"]
        if data["split"] != "test" or data["binding"] != lock["binding"]:
            raise ValueError("incompatible protocol")
        keys = [(r["id"], r["question"], r["answer"]) for r in rows]
        if (
            ids != keys
            or len({key[0] for key in keys}) != 45
            or set(Counter(r["kind"] for r in rows).values()) != {5}
        ):
            raise ValueError("test set pairing failed")
        s = data["summary"]
        for k in ("layers", "flops", "tokens", "seconds"):
            if not math.isclose(s["total_" + k], sum(r[k] for r in rows)):
                raise ValueError(f"inconsistent {k} accounting")
        if (
            data["mode"] != name
            or data["selection"] != lock["selected"]
            or s["pad_tokens"] != sum(r["pad_tokens"] for r in rows)
            or not math.isclose(s["padding_rate"], s["pad_tokens"] / s["total_tokens"])
            or not math.isclose(
                s["accuracy"], sum(r["correct"] for r in rows) / len(rows)
            )
            or not math.isclose(
                s["loops"],
                sum(r["loops"] for r in rows) / sum(r["passes"] for r in rows),
            )
        ):
            raise ValueError("inconsistent mode, policy or measured metrics")
        if any(
            r["layers"] != r["passes"] + 2 * r["loops"] + 3 * r["reads"] for r in rows
        ):
            raise ValueError("layer count mismatch")
        if any(r["overflow"] for r in rows):
            raise ValueError("context overflow")
        matched[name] = rows
        table[name] = dict(
            **s,
            correct=sum(r["correct"] for r in rows),
            completed=sum(r["complete"] for r in rows),
            total_passes=sum(r["passes"] for r in rows),
            total_loop_visits=sum(r["loops"] for r in rows),
            total_readouts=sum(r["reads"] for r in rows),
            total_checks=sum(r["checks"] for r in rows),
            probe_flops_total=sum(r["probe_flops"] for r in rows),
            distinct_outputs=len({r["output"] for r in rows}),
            most_common=Counter(r["output"] for r in rows).most_common(3),
        )
    fixed = matched["fixed-4"]
    adaptive = matched["adaptive"]
    train = {
        r["id"]
        for r in (
            json.loads(line)
            for line in (root / "data/train.jsonl")
            .read_text(encoding="utf8")
            .splitlines()
        )
    }
    validation = {
        json.loads(line)["id"]
        for line in (root / "data/validation.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    }
    if (train | validation) & {key[0] for key in ids}:
        raise ValueError("split overlap")
    return dict(
        policy=lock["selected"],
        heldout=table,
        paired=read_json(root / "figures/comparison.json")["paired"],
        identical_outputs=sum(
            a["output"] == b["output"] for a, b in zip(fixed, adaptive)
        ),
        gained=sum(not a["correct"] and b["correct"] for a, b in zip(fixed, adaptive)),
        lost=sum(a["correct"] and not b["correct"] for a, b in zip(fixed, adaptive)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/pilot-1m"))
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    rows = history(args.root, not args.progress)
    for r in rows:
        print(
            r["tokens"],
            r["stage"],
            "train %.3f val %.3f" % (r["train_loss"], r["validation_loss"]),
            r["correct"],
            r["completed"],
            r["eos"],
            r["padding_rate"],
            round(r["tokens_s"]),
            round(r["peak_mib"]),
            ascii(r["sample"]),
        )
    if args.progress:
        return
    summary = compare(args.root, rows)
    seconds = sum(r["seconds"] for r in rows)
    summary.update(
        history=rows,
        updates=sum(r["updates"] for r in rows),
        training_seconds=seconds,
        training_gpu_hours=seconds / 3600,
        aligned_tokens_s=1e6 / seconds,
        supervised_tokens=sum(r["supervised"] for r in rows),
        peak_mib=max(r["peak_mib"] for r in rows),
    )
    (args.root / "pilot.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
