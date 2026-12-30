"""Bounded 2M -> 5M CE continuations. No hyperparameter search or DUO updates."""

import argparse
from pathlib import Path

import torch

from data.stories import WIDTH, fetch
from data.story_pilot import plan
from evaluation.stories import training_stats
from evaluation.story_recovery import probe_level, summarize_levels
from experiments.story_alignment import ROOT as BASE, OFFSETS, train_interval
from experiments.story_alignment_eval import validate_row, combine
from experiments.story_continue import fresh, restore
from experiments.story_mismatch import task_delta
from experiments.story_noise import CONTINUE, ROOT as NOISE, SOURCE, frozen, inputs
from experiments.story_progress import compare
from minibasil.runtime import digest, hardware, save_json
from scripts.baseline_report import read
from training.train import load_model

ROOT = Path("runs/story-scale")
ARMS = ("original", "generated")
START = 2000000
END = 5000000
STEP = 250000
RAW = "db3a69a434ba6495b5b6ca9fa6aa3402eafa8c145805ae4f6873899ff76749dc"
LIMITS = dict(both=0.01, forced=0.02, final=0.005, nll=0.05)


def decision(before, after):
    changes = {}
    for arm in ARMS:
        a, b = before[arm], after[arm]
        delta = {
            key: b[section][key] - a[section][key]
            for key, section in (
                ("both", "facts"),
                ("forced", "facts"),
                ("final", "metrics"),
                ("nll", "metrics"),
            )
        }
        delta["nll"] *= -1
        changes[arm] = delta
    gains = {
        key: any(row[key] >= limit - 1e-12 for row in changes.values())
        for key, limit in LIMITS.items()
    }
    return dict(improvement=changes, passed=gains, stop=not any(gains.values()))


def schedule():
    return plan(WIDTH, STEP)


def minibatches(rows, index):
    sizes = schedule()
    pos = index * sum(map(len, sizes))
    for lengths in sizes:
        group = rows[pos : pos + len(lengths)]
        if [len(r["ids"]) for r in group] != lengths:
            raise ValueError("wrong token schedule")
        pos += len(group)
        yield group


def prepare(root):
    cfg = read(SOURCE / "protocol.json")["protocol"]
    parent = read(BASE / "protocol.json")["protocol"]
    cal = read(NOISE / "calibration.json")
    if (
        digest(BASE / "windows.json") != parent["windows"]
        or parent["parent"] != cal["checkpoints"]["ce"]
    ):
        raise ValueError("changed parent data")
    previous = read(BASE / "windows.json")
    tok, panels, confirmation = inputs(
        exclude=previous + cal["tuning"], size=64, seed=91013
    )
    panels["calibration"] += cal["tuning"] + confirmation
    data = root / "data"
    data.mkdir(exist_ok=True, parents=True)
    path = data / "windows.json"
    meta = root / "protocol.json"
    raw = fetch(data, "train", 80 * 2**20)
    if (
        digest(data / "train.part") != RAW
        or raw[: 24 * 2**20] != (SOURCE / "data/train.part").read_bytes()
    ):
        raise ValueError("training source mismatch")
    sizes = [n for _ in range(START, END, STEP) for batch in schedule() for n in batch]
    if not path.exists():
        if meta.exists():
            raise ValueError("missing training data")
        old = (
            read(SOURCE / "data/extra.json")
            + read(CONTINUE / "data/windows.json")
            + previous
        )
        rows = fresh(
            tok, panels, old, raw, candidates_count=40000, sizes=sizes, seed=7734
        )
        save_json(path, rows)
    rows = read(path)
    if [len(r["ids"]) for r in rows] != sizes or len({r["id"] for r in rows}) != len(
        rows
    ):
        raise ValueError("wrong data exposure")
    parents = {}
    for arm in ARMS:
        chk = BASE / arm / f"tokens-{START}.pt"
        report = read(BASE / arm / f"train-{START}.json")
        if digest(chk) != report["checkpoint"] or report["binding"] != digest(
            BASE / "protocol.json"
        ):
            raise ValueError("changed parent weights")
        parents[arm] = report["checkpoint"]
    spec = dict(
        parents=parents,
        parent=parent["parent"],
        source=digest(BASE / "protocol.json"),
        sampler=parent["sampler"],
        seed_base=parent["seed_base"],
        every=parent["every"],
        lr=cfg["lr"]["ce"],
        raw=RAW,
        windows=digest(path),
        calibration=digest(NOISE / "calibration.json"),
        validation=parent["validation"],
        confirmation=confirmation,
        levels=cfg["levels"],
        pairs=digest(NOISE / "sentence-pairs.json"),
        offsets=list(OFFSETS),
        limits=LIMITS,
        cap=END,
    )
    if spec["validation"] != [r["id"] for r in panels["validation"]]:
        raise ValueError("changed panel")
    if not meta.exists():
        save_json(meta, dict(protocol=spec, hardware=hardware()))
    if read(meta)["protocol"] != spec:
        raise ValueError("protocol changed")
    print("verified", parents, len(rows), spec["windows"], flush=True)
    return cfg, spec, rows, tok, panels


def advance(root, cfg, spec, rows, arm, end):
    folder = root / arm
    folder.mkdir(exist_ok=True)
    binding = digest(root / "protocol.json")
    parent = BASE / arm / f"tokens-{START}.pt"
    checksum = spec["parents"][arm]
    teacher = None
    for index, t in enumerate(range(START + STEP, end + 1, STEP)):
        report = folder / f"train-{t}.json"
        path = folder / f"tokens-{t}.pt"
        if report.exists():
            state = read(report)
            if (state["checkpoint"], state["parent"], state["binding"]) != (
                digest(path),
                checksum,
                binding,
            ):
                raise ValueError("wrong checkpoint chain")
        else:
            if path.exists():
                raise FileExistsError(path)
            if arm == "generated" and teacher is None:
                teacher, teacher_sha = frozen("ce")
                if teacher_sha != spec["parent"]:
                    raise ValueError("wrong frozen proposal source")
            net, opt, prior = restore(
                parent,
                "ce",
                cfg,
                spec["source"] if index == 0 else binding,
                t - STEP,
                checksum,
            )
            print(
                "restore",
                arm,
                prior["tokens"],
                prior["step"],
                len(opt.state),
                flush=True,
            )
            prog = train_interval(
                folder,
                arm,
                net,
                opt,
                teacher,
                prior,
                t,
                minibatches(rows, index),
                spec,
                binding,
            )
            state = dict(
                **prog, parent=checksum, binding=binding, checkpoint=digest(path)
            )
            save_json(report, state)
            print("saved", arm, t, state["interval"], flush=True)
            del net, opt
        parent, checksum = path, state["checkpoint"]
    return parent, checksum


def score(root, tok, panels, spec, arm, t, path, checksum):
    folder = root / arm
    net, state = load_model(path, "cuda")
    if (
        state["arm"] != arm
        or state["tokens"] != t
        or state["binding"] != digest(root / "protocol.json")
    ):
        raise ValueError("wrong branch")
    net.requires_grad_(False)
    counts, support = training_stats(panels["train"])
    pairs = read(NOISE / "sentence-pairs.json")
    ids = torch.tensor([r["ids"] for r in panels["validation"]], device="cuda")
    draws = []
    for offset in OFFSETS:
        dest = folder / f"eval-{t}-{offset}.json"
        if not dest.exists():
            draw = validate_row(net, tok, ids, support, pairs, offset)
            save_json(dest, dict(**draw, checkpoint=checksum))
        row = read(dest)
        if row["checkpoint"] != checksum or row["offset"] != offset:
            raise ValueError("mismatched draw")
        draws.append(row)
    result, stats, tasks = combine(draws)
    levels = [probe_level(net, ids, counts, v) for v in spec["levels"]]
    bank = torch.tensor([r["ids"] for r in spec["confirmation"]], device="cuda")
    check = validate_row(net, tok, bank, support, pairs, 300000)
    save_json(folder / f"confirmation-{t}.json", dict(**check, checkpoint=checksum))
    result.update(
        recovery=summarize_levels(levels),
        levels=levels,
        stats=stats,
        tasks=tasks,
        confirm=combine([check])[0]["metrics"],
        checkpoint=checksum,
    )
    save_json(folder / f"curve-{t}.json", result)
    print(
        "score",
        arm,
        t,
        result["metrics"],
        result["facts"],
        result["recovery"],
        flush=True,
    )
    return result


def run(root, prepare_only=False):
    torch.set_num_threads(2)
    cfg, spec, rows, tok, panels = prepare(root)
    if prepare_only:
        return
    history = {}
    for t in range(3000000, END + 1, 1000000):
        current = {}
        for arm in ARMS:
            path, sha = advance(root, cfg, spec, rows, arm, t)
            result = root / arm / f"curve-{t}.json"
            row = (
                read(result)
                if result.exists()
                else score(root, tok, panels, spec, arm, t, path, sha)
            )
            if row["checkpoint"] != sha:
                raise ValueError("wrong evaluation")
            current[arm] = row
            for name, base in [
                ("vs_original", current["original"]),
                ("vs_previous", history.get(t - 1000000, {}).get(arm)),
            ]:
                if base is not None and base is not row:
                    row[name] = dict(
                        story=compare(row["stats"], base["stats"]),
                        facts=task_delta(row["tasks"], base["tasks"]),
                    )
        history[t] = current
        save_json(root / "summary.json", history)
        if t == 4000000:
            verdict = decision(history[3000000], current)
            save_json(root / "decision.json", verdict)
            print("4M gate", verdict, flush=True)
            if verdict["stop"]:
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    run(args.root, args.prepare_only)
