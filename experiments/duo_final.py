"""The bounded final TinyStories run: original DUO only, one immutable training stream."""

import argparse
import gc
import math
from pathlib import Path

import torch

from data.duo_final import CE, DATA, CONTINUE, NOISE, SOURCE, ROOT, RAW, SEED, prefix
from data.stories import load
from evaluation.story_recovery import probe_level, summarize_levels
from evaluation.stories import training_stats
from experiments.story_alignment import OFFSETS, work
from experiments.story_alignment_eval import combine, validate_row
from experiments.story_continue import restore
from experiments.story_mismatch import task_delta
from experiments.story_pilot import fit_interval
from experiments.story_progress import compare
from experiments.story_scale import minibatches, STEP
from minibasil.runtime import digest, hardware, save_json
from scripts.baseline_report import read
from scripts.story_pilot_report import paired
from training.train import load_model

PARENT = "b602634cff779f62ff4a1aebae7eaa5105c05fcc3ad5a46f0e2233f61bbd917a"
START = 1500000
TARGETS = (START, 5000000, 10000000, 15000000, 20000000)
RULES = dict(
    final=0.005, nll=0.05, both=0.01, free=0.02, recovery=0.01, loss=20, norm=1000
)


def gate(previous, current, streak):
    def gain(key, delta):
        return delta >= RULES[key] - 1e-12

    def consistent(key, direction):
        diffs = [
            direction * (current[panel][key] - previous[panel][key])
            for panel in ("metrics", "confirm")
        ]
        return gain(key, diffs[0]) and diffs[1] > 0

    f = current["facts"]
    flags = dict(
        accuracy=consistent("final", 1),
        nll=consistent("nll", -1),
        both=gain("both", f["both"] - previous["facts"]["both"]),
        free=f["both"] > 0 and gain("free", f["free"] - previous["facts"]["free"]),
    )
    weak = 0 if any(flags.values()) else streak + 1
    recovery = gain(
        "recovery", current["recovery"]["recovery"] - previous["recovery"]["recovery"]
    )
    return dict(
        gains=flags,
        recovery=recovery,
        streak=weak,
        stop=weak >= 2 or (weak > 0 and not recovery),
    )


class Monitor:
    def __init__(self):
        self.loss = self.norm = 0

    def __call__(self, model, i, row):
        self.loss = self.loss + 1 if row["loss"] > RULES["loss"] else 0
        self.norm = self.norm + 1 if row["grad_norm"] > RULES["norm"] else 0
        if (
            not math.isfinite(row["loss"])
            or not math.isfinite(row["grad_norm"])
            or max(self.loss, self.norm) >= 3
        ):
            raise FloatingPointError(f"unstable update {i}: {row}")
        with torch.no_grad():
            if not torch.isfinite(
                torch.nn.utils.get_total_norm(list(model.parameters()))
            ):
                raise FloatingPointError(f"nonfinite parameters at {i}")


def prepare(root, cfg):
    path = CONTINUE / "duo" / f"tokens-{START}.pt"
    meta = root / "protocol.json"
    if (
        digest(path) != PARENT
        or read(CONTINUE / "duo" / f"curve-{START}.json")["checkpoint"] != PARENT
    ):
        raise ValueError("DUO source changed")
    if cfg["settings"]["sampler"] != "stratified" or cfg["lr"]["duo"] != 0.0008:
        raise ValueError("DUO configuration changed")
    if digest(root / "data/train.part") != RAW:
        raise ValueError("pinned raw data changed")
    rows = prefix()
    tok, panels = load(DATA, ("train", "validation"))
    prior = read(CE / "protocol.json")["protocol"]
    if len(rows) != 14 * 2605 or prior["validation"] != [
        r["id"] for r in panels["validation"]
    ]:
        raise ValueError("matched data changed")
    spec = dict(
        parent=PARENT,
        source=digest(CONTINUE / "protocol.json"),
        pilot=digest(SOURCE / "protocol.json"),
        ce=digest(CE / "protocol.json"),
        raw=RAW,
        seed=SEED,
        targets=list(TARGETS),
        rules=RULES,
        offsets=list(OFFSETS),
        levels=cfg["levels"],
        sampler="stratified",
        lr=cfg["lr"]["duo"],
        reference=read(SOURCE / "audit.json")["revision"],
    )
    if not meta.exists():
        save_json(meta, dict(protocol=spec, hardware=hardware()))
    if read(meta)["protocol"] != spec:
        raise ValueError("run identity changed")
    return rows, tok, panels, prior["confirmation"]


def segment(root, rows, t):
    if t <= 5000000:
        return minibatches(rows, (t - START) // STEP - 1)
    data = root / "data"
    manifest = read(data / "manifest.json")
    if (manifest["raw"], manifest["seed"], manifest["ce"]) != (
        RAW,
        SEED,
        digest(CE / "protocol.json"),
    ):
        raise ValueError("wrong extension")
    path = data / f"windows-{t}.json"
    if digest(path) != manifest["files"][path.name]:
        raise ValueError("window hash mismatch")
    return minibatches(read(path), 0)


def measure(root, net, t, sha, tok, panels, confirmation, levels):
    counts, support = training_stats(panels["train"])
    pairs = read(NOISE / "sentence-pairs.json")
    ids = torch.tensor([r["ids"] for r in panels["validation"]], device="cuda")
    confirm = torch.tensor([r["ids"] for r in confirmation], device="cuda")
    folder = root / "duo"
    probes = [probe_level(net, ids, counts, x) for x in levels]
    recovery = summarize_levels(probes)
    result = {}
    for depth in (4, 1, 2, 3):
        draws = []
        for offset in OFFSETS:
            dest = folder / f"eval-{t}-{depth}-{offset}.json"
            if not dest.exists():
                draw = validate_row(
                    net,
                    tok,
                    ids,
                    support,
                    pairs,
                    offset,
                    depth=depth,
                    benchmark=offset == 0,
                )
                save_json(dest, dict(**draw, checkpoint=sha, depth=depth))
            saved = read(dest)
            if (saved["checkpoint"], saved["depth"], saved["offset"]) != (
                sha,
                depth,
                offset,
            ):
                raise ValueError("stale validation")
            draws.append(saved)
        row, stats, tasks = combine(draws)
        row.update(stats=stats, tasks=tasks, timing=draws[0]["panel"]["timing"])
        result[str(depth)] = row
        print(
            "validation",
            t,
            depth,
            "loops",
            row["metrics"]["final"],
            row["metrics"]["nll"],
            row["facts"]["both"],
            flush=True,
        )
    for d in ("1", "2", "3"):
        result[d]["vs_four"] = dict(
            story=compare(result[d]["stats"], result["4"]["stats"]),
            tasks=task_delta(result[d]["tasks"], result["4"]["tasks"]),
        )
    check = validate_row(net, tok, confirm, support, pairs, 300000)
    save_json(folder / f"confirmation-{t}.json", dict(**check, checkpoint=sha))
    base = result["4"]
    if t == START:
        old = read(NOISE / "duo/original-2.json")
        if (
            base["by_draw"][0]["final"] != old["panel"]["final"]
            or abs(base["by_draw"][0]["nll"] - old["panel"]["selected"]["nll"]) > 1e-5
        ):
            raise ValueError("failed archived decoder parity")
    return dict(
        **base,
        depths=result,
        checkpoint=sha,
        confirm=combine([check])[0]["metrics"],
        recovery=recovery,
        levels=probes,
    )


def train(root):
    torch.set_num_threads(2)
    folder = root / "duo"
    folder.mkdir(exist_ok=True, parents=True)
    if (root / "instability.json").exists():
        raise ValueError("training stopped for instability")
    cfg = read(SOURCE / "protocol.json")["protocol"]
    rows, tok, panels, confirmation = prepare(root, cfg)
    binding = digest(root / "protocol.json")
    path = CONTINUE / "duo" / f"tokens-{START}.pt"
    prior = read(CONTINUE / "duo" / f"curve-{START}.json")
    progress = {k: prior[k] for k in ("step", "tokens", "seconds", "supervised")}
    sha = PARENT
    history = {}
    streak = 0
    monitor = Monitor()
    for target in TARGETS:
        net = opt = None
        for t in range(progress["tokens"] + STEP, target + 1, STEP):
            new = folder / f"tokens-{t}.pt"
            report = folder / f"train-{t}.json"
            if report.exists():
                info = read(report)
                if (info["binding"], info["parent"], info["checkpoint"]) != (
                    binding,
                    sha,
                    digest(new),
                ):
                    raise ValueError("invalid optimizer lineage")
                monitor.loss, monitor.norm = info["monitor"]
            else:
                if new.exists():
                    raise FileExistsError(new)
                if net is None:
                    parent_binding = (
                        digest(CONTINUE / "protocol.json")
                        if progress["tokens"] == START
                        else binding
                    )
                    net, opt, start = restore(
                        path, "duo", cfg, parent_binding, t - STEP, sha
                    )
                    if (
                        len(opt.state) != 73
                        or start["step"] != progress["step"]
                        or net.checkpointing
                    ):
                        raise ValueError("unexpected optimizer or cost model")
                    print(
                        "resumed DUO",
                        start["tokens"],
                        start["step"],
                        len(opt.state),
                        flush=True,
                    )
                groups = list(segment(root, rows, t))
                cost = sum(
                    work(net.cfg, len(g), max(len(r["ids"]) for r in g), False)[0]
                    for g in groups
                )
                info = fit_interval(
                    folder,
                    t,
                    groups,
                    net,
                    opt,
                    "duo",
                    "stratified",
                    progress,
                    binding,
                    monitor=monitor,
                )
                info.update(
                    parent=sha,
                    checkpoint=digest(new),
                    binding=binding,
                    monitor=[monitor.loss, monitor.norm],
                    flops=cost,
                    interval_seconds=info["seconds"] - progress["seconds"],
                )
                save_json(report, info)
                print(
                    "saved",
                    t,
                    round(info["train_loss"], 4),
                    round(info["peak_mib"]),
                    "MiB",
                    round(STEP / info["interval_seconds"]),
                    "tok/s",
                    flush=True,
                )
            path, sha, progress = new, info["checkpoint"], info
        del net, opt
        gc.collect()
        curve = folder / f"curve-{target}.json"
        if not curve.exists():
            model, state = load_model(path, "cuda")
            if (
                state["family"] != "duo"
                or state["tokens"] != target
                or model.cfg.parameters() != 14896768
            ):
                raise ValueError("incorrect weights")
            row = measure(
                root,
                model.requires_grad_(False),
                target,
                sha,
                tok,
                panels,
                confirmation,
                cfg["levels"],
            )
            save_json(curve, row)
            del model
        row = read(curve)
        if row["checkpoint"] != sha:
            raise ValueError("evaluation hash changed")
        if history:
            prev = history[max(history)]
            row["decision"] = gate(prev, row, streak)
            streak = row["decision"]["streak"]
            row["vs_previous"] = dict(
                story=compare(row["stats"], prev["stats"]),
                recovery=paired(row["levels"], prev["levels"]),
                tasks=task_delta(row["tasks"], prev["tasks"]),
            )
        history[target] = row
        save_json(root / "summary.json", history)
        print(
            "milestone",
            target,
            row["recovery"]["recovery"],
            row["confirm"]["final"],
            row.get("decision"),
            flush=True,
        )
        if row.get("decision", {}).get("stop"):
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    root = p.parse_args().root
    try:
        train(root)
    except (FloatingPointError, RuntimeError, ValueError) as exc:
        if (
            isinstance(exc, FloatingPointError)
            or "non-finite" in str(exc)
            or "Out of range float" in str(exc)
        ):
            save_json(root / "instability.json", dict(reason=str(exc)))
        raise
