"""Stratified, checkpointed extension of the matched independent-sampler controls."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import tomllib

import torch

from data.stories import load, WIDTH
from data.story_pilot import plan, windows_required
from data.tokenize import batch
from evaluation.stories import training_stats, ready
from evaluation.story_recovery import probe_level, summarize_levels
from experiments.baseline import model_for
from experiments.corruption import optimizer, step
from experiments.paired_fit import fingerprint
from experiments.stories import validate
from experiments.timestep_check import loss_on_batch
from minibasil.runtime import digest, hardware, save_json, seed_all, sync
from scripts.baseline_report import read

SCREEN = 98304


def improved(before: dict, after: dict) -> bool:
    return (
        after["recovery"] - before["recovery"] >= 0.005
        or after["uniform"] - before["uniform"] >= 0.005
        or before["nll"] - after["nll"] >= 0.05
        or after["context"] - before["context"] >= 0.02
        or before["repeat3"] - after["repeat3"] >= 0.05
    )


def plateau(history: list[dict]) -> bool:
    return len(history) >= 3 and not any(
        improved(a, b) for a, b in zip(history[-3:-1], history[-2:], strict=True)
    )


def batches(train, extra, targets):
    yield SCREEN, [train[i : i + 8] for i in range(0, len(train), 8)]
    cursor = 0
    pos = SCREEN
    for target in targets:
        groups = []
        for sizes in plan(WIDTH, target - pos):
            part = extra[cursor : cursor + len(sizes)]
            if [len(x["ids"]) for x in part] != sizes:
                raise ValueError("token schedule mismatch")
            groups.append(part)
            cursor += len(part)
        yield target, groups
        pos = target


def assess(net, family, tok, cfg, rows, stats, levels):
    # Independent fixed validation streams for both samplers, identical to the LR sweep.
    val = validate(net, tok, family, cfg, rows, stats)
    panel = torch.tensor([r["ids"] for r in rows], device="cuda")
    probes = [probe_level(net, panel, stats[0], t) for t in levels]
    full = probes[-1]
    if full["t"] != 1 or full["blocks"] != 704:
        raise ValueError("unexpected validation panel")
    recovery = summarize_levels(probes)
    quality = val["generation"]["quality"]
    metrics = dict(
        recovery=recovery["recovery"],
        uniform=full["token_accuracy"],
        exact_blocks=full["block_hits"],
        nll=full["all_nll"],
        context=full["context_gain"],
        repeat3=quality["repeat3"],
        distinct2=quality["distinct2"],
        support=quality["supported"],
        native_block_hits=sum(
            x["ids"][:8] == r["ids"][32:40]
            for x, r in zip(val["generation"]["rows"], rows)
        ),
    )
    return dict(
        **val, levels=probes, macro=recovery, metrics=metrics, quality_gate=ready(val)
    )


def fit_interval(
    folder, target, groups, net, opt, family, sampler, prior, binding, *, monitor=None
):
    path = folder / f"tokens-{target}.pt"
    i = prior.get("step", 0)
    elapsed = prior.get("seconds", 0.0)
    seen = prior.get("tokens", 0)
    supervised = prior.get("supervised", 0)
    logs = []
    torch.cuda.reset_peak_memory_stats()
    if path.exists():
        raise FileExistsError(path)
    for part in groups:
        i += 1
        net.train()
        seed_all(62000 + i)
        sync("cuda")
        start = perf_counter()
        ids, valid = batch([(r["ids"], 8) for r in part], net.cfg.context, "cuda")
        rec = step(net, opt, loss_on_batch(net, ids, valid, family, sampler), 10.0)
        if monitor is not None:
            monitor(net, i, rec)
        sync("cuda")
        elapsed += perf_counter() - start
        slots = sum(len(r["ids"]) for r in part)
        seen += slots
        supervised += slots - 8 * len(part)
        logs.append(dict(**rec, step=i, targets=slots - 8 * len(part)))
        if i % 100 == 0:
            print(
                family,
                seen,
                "tokens",
                round(rec["loss"], 4),
                round(seen / elapsed),
                "tok/s",
                flush=True,
            )
    if seen != target:
        raise RuntimeError("incorrect exposure")
    metrics = dict(
        step=i,
        tokens=seen,
        supervised=supervised,
        seconds=elapsed,
        tokens_s=seen / elapsed,
        train_loss=sum(x["loss"] * x["targets"] for x in logs)
        / sum(x["targets"] for x in logs),
        clipped=sum(x["grad_norm"] > 10 for x in logs),
        updates=len(logs),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    save_json(folder / f"updates-{target}.json", logs)
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            weights=net.state_dict(),
            optimizer=opt.state_dict(),
            model=asdict(net.cfg),
            family=family,
            step=i,
            tokens=seen,
            progress=metrics,
            binding=binding,
        ),
        tmp,
    )
    tmp.replace(path)
    return metrics


def run(root: Path, extend: bool):
    torch.set_num_threads(2)
    c = tomllib.loads(Path("configs/story_pilot.toml").read_text())
    baseline = Path("runs/story-sweep")
    source = Path("runs/stories/data")
    meta = read(baseline / "protocol.json")
    choices = read(baseline / "selection.json")
    cfg = meta["settings"]
    manifest = read(root / "data/manifest.json")
    if (
        manifest["source"] != digest(source / "manifest.json")
        or manifest["source"] != meta["manifest"]
        or manifest["sha256"] != digest(root / "data/extra.json")
    ):
        raise ValueError("changed data")
    tok, panels = load(source, ("train", "validation"))
    extra = read(root / "data/extra.json")
    train = panels["train"]
    if [len(x["ids"]) for x in extra] != windows_required(c["milestones"]) or len(
        {r["id"] for r in train + extra + panels["validation"]}
    ) != len(train) + len(extra) + len(panels["validation"]):
        raise ValueError("overlap or wrong window sizes")
    stats = training_stats(train)
    old = {f: choices["trials"][k] for f, k in choices["winners"].items()}
    rates = {f: d["lr"] for f, d in old.items()}
    protocol = dict(
        settings=c,
        base=meta["settings"],
        data=manifest,
        initial=meta["initial"],
        lr=rates,
        independent=digest(baseline / "selection.json"),
        levels=meta["study"]["levels"],
    )
    protocol_file = root / "protocol.json"
    if protocol_file.exists():
        if read(protocol_file)["protocol"] != protocol:
            raise ValueError("protocol changed")
    else:
        save_json(protocol_file, dict(protocol=protocol, hardware=hardware()))
    binding = digest(protocol_file)
    summary_path = root / "summary.json"
    if summary_path.exists() and not extend:
        if any(
            row["tokens"] > SCREEN
            for history in read(summary_path)["curves"].values()
            for row in history
        ):
            raise ValueError("extended results exist; use --extend to verify or resume")
    histories = {family: [] for family in rates}
    stopped = set()
    for target, groups in batches(train, extra, c["milestones"] if extend else []):
        for family, lr in rates.items():
            if family in stopped:
                continue
            folder = root / family
            folder.mkdir(exist_ok=True)
            report = folder / f"curve-{target}.json"
            path = folder / f"tokens-{target}.pt"
            history = histories[family]
            if report.exists():
                row = read(report)
                if row["checkpoint"] != digest(path) or row["binding"] != binding:
                    raise ValueError("changed checkpoint")
            else:
                net = model_for(family, cfg)
                if (
                    fingerprint(net) != meta["initial"]
                    or net.cfg.parameters() != 14896768
                ):
                    raise ValueError("wrong initialization")
                opt = optimizer(net, lr)
                prior = {}
                if path.exists() or history:
                    checkpoint = (
                        path
                        if path.exists()
                        else folder / f"tokens-{history[-1]['tokens']}.pt"
                    )
                    state = torch.load(
                        checkpoint, map_location="cpu", weights_only=True
                    )
                    if state["binding"] != binding or state["family"] != family:
                        raise ValueError("checkpoint mismatch")
                    net.load_state_dict(state["weights"])
                    opt.load_state_dict(state["optimizer"])
                    prior = state["progress"]
                    del state
                progress = (
                    prior
                    if path.exists()
                    else fit_interval(
                        folder,
                        target,
                        groups,
                        net,
                        opt,
                        family,
                        c["sampler"],
                        prior,
                        binding,
                    )
                )
                row = dict(
                    **progress,
                    **assess(
                        net,
                        family,
                        tok,
                        cfg,
                        panels["validation"],
                        stats,
                        meta["study"]["levels"],
                    ),
                    checkpoint=digest(path),
                    binding=binding,
                )
                save_json(report, row)
                print(
                    family, target, row["validation_loss"], row["metrics"], flush=True
                )
                del net, opt
            if target == SCREEN and any(
                a["changed"]["n"] != b["changed"]["n"]
                or a["changed"]["mode_hits"] != b["changed"]["mode_hits"]
                for a, b in zip(old[family]["levels"], row["levels"], strict=True)
            ):
                raise ValueError("validation draw mismatch")
            history.append(
                {
                    k: v
                    for k, v in row.items()
                    if k not in ("generation", "levels", "probe")
                }
            )
            if plateau([r["metrics"] for r in history if r["tokens"] > SCREEN]):
                stopped.add(family)
                print("plateau", family, target, flush=True)
            save_json(
                summary_path,
                dict(
                    curves=histories,
                    plateau=sorted(stopped),
                    controls={f: s["decision"] for f, s in old.items()},
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/story-pilot"))
    p.add_argument(
        "--extend",
        action="store_true",
        help="Continue the screened checkpoints to the requested milestones",
    )
    args = p.parse_args()
    run(args.root, args.extend)
