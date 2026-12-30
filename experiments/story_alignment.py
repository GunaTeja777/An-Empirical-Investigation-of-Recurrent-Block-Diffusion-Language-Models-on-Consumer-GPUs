"""Bounded CE input-alignment diagnostic. No change to the Basil objective or decoder."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import hashlib

import torch
from torch.nn import functional as F

from data.stories import load
from data.tokenize import batch
from experiments.corruption import step
from experiments.story_continue import fresh, groups, restore
from experiments.story_noise import CONTINUE, DATA, ROOT as NOISE, SLOTS, SOURCE, frozen
from experiments.timestep_check import loss_on_batch
from minibasil.diffusion.duo import block_mask, schedule
from minibasil.modeling.cost import ops
from minibasil.runtime import amp, digest, hardware, save_json, seed_all, sync
from scripts.baseline_report import read

ROOT = Path("runs/story-alignment")
ARMS = ("original", "observed", "generated")
MILESTONES = (1750000, 2000000)
OFFSETS = (0, 100000, 200000)


def packed(net, context, noisy, time, latent=None, latent_only=False):
    """Parallel independent live blocks: strictly earlier clean blocks only."""
    n = noisy.shape[1]
    sigma = -schedule(torch.full_like(noisy, time, dtype=torch.float32))[0].log()
    return net(
        torch.cat((context, noisy), 1),
        loops=4,
        mask=block_mask(n, 8, noisy.device),
        positions=torch.arange(n, device=noisy.device).repeat(2),
        sigma=torch.cat((torch.zeros_like(sigma), sigma), 1),
        tail=n,
        latent=latent,
        latent_only=latent_only,
    )


@torch.no_grad()
def propose(teacher, context, noise):
    # Block mask excludes the entire current and future clean stream for each query.
    logits = packed(teacher, context, noise, 1.0).logits.float()
    confidence, words = logits.softmax(-1).max(-1)
    top = confidence.view(-1, 8).topk(2, dim=1).indices
    committed = torch.zeros_like(confidence.view(-1, 8), dtype=torch.bool).scatter_(
        1, top, True
    )
    return committed.view_as(noise), words


def partition(ids, valid, noise, committed, words, arm):
    """Split off observations BEFORE defining loss labels; never filter by correctness."""
    if arm not in ARMS[1:]:
        raise ValueError("unknown alignment condition")
    observed = valid & committed
    targets = valid & ~committed
    values = ids.masked_fill(~observed, 0) if arm == "observed" else words
    return torch.where(observed, values, noise), targets


def aligned_loss(net, teacher, ids, valid, arm, mode="bf16"):
    noise = torch.randint_like(ids, net.cfg.vocab)
    with amp(ids.device.type, mode):
        committed, words = propose(teacher, ids, noise)
        x, targets = partition(ids, valid, noise, committed, words, arm)
        # Maintain the reference detached 90% self-conditioning protocol.
        with torch.no_grad():
            latent = packed(net, ids, x, 0.75, latent_only=True).latent
            latent = latent * (torch.rand(len(x), 1, 1, device=x.device) < 0.9)
        logits = packed(net, ids, x, 0.75, latent=latent).logits.float()
        per = F.cross_entropy(logits.transpose(1, 2), ids, reduction="none")
        loss = (per * targets).sum() / targets.sum()
    return loss, torch.where(committed, words, -1)


def work(cfg, b, n, extra):
    main = b * (
        ops(cfg, 2 * n, n, 4, 1, latent_only=True)
        + 3 * ops(cfg, 2 * n, n, 4, 1, feedback=True)
    )
    proposal = (
        b * (ops(cfg, 2 * n, n, 4, 1) + 6 * n * cfg.vocab + 8 * n) if extra else 0
    )
    return main, proposal


def prepare(root, cfg):
    src = SOURCE / "data"
    tok, panels = load(DATA, ("train", "validation", "calibration", "test"))
    prev = CONTINUE / "data/windows.json"
    for file, checksum in [
        (src / "train.part", cfg["data"]["raw"]),
        (src / "extra.json", cfg["data"]["sha256"]),
        (prev, read(CONTINUE / "protocol.json")["windows"]),
        (DATA / "manifest.json", cfg["data"]["source"]),
        (DATA / "valid.part", read(DATA / "manifest.json")["sha256"]["valid.part"]),
    ]:
        if digest(file) != checksum:
            raise ValueError(f"changed data: {file}")
    cal = read(NOISE / "calibration.json")
    panels["calibration"] += cal["tuning"]
    path = root / "windows.json"
    meta = root / "protocol.json"
    if not path.exists():
        if meta.exists():
            raise ValueError("missing windows")
        old = read(src / "extra.json") + read(prev)
        rows = fresh(tok, panels, old, (src / "train.part").read_bytes())
        save_json(path, rows)
    spec = dict(
        windows=digest(path),
        parent=cal["checkpoints"]["ce"],
        source=digest(CONTINUE / "protocol.json"),
        sampler=cfg["settings"]["sampler"],
        lr=cfg["lr"]["ce"],
        arms=list(ARMS),
        seed_base=62000,
        every=4,
        times=[1.0, 0.75],
        targets=list(MILESTONES),
        offsets=list(OFFSETS),
        validation=[r["id"] for r in panels["validation"]],
    )
    if not meta.exists():
        save_json(meta, dict(protocol=spec, hardware=hardware()))
    if read(meta)["protocol"] != spec:
        raise ValueError("input mismatch")
    return spec, read(path)


def train_interval(
    folder, arm, net, opt, teacher, prior, target, batches, spec, binding
):
    stats = []
    t = prior["tokens"]
    i = prior["step"]
    signature = hashlib.sha256()
    torch.cuda.reset_peak_memory_stats()
    net.train()
    if net.checkpointing:
        raise ValueError("compute accounting assumes no replay")
    for part in batches:
        i += 1
        seed_all(spec["seed_base"] + i)
        sync("cuda")
        start = perf_counter()
        ids, valid = batch([(r["ids"], 8) for r in part], net.cfg.context, "cuda")
        aligned = arm != "original" and i % spec["every"] == 0
        slots = sum(len(r["ids"]) for r in part)
        count = slots - 8 * len(part)
        if aligned:
            loss, proposal = aligned_loss(net, teacher, ids, valid, arm)
            signature.update(proposal.cpu().numpy().tobytes())
            count = count * 3 // 4
        else:
            loss = loss_on_batch(net, ids, valid, "ce", spec["sampler"])
        rec = step(net, opt, loss, 10.0)
        sync("cuda")
        seconds = perf_counter() - start
        main, extra = work(net.cfg, *ids.shape, aligned)
        t += slots
        stats.append(
            dict(
                **rec,
                step=i,
                slots=slots,
                targets=count,
                seconds=seconds,
                flops=main,
                proposal_flops=extra,
                proposal=aligned,
            )
        )
        if i % 100 == 0:
            print(
                arm,
                t,
                round(rec["loss"], 3),
                round(torch.cuda.max_memory_allocated() / 2**20),
                "MiB",
                flush=True,
            )
    if t != target:
        raise ValueError("wrong exposure")
    totals = {
        k: sum(s[k] for s in stats)
        for k in ("slots", "targets", "seconds", "flops", "proposal_flops", "proposal")
    }
    totals.update(
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        proposal_hash=signature.hexdigest(),
        loss=sum(s["loss"] * s["targets"] for s in stats) / totals["targets"],
        clipped=sum(s["grad_norm"] > 10 for s in stats),
        updates=len(stats),
    )
    progress = dict(
        step=i,
        tokens=t,
        supervised=prior["supervised"] + totals["targets"],
        seconds=prior["seconds"] + totals["seconds"],
        interval=totals,
    )
    path = folder / f"tokens-{target}.pt"
    if path.exists():
        raise FileExistsError(path)
    save_json(folder / f"updates-{target}.json", stats)
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            weights=net.state_dict(),
            optimizer=opt.state_dict(),
            model=asdict(net.cfg),
            family="ce",
            arm=arm,
            step=i,
            tokens=t,
            progress=progress,
            binding=binding,
        ),
        tmp,
    )
    tmp.rename(path)
    return progress


def run(root):
    torch.set_num_threads(2)
    cfg = read(SOURCE / "protocol.json")["protocol"]
    spec, rows = prepare(root, cfg)
    print("Verified", len(rows), "windows", spec, flush=True)
    binding = digest(root / "protocol.json")
    for arm in ARMS:
        folder = root / arm
        folder.mkdir(exist_ok=True)
        teacher = None
        if arm != "original":
            teacher, check = frozen("ce")
            if check != spec["parent"]:
                raise ValueError("unexpected teacher")
        prev = SLOTS
        parent = CONTINUE / "ce" / f"tokens-{prev}.pt"
        checksum = spec["parent"]
        for target, (_, batches) in zip(MILESTONES, groups(rows), strict=True):
            path = folder / f"tokens-{target}.pt"
            report = folder / f"train-{target}.json"
            if report.exists():
                result = read(report)
                if (result["parent"], result["binding"], result["checkpoint"]) != (
                    checksum,
                    binding,
                    digest(path),
                ):
                    raise ValueError("checkpoint lineage mismatch")
            else:
                if path.exists():
                    raise FileExistsError(path)
                net, opt, start = restore(
                    parent,
                    "ce",
                    cfg,
                    spec["source"] if prev == SLOTS else binding,
                    prev,
                    checksum,
                )
                progress = train_interval(
                    folder,
                    arm,
                    net,
                    opt,
                    teacher,
                    start,
                    target,
                    batches,
                    spec,
                    binding,
                )
                result = dict(
                    **progress,
                    checkpoint=digest(path),
                    parent=checksum,
                    binding=binding,
                )
                save_json(report, result)
                del net, opt
            print(arm, target, result["interval"], flush=True)
            if arm == "generated":
                expected = read(root / "observed" / report.name)["interval"][
                    "proposal_hash"
                ]
                if result["interval"]["proposal_hash"] != expected:
                    raise ValueError("proposal mismatch")
            prev, parent, checksum = target, path, result["checkpoint"]
        del teacher


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
