"""Evaluate the frozen story checkpoints. No fitting, policy tuning or test data."""

import argparse
from pathlib import Path
import random
from statistics import mean, median
from time import perf_counter

import torch

from data.stories import load
from data.tokenize import EOS
from evaluation.commit_metrics import counterfactuals, pool, trajectory
from evaluation.story_decoding import ARMS, block, interventions, trace
from evaluation.stories import average, quality, training_stats
from minibasil.inference.decode import decode
from minibasil.modeling.cost import layers, ops
from minibasil.runtime import digest, hardware, save_json, seed_all, sync
from scripts.baseline_report import read
from training.train import load_model

SOURCE = Path("runs/story-pilot")
DATA = Path("runs/stories/data")


def score_panel(model, ids, archived, *, keys=tuple(ARMS), observe=None):
    if not keys or keys[0] != "reference":
        raise ValueError("reference must be evaluated first")
    all_frames = {key: [] for key in keys}
    probes = []
    gold = []
    for start in range(8, 96, 8):
        target = ids[:, start : start + 8]
        gold.append(target.cpu())
        seed_all(674 + start)
        x = torch.cat([ids[:, :start], torch.randint_like(target, 4096)], 1)
        for key in keys:
            arm = ARMS[key]
            seed_all(45000 + start)
            frames, _ = trace(model, x, target, arm, 9000 + start)
            if key == "reference":
                first = frames[0]["pred"]
                seed_all(45000 + start)
                probes.append(interventions(model, x, target, frames))
            elif not torch.equal(first, frames[0]["pred"]):
                raise ValueError("different initial predictions")
            all_frames[key].append(frames)
    target = torch.cat(gold)
    result = {}
    for key, rows in all_frames.items():
        pooled = [pool(list(part)) for part in zip(*rows, strict=True)]
        if key == "reference":
            reference = pooled
            if archived is not None:
                for old, f in zip(archived, reference, strict=True):
                    if int(f["proposal"].sum()) != old["hits"]:
                        raise ValueError(
                            "reference no longer reproduces archived pilot"
                        )
        if observe is not None:
            observe(key, pooled, probes if key == "reference" else None)
        result[key] = trajectory(pooled, target, reference[-1]["proposal"])
    interventions_by_pass = [
        {name: pool([row[name] for row in rows]) for name in rows[0]}
        for rows in zip(*probes, strict=True)
    ]
    diagnostic = counterfactuals(reference, interventions_by_pass, target)
    return dict(arms=result, diagnostic_only=diagnostic)


@torch.inference_mode()
def generate(model, prompt, key, i):
    """Seed each block separately so a different pass count cannot change later noise."""
    arm = ARMS[key]
    emitted = []
    flops = passes = 0
    dev = next(model.parameters()).device.type
    sync(dev)
    start = perf_counter()
    for j in range(3):
        seed_all(4500 + i + 1000 * j)
        prefix = prompt + emitted
        if key == "reference":
            ids, stats = decode(model, prefix, 8, 4, "bf16", commit=2)
            flops += stats["flops"]
            passes += stats["passes"]
        else:
            x = torch.tensor([prefix], device=dev)
            x = torch.cat([x, torch.randint(4096, (1, 8), device=dev)], 1)
            ids = block(model, x, arm, 6100 + i + 100 * j)[0].tolist()
            for p in range(8 // arm.k):
                passes += 1
                flops += (
                    ops(model.cfg, x.shape[1], 8, 4, 1, feedback=p > 0)
                    + 6 * 8 * 4096
                    + 64
                )
        if EOS in ids:
            emitted.extend(ids[: ids.index(EOS) + 1])
            break
        emitted.extend(ids)
    sync(dev)
    return dict(
        ids=emitted,
        seconds=perf_counter() - start,
        passes=passes,
        layers=passes * layers(model.cfg, 4, 1),
        flops=flops,
    )


def benchmark(model, tok, rows, support, *, keys=tuple(ARMS)):
    samples = {k: [] for k in keys}
    rng = random.Random(904)
    for i, row in enumerate(rows):
        prompt = row["ids"][:32]
        order = list(keys)
        rng.shuffle(order)
        for key in order:
            torch.cuda.reset_peak_memory_stats()
            result = generate(model, prompt, key, i)
            ids = result["ids"]
            samples[key].append(
                dict(
                    **result,
                    id=row["id"],
                    prompt=tok.decode(prompt),
                    text=tok.decode(ids, skip_special_tokens=False),
                    reference=tok.decode(row["ids"][32:56]),
                    quality=quality(ids, support),
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                )
            )
    result = {}
    for k, items in samples.items():
        elapsed = sum(s["seconds"] for s in items)
        tokens = [x for s in items for x in s["ids"]]
        result[k] = dict(
            mean_ms=elapsed * 1000 / len(items),
            median_ms=median(s["seconds"] for s in items) * 1000,
            tokens_s=len(tokens) / elapsed,
            distinct_ids=len(set(tokens)),
            layers=sum(s["layers"] for s in items),
            flops=sum(s["flops"] for s in items),
            mean_tokens=mean(len(s["ids"]) for s in items),
            quality=average([s["quality"] for s in items]),
            samples=items,
        )
    return result


def run(root: Path):
    torch.set_num_threads(2)
    root.mkdir(parents=True, exist_ok=False)
    protocol = read(SOURCE / "protocol.json")["protocol"]
    if digest(DATA / "manifest.json") != protocol["data"]["source"]:
        raise ValueError("data changed")
    tok, panels = load(DATA, ("train", "validation"))
    support = training_stats(panels["train"])[1]
    rows = panels["validation"]
    ids = torch.tensor([r["ids"] for r in rows], device="cuda")
    save_json(
        root / "protocol.json",
        dict(
            hardware=hardware(),
            pilot=digest(SOURCE / "protocol.json"),
            ids=[r["id"] for r in rows],
            arms={k: vars(v) for k, v in ARMS.items()},
            block_seeds="674+start; 45000+start; 9000+start (random order)",
            generation_seeds="4500+prompt+1000*block; 6100+prompt+100*block (random order)",
        ),
    )
    for f in ("ce", "duo"):
        path = SOURCE / f / "tokens-1000000.pt"
        checksum = digest(path)
        if checksum != read(SOURCE / f / "curve-1000000.json")["checkpoint"]:
            raise ValueError("checkpoint mismatch")
        model, state = load_model(path, "cuda")
        if (
            state["binding"] != digest(SOURCE / "protocol.json")
            or state["family"] != f
            or model.cfg.parameters() != 14896768
            or state["tokens"] != 1000000
        ):
            raise ValueError("wrong checkpoint")
        replay = read(SOURCE / "block-replay.json")[f]["1000000"]
        result = score_panel(model, ids, replay)
        save_json(root / f"{f}-panel.json", dict(checkpoint=checksum, **result))
        print(
            f,
            "final",
            {k: round(v["final"], 4) for k, v in result["arms"].items()},
            flush=True,
        )
        generate(model, rows[0]["ids"][:32], "reference", 0)
        samples = benchmark(model, tok, rows[:8], support)
        save_json(root / f"{f}-generation.json", samples)
        print(f, "ms", {k: round(v["mean_ms"]) for k, v in samples.items()}, flush=True)
        del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/story-decoding"))
    run(parser.parse_args().root)
