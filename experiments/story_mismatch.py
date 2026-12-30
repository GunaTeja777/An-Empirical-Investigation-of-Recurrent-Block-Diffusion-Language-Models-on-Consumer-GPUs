"""Frozen-checkpoint noise schedules and separate, fixed-depth diagnostics."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data.stories import load
from data.tokenize import EOS
from evaluation.commit_metrics import pool, trajectory
from evaluation.context_completion import evaluate_pairs, make_pairs
from evaluation.stories import average, quality, training_stats
from evaluation.story_decoding import Strategy, block, measure, visible_hits
from experiments.story_continue import ROOT as CONTINUE
from experiments.story_noise import DATA, ROOT, SLOTS, frozen, grid
from experiments.story_progress import (
    compare,
    quality_delta,
    records,
    selected,
    story_means,
)
from minibasil.modeling.cost import layers, ops
from minibasil.runtime import digest, save_json, seed_all, sync
from scripts.baseline_report import read


@torch.inference_mode()
def replay(net, x, y, k, times, depth, repair=True, mode="bf16"):
    """Keep the factual trajectory intact. The diagnostic forward shares its RNG."""
    frames = []
    correction = None

    def before(ids, latent, kw):
        nonlocal correction
        if not frames or not repair:
            return
        with torch.random.fork_rng(devices=[x.device.index] if x.is_cuda else []):
            fixed = ids.clone()
            fixed[:, -8:] = torch.where(frames[-1]["new"], y, ids[:, -8:])
            out = net(fixed, loops=depth, latent=latent, **kw)
            correction = measure(out.logits, y)

    def capture(ids, latent, remaining, active, new, logits):
        data = measure(logits, y)
        current = ids[:, -8:].clone()
        proposal = torch.where(active, data["pred"], current)
        alt = correction if correction is not None else data
        frames.append(
            dict(
                **data,
                active=active,
                new=new,
                before=current,
                proposal=visible_hits(proposal, y),
                corrected=alt["hit"],
                corrected_nll=alt["nll"],
            )
        )

    block(
        net, x, Strategy(k=k), 0, mode, capture, depth=depth, times=times, before=before
    )
    return frames


def panel(net, ids, k, times, depth, ref, *, offset=0, benchmark=True):
    actual = []
    rotated = []
    inputs = []
    for start in range(8, 96, 8):
        y = ids[:, start : start + 8]
        seed_all(674 + start + offset)
        noise = torch.randint_like(y, 4096)
        for roll, stream in [(False, actual), (True, rotated)]:
            prompt = ids[:, :start]
            x = torch.cat([prompt.roll(1, 0) if roll else prompt, noise], 1)
            if not roll and benchmark:
                inputs.append(x)
            seed_all(45000 + start + offset)
            stream.append(replay(net, x, y, k, times, depth, repair=not roll))
    facts = [pool(rows) for rows in zip(*actual, strict=True)]
    wrong = [pool(rows) for rows in zip(*rotated, strict=True)]
    final = facts[-1]["proposal"]
    gold = torch.cat([ids[:, i : i + 8] for i in range(8, 96, 8)]).cpu()
    summary = trajectory(facts, gold, final if ref is None else ref)
    doc = records(facts, None)
    diffs = dict(
        repair=selected(facts, "corrected") - selected(facts, "hit"),
        repair_nll=selected(facts, "nll") - selected(facts, "corrected_nll"),
        context_nll=selected(wrong, "nll") - selected(facts, "nll"),
        context_accuracy=final.float() - wrong[-1]["proposal"].float(),
    )
    for name, val in diffs.items():
        doc["scores"][name] = story_means(val)
        summary[name] = float(val.mean())
    for p, f in zip(summary["passes"], facts, strict=True):
        p["repaired_new"] = float(f["corrected"][f["new"]].float().mean())
    if not benchmark:
        return summary, doc, final
    seconds = 0.0
    for x in inputs:
        seed_all(45000 + x.size(1) - 8 + offset)
        sync("cuda")
        start = perf_counter()
        block(net, x, Strategy(k=k), 0, depth=depth, times=times)
        sync("cuda")
        seconds += perf_counter() - start
    summary["timing"] = dict(
        seconds=seconds,
        layers=704 * (8 // k) * layers(net.cfg, depth, 1),
        flops=64
        * sum(
            ops(net.cfg, x.size(1), 8, depth, 1, feedback=j > 0) + 6 * 8 * 4096 + 64
            for x in inputs
            for j in range(8 // k)
        ),
    )
    return summary, doc, final


@torch.inference_mode()
def free(net, tok, ids, support, k, times, depth, *, offset=0):
    x = ids[:, :32]
    for j in range(3):
        seed_all(80640 + j + offset)
        noise = torch.randint(4096, (len(ids), 8), device=x.device)
        chunk = block(
            net, torch.cat([x, noise], 1), Strategy(k=k), 0, depth=depth, times=times
        )
        x = torch.cat([x, chunk], 1)
    rows = []
    for prompt, reply in zip(ids[:, :32].tolist(), x[:, 32:].tolist(), strict=True):
        if EOS in reply:
            reply = reply[: reply.index(EOS) + 1]
        rows.append(
            dict(
                prompt=tok.decode(prompt),
                text=tok.decode(reply, skip_special_tokens=False),
                metrics=dict(
                    **quality(reply, support), length=len(reply), unique=len(set(reply))
                ),
            )
        )
    return dict(rows=rows, mean=average([r["metrics"] for r in rows]))


def plan(fits):
    for k in (2, 4, 8):
        candidates = grid(k)
        fit = fits[str(k)]
        if tuple(fit["times"]) != candidates[fit["winner"]] or fit["winner"] != min(
            fit["nll"], key=fit["nll"].get
        ):
            raise ValueError("calibration mismatch")
        for name in ("original", "full", "mid", "calibrated"):
            yield (
                f"{name}-{k}",
                k,
                candidates[fit["winner"] if name == "calibrated" else name],
                4,
            )
    for depth in (1, 2, 3):
        yield f"depth-{depth}", 2, grid(2)["original"], depth


def task_delta(now, ref):
    # Resample paired prompts within each task family.
    rng = np.random.default_rng(93)
    w = (
        np.concatenate(
            [rng.multinomial(32, [1 / 32] * 32, size=10000) for _ in range(4)], axis=1
        )
        / 128
    )
    result = {}
    for name, v in now["per_pair"].items():
        diff = np.subtract(v, ref["per_pair"][name])
        result[name] = dict(
            delta=float(diff.mean()),
            interval=np.quantile(w @ diff, [0.025, 0.975]).tolist(),
        )
    return result


def run(root: Path):
    torch.set_num_threads(2)
    tok, panels = load(DATA, ("train", "validation"))
    cal = read(root / "calibration.json")
    if cal["evaluation"] != [r["id"] for r in panels["validation"]] or set(
        cal["evaluation"]
    ) & {r["id"] for r in cal["tuning"]}:
        raise ValueError("validation split mismatch")
    ids = torch.tensor([r["ids"] for r in panels["validation"]], device="cuda")
    support = training_stats(panels["train"])[1]
    tasks = make_pairs(tok)
    save_json(root / "completion-pairs.json", tasks)
    binding = dict(
        calibration=digest(root / "calibration.json"),
        tasks=digest(root / "completion-pairs.json"),
    )
    print("paired tasks", len(tasks), flush=True)
    for f in ("ce", "duo"):
        model, checksum = frozen(f)
        if checksum != cal["checkpoints"][f]:
            raise ValueError("calibrated for a different model")
        archive = read(CONTINUE / f / f"decoding-{SLOTS}.json")
        refs = {}
        aliases = {}
        unique = {}
        for key, k, times, depth in plan(cal["fits"][f]):
            tag = (k, times, depth)
            if tag in unique:
                aliases[key] = unique[tag]
                continue
            unique[tag] = key
            dest = root / f / (key + ".json")
            base = refs.get(k)
            if dest.exists():
                row = read(dest)
                if row["binding"] != binding:
                    raise ValueError("incompatible replay")
                last = torch.tensor(row["hits"], dtype=torch.bool)
            else:
                scores, stats, last = panel(
                    model, ids, k, times, depth, base[1] if base else None
                )
                samples = free(model, tok, ids, support, k, times, depth)
                deterministic = evaluate_pairs(model, tasks, k, times, depth)
                row = dict(
                    binding=binding,
                    k=k,
                    times=times,
                    depth=depth,
                    panel=scores,
                    stats=stats,
                    generation=samples,
                    deterministic=deterministic,
                    hits=last.int().tolist(),
                )
                if base:
                    ctrl = base[0]
                    row["vs_original"] = dict(
                        story=compare(stats, ctrl["stats"]),
                        quality=quality_delta(samples, ctrl["generation"]),
                        tasks=task_delta(deterministic, ctrl["deterministic"]),
                    )
                save_json(dest, row)
            if not base:
                old_key = {2: "reference", 4: "four", 8: "all"}[k]
                old = archive["arms"][old_key]
                if (
                    row["panel"]["final"] != old["final"]
                    or abs(row["panel"]["selected"]["nll"] - old["selected"]["nll"])
                    > 1e-5
                    or [s["text"] for s in row["generation"]["rows"]]
                    != [s["text"] for s in archive["continuations"][old_key]["rows"]]
                ):
                    raise ValueError("pilot replay mismatch")
                refs[k] = (row, last)
            print(
                f,
                key,
                row["panel"]["final"],
                row["panel"]["selected"]["nll"],
                row["deterministic"]["metrics"]["all"]["free"],
                flush=True,
            )
        save_json(root / f / "aliases.json", aliases)
        del model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    run(p.parse_args().root)
