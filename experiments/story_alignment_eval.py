"""Native validation of saved CE branches. Matched story clusters across noise draws."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from data.stories import load
from evaluation.context_completion import evaluate_pairs, make_pairs
from evaluation.stories import training_stats
from experiments.story_alignment import ARMS, MILESTONES, ROOT, OFFSETS
from experiments.story_mismatch import panel, free, task_delta
from experiments.story_noise import DATA, CONTINUE, SLOTS, ROOT as NOISE, grid
from experiments.story_progress import compare
from minibasil.runtime import save_json, digest
from scripts.baseline_report import read
from scripts.story_context_control import natural
from training.train import load_model


def combine(draws):
    """Average signed ECE-bin sums, not absolute deviations, over draws per story."""
    scores = {}
    for k in draws[0]["stats"]["scores"]:
        scores[k] = np.mean([d["stats"]["scores"][k] for d in draws], axis=0).tolist()
    for k in draws[0]["generation"]["mean"]:
        scores[k] = np.mean(
            [[r["metrics"][k] for r in d["generation"]["rows"]] for d in draws], axis=0
        ).tolist()
    bins = np.mean([d["stats"]["bins"] for d in draws], axis=0)
    tasks = {
        k: np.mean([d["tasks"]["per_pair"][k] for d in draws], axis=0).tolist()
        for k in draws[0]["tasks"]["per_pair"]
    }
    report = dict(
        metrics={k: mean(x) for k, x in scores.items()},
        facts={k: mean(x) for k, x in tasks.items()},
        passes=[
            mean(f["new"]["accuracy"] for f in frames)
            for frames in zip(*(d["panel"]["passes"] for d in draws), strict=True)
        ],
        exact_blocks=sum(d["panel"]["exact"] for d in draws),
        by_draw=[
            dict(
                offset=d["offset"],
                final=d["panel"]["final"],
                nll=d["panel"]["selected"]["nll"],
                ece=d["panel"]["selected"]["ece"],
                facts=d["tasks"]["metrics"]["all"],
            )
            for d in draws
        ],
    )
    report["metrics"]["ece"] = float(np.abs(bins.mean(1)).sum())
    return report, dict(scores=scores, bins=bins.tolist()), dict(per_pair=tasks)


def validate_row(net, tok, ids, support, pairs, offset, *, depth=4, benchmark=False):
    times = grid(2)["original"]
    results, stats, _ = panel(
        net, ids, 2, times, depth, None, offset=offset, benchmark=benchmark
    )
    results.pop("final_minus_reference")
    samples = free(net, tok, ids, support, 2, times, depth, offset=offset)
    facts = evaluate_pairs(net, pairs, 2, times, depth, offset=offset)
    return dict(
        offset=offset, panel=results, stats=stats, generation=samples, tasks=facts
    )


def checkpoints(root, spec):
    yield "parent", SLOTS, CONTINUE / "ce" / f"tokens-{SLOTS}.pt", spec["parent"]
    for target in MILESTONES:
        for arm in ARMS:
            folder = root / arm
            report = read(folder / f"train-{target}.json")
            if report["binding"] != digest(root / "protocol.json"):
                raise ValueError("changed training protocol")
            yield arm, target, folder / f"tokens-{target}.pt", report["checkpoint"]


def run(root):
    torch.set_num_threads(2)
    spec = read(root / "protocol.json")["protocol"]
    tok, panels = load(DATA, ("train", "validation"))
    if spec["validation"] != [r["id"] for r in panels["validation"]] or spec[
        "offsets"
    ] != list(OFFSETS):
        raise ValueError("unmatched validation draws")
    ids = torch.tensor([r["ids"] for r in panels["validation"]], device="cuda")
    support = training_stats(panels["train"])[1]
    pairs = natural(tok, make_pairs(tok))
    if pairs != read(NOISE / "sentence-pairs.json"):
        raise ValueError("unmatched facts")
    summary = {}
    matched = {}
    for arm, t, path, checksum in checkpoints(root, spec):
        if digest(path) != checksum:
            raise ValueError("changed checkpoint")
        net, state = load_model(path, "cuda")
        net.requires_grad_(False)
        if (
            state["family"] != "ce"
            or state["tokens"] != t
            or state.get("arm", "parent") != arm
            or net.cfg.parameters() != 14896768
        ):
            raise ValueError("incorrect checkpoint")
        name = f"{arm}-{t}"
        draws = []
        for offset in OFFSETS:
            dest = root / arm / f"eval-{t}-{offset}.json"
            if dest.exists():
                draw = read(dest)
                if draw["checkpoint"] != checksum or draw["offset"] != offset:
                    raise ValueError("changed evaluation inputs")
            else:
                draw = validate_row(net, tok, ids, support, pairs, offset)
                draw["checkpoint"] = checksum
                if arm == "parent" and offset == 0:
                    old = read(NOISE / "ce/original-2.json")
                    if (
                        draw["panel"]["final"] != old["panel"]["final"]
                        or draw["generation"] != old["generation"]
                        or draw["tasks"]["predictions"]
                        != read(NOISE / "ce/sentence-control.json")["original-2"][
                            "predictions"
                        ]
                    ):
                        raise ValueError("archived reference mismatch")
                save_json(dest, draw)
            draws.append(draw)
            print(
                name,
                offset,
                draw["panel"]["final"],
                draw["panel"]["selected"]["nll"],
                flush=True,
            )
        row, story, task = combine(draws)
        matched[name] = (story, task)
        for base in [f"parent-{SLOTS}", f"original-{t}", f"observed-{t}"]:
            if base != name and base in matched:
                s, p = matched[base]
                row["vs_" + base] = dict(
                    story=compare(story, s), facts=task_delta(task, p)
                )
        row["checkpoint"] = checksum
        if arm != "parent":
            row["train"] = read(root / arm / f"train-{t}.json")["interval"]
        summary[name] = row
        save_json(root / "summary.json", summary)
        del net


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    run(p.parse_args().root)
