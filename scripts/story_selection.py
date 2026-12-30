"""Score fixed-four checkpoints on the frozen validation panel. No test data."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from data.stories import load
from evaluation.story_recovery import decision, probe_level, summarize_updates
from evaluation.stories import training_stats, ready
from experiments.story_sweep import observed_loss
from minibasil.runtime import digest, save_json, seed_all
from scripts.baseline_report import read
from training.train import load_model


@torch.no_grad()
def validation_breakdown(model, ids, family, recorded):
    """Decompose the recorded native loss, not a CE substitute for DUO."""
    model.eval()
    seed_all(480)
    bins = []
    for x in ids.split(8):
        mask = torch.ones_like(x, dtype=torch.bool)
        mask[:, :8] = False
        _, per, obs, valid = observed_loss(model, x, mask, family)
        t = (1.0 - (-obs["sigma"]).exp()) / 0.999
        bins.append(torch.stack([t[valid], (x == obs["xt"])[valid], per[valid]]).cpu())
    times, retained, loss = torch.cat(bins, dim=1)
    if abs(float(loss.mean()) - recorded) > 1e-4:
        raise ValueError("validation loss did not replay")

    def partition(mask):
        n = int(mask.sum())
        return dict(
            n=n,
            mean=float(loss[mask].mean()) if n else None,
            contribution=float(loss[mask].sum() / loss.sum()),
        )

    result = {}
    for name, region in (
        ("all", times >= 0),
        ("0-.25", times < 0.25),
        (".25-.5", (times >= 0.25) & (times < 0.5)),
        (".5-.75", (times >= 0.5) & (times < 0.75)),
        (".75-1", times >= 0.75),
    ):
        result[name] = dict(
            retained=partition(region & retained.bool()),
            changed=partition(region & ~retained.bool()),
        )
    return result


def rank(row):
    return (-row["decision"]["recovery"], row["decision"]["full_nll"], row["lr"])


def assess(root: Path, source: Path):
    torch.set_num_threads(2)
    meta = read(root / "protocol.json")
    if digest(source / "data/manifest.json") != meta["manifest"]:
        raise ValueError("original data mismatch")
    _, panels = load(source / "data", ("train", "validation"))
    counts, _ = training_stats(panels["train"])
    ids = torch.tensor([r["ids"] for r in panels["validation"]], device="cuda")
    c = meta["study"]
    summary = {}
    winners = {}
    paired = None
    for family in ("ce", "duo"):
        trials = []
        for lr in c["rates"]:
            key = f"{family}-{lr}"
            folder = root / key
            checkpoint = folder / "step128.pt"
            if digest(checkpoint) != read(folder / "finished.json")["sha256"]:
                raise ValueError("changed checkpoint")
            logs = read(folder / "updates.json")
            exposures = [x["changed"] for x in logs]
            if paired is None:
                paired = exposures
            if exposures != paired or len(logs) != 128:
                raise ValueError("corruption mismatch")
            curves = [read(folder / f"curve-{i}.json") for i in (32, 64, 128)]
            last = curves[-1]
            model, state = load_model(checkpoint, "cuda")
            if (
                state["lr"] != lr
                or state["family"] != family
                or model.cfg.parameters() != 14896768
            ):
                raise ValueError("checkpoint mismatch")
            parts = validation_breakdown(model, ids, family, last["validation_loss"])
            levels = [probe_level(model, ids, counts, t) for t in c["levels"]]
            result = decision(levels)
            item = dict(
                key=key,
                lr=lr,
                family=family,
                levels=levels,
                decision=result,
                validation_parts=parts,
                training=summarize_updates(logs, c["clip"]),
                validation_loss=[r["validation_loss"] for r in curves],
                train_loss=[
                    mean(x["loss"] for x in logs[i:j])
                    for i, j in ((0, 32), (32, 64), (64, 128))
                ],
                quality=last["generation"]["quality"],
                adaptive_gate=ready(last),
                seconds=last["seconds"],
                tokens_s=state["tokens"] / last["seconds"],
                peak_mib=last["peak_mib"],
            )
            save_json(folder / "diagnostics.json", item)
            summary[key] = item
            trials.append(item)
            print(key, result, flush=True)
            del model, state
        winners[family] = min(trials, key=rank)["key"]
    reference = read(source / "ar/curve-128.json")
    if digest(source / "ar/step128.pt") != meta["source_checkpoints"]["ar"]:
        raise ValueError("changed AR reference")
    ar = dict(
        validation_loss=reference["validation_loss"],
        quality=reference["generation"]["quality"],
        teacher=reference["probe"]["teacher"],
    )
    proceed = all(summary[k]["decision"]["meaningful"] for k in winners.values())
    save_json(
        root / "selection.json",
        dict(
            winners=winners,
            paired_run_supported=proceed,
            trials=summary,
            ar=ar,
            mode=counts.most_common(1)[0][0],
            targets=sum(counts.values()),
        ),
    )
    print(winners, proceed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/story-sweep"))
    p.add_argument("--source", type=Path, default=Path("runs/stories"))
    a = p.parse_args()
    assess(a.root, a.source)
