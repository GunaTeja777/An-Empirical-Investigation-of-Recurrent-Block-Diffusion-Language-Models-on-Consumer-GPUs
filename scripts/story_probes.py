"""Post-hoc validation only: score all 11 block starts, pairing noise under context rotation."""

import argparse
from pathlib import Path
from statistics import mean

import torch
from data.stories import load, WIDTH
from evaluation.stories import next_block, training_stats
from minibasil.runtime import digest, save_json
from scripts.baseline_report import read
from scripts.repetition_report import paired_interval
from training.train import load_model


def run(root: Path) -> None:
    torch.set_num_threads(2)
    _, panels = load(root / "data", ("train", "validation"))
    ids = torch.tensor([r["ids"] for r in panels["validation"]], device="cuda")
    counts, _ = training_stats(panels["train"])
    results = {}
    for arm in ("ar", "ce", "duo"):
        directory = root / arm
        if read(directory / "protocol.json")["manifest"] != digest(
            root / "data/manifest.json"
        ):
            raise ValueError("changed dataset")
        model, _ = load_model(directory / "step128.pt", "cuda")
        raw = [
            next_block(model, ids, counts, i, seed=674 + i, per_story=True)
            for i in range(8, WIDTH, 8)
        ]
        key = "teacher" if arm == "ar" else "uniform"
        # Verify exact replay for the original prefix (32 + 674 = 706).
        recorded = read(directory / "curve-128.json")["probe"][key]
        if abs(recorded["nll"] - raw[3][key]["nll"]) > 1e-5:
            raise ValueError("saved checkpoint does not replay")
        observations = [
            mean(
                row["mismatched"]["story_nll"][i] - row[key]["story_nll"][i]
                for row in raw
            )
            for i in range(len(ids))
        ]
        summary = dict(
            unigram_nll=mean(r["unigram_nll"] for r in raw),
            prefix_gain=paired_interval(observations),
            **{
                m: mean(r[key][m] for r in raw)
                for m in ("nll", "accuracy", "first_nll", "first_accuracy")
            },
        )
        if arm != "ar":
            for part in ("changed", "retained"):
                summary[part] = {
                    k: sum(r["half"][part][k] for r in raw) for k in ("hits", "n")
                }
        results[arm] = dict(summary=summary, blocks=raw)
        print(arm, summary, flush=True)
        del model
    save_json(root / "probes.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/stories"))
    run(p.parse_args().root)
