"""Sensitivity check: same facts, complete sentence lead-ins and neutral articles."""

import argparse
from itertools import combinations
from pathlib import Path
import re
import torch

from data.stories import load
from evaluation.context_completion import evaluate_pairs
from experiments.story_mismatch import plan, task_delta
from experiments.story_noise import DATA, ROOT, frozen
from minibasil.runtime import save_json
from scripts.baseline_report import read


def natural(tok, pairs):
    filler = [
        "It was sunny.",
        "It was warm outside.",
        "The sky was blue.",
        "The birds were singing.",
        "The sun was shining brightly.",
        "It was a lovely day.",
        "The children were outside playing together.",
        "Everyone was having a good time.",
        "They were all having fun together.",
    ]
    leads = {}
    for n in (1, 2, 3, 4):
        for parts in combinations(filler, n):
            text = " ".join(parts)
            leads.setdefault(len(tok.encode(text).ids), text)
    for p in pairs:
        for row in p["variants"]:
            body = row["prompt"].split("together.")[-1]
            body = re.sub(r" (held|had) a ", r" \1 the ", body)
            need = 32 - len(tok.encode(body).ids)
            text = leads[need] + body
            ids = tok.encode(text).ids
            if len(ids) != 32 or row["answer"] not in ids:
                raise ValueError("unaligned fact")
            row.update(prefix=ids, prompt=text)
    return pairs


def run(root):
    torch.set_num_threads(2)
    tok, _ = load(DATA, ("validation",))
    pairs = natural(tok, read(root / "completion-pairs.json"))
    save_json(root / "sentence-pairs.json", pairs)
    cal = read(root / "calibration.json")
    for f in ("ce", "duo"):
        model, checksum = frozen(f)
        if checksum != cal["checkpoints"][f]:
            raise ValueError("different weights")
        results = {}
        cache = {}
        for key, k, times, depth in plan(cal["fits"][f]):
            tag = (k, times, depth)
            if tag not in cache:
                row = evaluate_pairs(model, pairs, k, times, depth)
                if key != f"original-{k}":
                    row["vs_original"] = task_delta(row, results[f"original-{k}"])
                cache[tag] = row
            results[key] = cache[tag]
        save_json(root / f / "sentence-control.json", results)
        print(
            f, {k: v["metrics"]["all"]["both"] for k, v in results.items()}, flush=True
        )
        del model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    run(p.parse_args().root)
