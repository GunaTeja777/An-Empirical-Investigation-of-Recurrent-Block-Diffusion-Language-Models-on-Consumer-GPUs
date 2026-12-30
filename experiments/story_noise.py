"""Calibrate a small, fixed set of inference schedules on fresh validation rows."""

import argparse
import random
from pathlib import Path

import torch

from data.stories import documents, load
from data.tokenize import BOS, EOS
from evaluation.story_decoding import Strategy, block
from experiments.story_continue import ROOT as CONTINUE, grams
from experiments.story_decoding import DATA, SOURCE
from minibasil.runtime import digest, hardware, save_json, seed_all
from scripts.baseline_report import read
from training.train import load_model

ROOT = Path("runs/story-noise")
SLOTS = 1500000


def grid(k: int) -> dict[str, tuple[float, ...]]:
    if k not in (2, 4, 8):
        raise ValueError("unsupported writes")
    original = tuple(r / 8 for r in range(8, 0, -k))
    candidates = {"original": original}
    for name, t in (
        ("full", 1.0),
        ("mid", 0.5),
        ("constant75", 0.75),
        ("constant90", 0.9),
    ):
        candidates[name] = (t,) * len(original)
    for t in (0.75, 0.9):
        candidates[f"floor{int(t * 100)}"] = tuple(max(t, v) for v in original)
    return candidates


def inputs(*, exclude=(), size=48, seed=90813):
    tok, panels = load(DATA, ("train", "validation", "calibration", "test"))
    manifest = read(DATA / "manifest.json")
    if digest(DATA / "valid.part") != manifest["sha256"]["valid.part"]:
        raise ValueError("validation prefix changed")
    old = read(SOURCE / "protocol.json")["protocol"]["data"]
    for file, expected in [
        (DATA / "manifest.json", old["source"]),
        (SOURCE / "data/extra.json", old["sha256"]),
        (CONTINUE / "data/windows.json", read(CONTINUE / "protocol.json")["windows"]),
    ]:
        if digest(file) != expected:
            raise ValueError("source changed")
    used = (
        [r for rows in panels.values() for r in rows]
        + read(SOURCE / "data/extra.json")
        + read(CONTINUE / "data/windows.json")
    )
    used.extend(exclude)
    seen = {r["id"] for r in used}
    documents((DATA / "train.part").read_bytes(), tokenizer_ids := set(), 1600)
    seen.update(tokenizer_ids)
    spans = {g for r in used for g in grams(r["ids"], 16)}
    choices = documents((DATA / "valid.part").read_bytes(), seen, 400)
    rng = random.Random(seed)
    rng.shuffle(choices)
    tuning = []
    for key, text in choices:
        ids = [BOS, *tok.encode(text).ids, EOS]
        if len(ids) < 96:
            continue
        start = rng.randint(0, len(ids) - 96)
        window = ids[start : start + 96]
        matches = grams(window, 16)
        if not spans.isdisjoint(matches):
            continue
        spans.update(matches)
        tuning.append(dict(id=key, ids=window, start=start))
        if len(tuning) == size:
            return tok, panels, tuning
    raise ValueError("not enough unseen validation windows")


def frozen(family):
    path = CONTINUE / family / f"tokens-{SLOTS}.pt"
    checksum = digest(path)
    if checksum != read(path.with_name(f"curve-{SLOTS}.json"))["checkpoint"]:
        raise ValueError("changed checkpoint")
    net, state = load_model(path, "cuda")
    if (
        net.cfg.parameters() != 14896768
        or state["tokens"] != SLOTS
        or state["family"] != family
        or state["binding"] != digest(CONTINUE / "protocol.json")
    ):
        raise ValueError("incompatible continuation")
    return net.requires_grad_(False), checksum


@torch.inference_mode()
def calibrate(net, ids, k):
    candidates = grid(k)
    seen = {}
    for times in candidates.values():
        if times in seen:
            continue
        parts = []
        for start in (8, 40, 80):
            y = ids[:, start : start + 8]
            seed_all(8001 + start)
            x = torch.cat([ids[:, :start], torch.randint_like(y, 4096)], 1)

            def record(x, latent, remaining, active, new, logits):
                score = -logits.log_softmax(-1).gather(-1, y[..., None]).squeeze(-1)
                parts.append(score.masked_fill(~new, 0).sum())

            seed_all(9991 + start)
            block(net, x, Strategy(k=k), 0, observe=record, times=times)
        seen[times] = float(torch.stack(parts).sum()) / (len(ids) * 3 * 8)
    scores = {name: seen[t] for name, t in candidates.items()}
    winner = min(scores, key=scores.get)
    return dict(winner=winner, times=candidates[winner], nll=scores)


def run(root):
    torch.set_num_threads(2)
    if (root / "calibration.json").exists():
        raise FileExistsError("calibration already frozen")
    _, panels, tuning = inputs()
    ids = torch.tensor([r["ids"] for r in tuning], device="cuda")
    result = dict(
        hardware=hardware(),
        tuning=tuning,
        evaluation=[x["id"] for x in panels["validation"]],
        checkpoints={},
        fits={},
    )
    for f in ("ce", "duo"):
        net, result["checkpoints"][f] = frozen(f)
        result["fits"][f] = {}
        for k in (2, 4, 8):
            fit = calibrate(net, ids, k)
            result["fits"][f][k] = fit
            print(f, k, fit, flush=True)
        del net
    save_json(root / "calibration.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    run(p.parse_args().root)
