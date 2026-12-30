"""Bounded continuation of the two original 1M story fits with fresh stories."""

import argparse
from array import array
import hashlib
from pathlib import Path
import random

import torch

from data.stories import documents, load, WIDTH
from data.story_pilot import plan
from data.tokenize import BOS, EOS
from evaluation.stories import training_stats
from experiments.baseline import model_for
from experiments.corruption import optimizer
from experiments.story_decoding import DATA, SOURCE
from experiments.story_pilot import assess, fit_interval
from minibasil.runtime import digest, hardware, save_json
from scripts.baseline_report import read

ROOT = Path("runs/story-continue")
TARGETS = (1250000, 1500000)
SEED = 7732


def grams(ids, width):
    raw = array("H", ids).tobytes()
    return {raw[j : j + 2 * width] for j in range(0, len(raw) - 2 * width + 1, 2)}


def fresh(tok, panels, old, raw, *, candidates_count=8500, sizes=None, seed=SEED):
    """No earlier documents, tokenizer training documents or reused long spans."""
    held = [r for key in ("validation", "test", "calibration") for r in panels[key]]
    used = old + panels["train"] + held
    seen = {r["id"] for r in used}
    documents(raw, set_for_tokenizer := set(), 1600)
    seen.update(set_for_tokenizer)
    for part in (DATA / "valid.part").read_bytes().split(b"<|endoftext|>")[:-1]:
        normalized = " ".join(part.decode().casefold().split())
        seen.add(hashlib.sha256(normalized.encode()).hexdigest())
    reserved = {g for r in held for g in grams(r["ids"], 16)}
    prior = {g for r in used for g in grams(r["ids"], 32)}
    candidates = documents(raw, seen, candidates_count)
    rng = random.Random(seed)
    rng.shuffle(candidates)
    if sizes is None:
        sizes = [n for _ in TARGETS for group in plan(WIDTH, 250000) for n in group]
    extra = []
    for key, text in candidates:
        ids = [BOS, *tok.encode(text).ids, EOS]
        last = len(ids) - WIDTH
        if last < 0:
            continue
        start = last if rng.random() < 0.125 else rng.randint(0, last)
        window = ids[start : start + sizes[len(extra)]]
        spans = grams(window, 32)
        if not spans.isdisjoint(prior) or not grams(window, 16).isdisjoint(reserved):
            continue
        prior.update(spans)
        extra.append(dict(id=key, start=start, ids=window))
        if len(extra) == len(sizes):
            return extra
    raise ValueError("insufficient fresh training stories")


def groups(rows):
    cursor = 0
    for t in TARGETS:
        batches = []
        for sizes in plan(WIDTH, 250000):
            part = rows[cursor : cursor + len(sizes)]
            if [len(x["ids"]) for x in part] != sizes:
                raise ValueError("window schedule mismatch")
            batches.append(part)
            cursor += len(part)
        yield t, batches
    if cursor != len(rows):
        raise ValueError("extra windows")


def restore(path, family, cfg, binding, slots, checksum):
    if digest(path) != checksum:
        raise ValueError("checkpoint digest")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state["binding"] != binding
        or state["tokens"] != slots
        or state["family"] != family
    ):
        raise ValueError("incorrect parent")
    model = model_for(family, cfg["base"])
    if model.cfg.parameters() != 14896768:
        raise ValueError("model mismatch")
    model.load_state_dict(state["weights"], strict=True)
    opt = optimizer(model, cfg["lr"][family])
    opt.load_state_dict(state["optimizer"])
    if opt.param_groups[0]["lr"] != cfg["lr"][family] or not opt.state:
        raise ValueError("optimizer mismatch")
    if {int(s["step"]) for s in opt.state.values()} != {state["step"]}:
        raise ValueError("AdamW moments misaligned")
    if (
        state["progress"]["tokens"] != slots
        or state["progress"]["step"] != state["step"]
    ):
        raise ValueError("cursor mismatch")
    return model, opt, state["progress"]


def run(root: Path):
    torch.set_num_threads(2)
    cfg = read(SOURCE / "protocol.json")["protocol"]
    src = SOURCE / "data"
    for path, key in [
        (src / "train.part", "raw"),
        (src / "extra.json", "sha256"),
        (DATA / "manifest.json", "source"),
    ]:
        if digest(path) != cfg["data"][key]:
            raise ValueError("source changed")
    tok, panels = load(DATA, ("train", "validation", "calibration", "test"))
    if (
        digest(DATA / "valid.part")
        != read(DATA / "manifest.json")["sha256"]["valid.part"]
    ):
        raise ValueError("validation file changed")
    root.mkdir(parents=True, exist_ok=True)
    meta = root / "protocol.json"
    data = root / "data/windows.json"
    parents = {
        f: read(SOURCE / f / "curve-1000000.json")["checkpoint"] for f in ("ce", "duo")
    }
    pilot = digest(SOURCE / "protocol.json")
    protocol = dict(pilot=pilot, parents=parents, targets=list(TARGETS), seed=SEED)
    if not meta.exists():
        if data.exists():
            raise FileExistsError(data)
        rows = fresh(
            tok, panels, read(src / "extra.json"), (src / "train.part").read_bytes()
        )
        save_json(data, rows)
        save_json(
            meta, dict(protocol=protocol, windows=digest(data), hardware=hardware())
        )
    if read(meta)["protocol"] != protocol or read(meta)["windows"] != digest(data):
        raise ValueError("changed continuation inputs")
    rows = read(data)
    print("Fresh training windows", len(rows), digest(data), flush=True)
    stats = training_stats(panels["train"])
    prior = 1000000
    for target, batches in groups(rows):
        for family in parents:
            folder = root / family
            folder.mkdir(exist_ok=True)
            report = folder / f"curve-{target}.json"
            path = folder / f"tokens-{target}.pt"
            binding = digest(meta)
            if report.exists():
                result = read(report)
                if result["checkpoint"] != digest(path) or result["binding"] != binding:
                    raise ValueError("changed result")
                continue
            source = SOURCE if prior == 1000000 else root
            base = source / family
            checksum = read(base / f"curve-{prior}.json")["checkpoint"]
            parent = base / f"tokens-{prior}.pt"
            if path.exists():
                net, opt, progress = restore(
                    path, family, cfg, binding, target, digest(path)
                )
            else:
                net, opt, start = restore(
                    parent,
                    family,
                    cfg,
                    pilot if prior == 1000000 else binding,
                    prior,
                    checksum,
                )
                print(
                    "Resumed",
                    family,
                    prior,
                    start["step"],
                    "AdamW tensors",
                    len(opt.state),
                    flush=True,
                )
                progress = fit_interval(
                    folder,
                    target,
                    batches,
                    net,
                    opt,
                    family,
                    cfg["settings"]["sampler"],
                    start,
                    binding,
                )
            result = dict(
                **progress,
                **assess(
                    net,
                    family,
                    tok,
                    cfg["base"],
                    panels["validation"],
                    stats,
                    cfg["levels"],
                ),
                checkpoint=digest(path),
                parent=checksum,
                binding=binding,
            )
            save_json(report, result)
            print(
                family, target, result["validation_loss"], result["metrics"], flush=True
            )
            del net, opt
        prior = target


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    run(p.parse_args().root)
