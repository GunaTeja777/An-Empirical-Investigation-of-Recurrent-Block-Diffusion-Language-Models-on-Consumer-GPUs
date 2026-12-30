"""Extend the frozen story prefix, retaining the train tokenizer and all earlier panels."""

from pathlib import Path
import argparse
import random

from data.stories import documents, fetch, load, WIDTH, REVISION
from data.tokenize import BOS, EOS
from minibasil.runtime import digest, save_json


def plan(width: int, amount: int, batch_size: int = 8):
    """Balance the final minibatches; never cross a token milestone or silently overshoot."""
    whole, tail = divmod(amount, width)
    if width % 8 or tail % 8 or tail == 8 or amount <= 0:
        raise ValueError("non-aligned or empty reply")
    sizes = [width] * whole + ([tail] if tail else [])
    n = (len(sizes) + batch_size - 1) // batch_size
    # Evenly distribute short batches at the end.
    large, extra = divmod(len(sizes), n)
    batches = []
    for i in range(n):
        length = large + (i < extra)
        batches.append(sizes[:length])
        del sizes[:length]
    return batches


def windows_required(milestones):
    sizes = []
    pos = 98304
    for m in milestones:
        sizes.extend(n for group in plan(WIDTH, m - pos) for n in group)
        pos = m
    return sizes


def extend(source: Path, out: Path, settings):
    if (out / "extra.json").exists():
        raise FileExistsError("choose a fresh destination")
    out.mkdir(parents=True, exist_ok=True)
    tok, panels = load(source, ("train", "validation", "calibration", "test"))
    # Use only identifiers and token-prefix equality to exclude reserved material.
    rows = [row for panel in panels.values() for row in panel]
    seen = {r["id"] for r in rows}
    prefixes = {tuple(r["ids"][:32]) for r in rows}
    raw = fetch(out, "train", 24 * 2**20)
    if raw[: 4 * 2**20] != (source / "train.part").read_bytes():
        raise ValueError("training prefix changed")
    candidates = documents(raw, seen, 12000)
    rng = random.Random(settings["data_seed"])
    rng.shuffle(candidates)
    sizes = windows_required(settings["milestones"])
    extra = []
    for key, text in candidates:
        ids = [BOS, *tok.encode(text).ids, EOS]
        if len(ids) < WIDTH:
            continue
        last = len(ids) - WIDTH
        start = last if rng.random() < 0.125 else rng.randint(0, last)
        prefix = tuple(ids[start : start + 32])
        if prefix in prefixes:
            continue
        prefixes.add(prefix)
        extra.append(
            dict(id=key, start=start, ids=ids[start : start + sizes[len(extra)]])
        )
        if len(extra) == len(sizes):
            break
    if len(extra) != len(sizes):
        raise ValueError("insufficient distinct training documents")
    save_json(out / "extra.json", extra)
    info = dict(
        revision=REVISION,
        source=digest(source / "manifest.json"),
        raw=digest(out / "train.part"),
        rows=len(extra),
        tokens=sum(sizes),
        sha256=digest(out / "extra.json"),
    )
    save_json(out / "manifest.json", info)
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("runs/stories/data"))
    p.add_argument("--out", type=Path, default=Path("runs/story-pilot/data"))
    a = p.parse_args()
    import tomllib

    extend(a.source, a.out, tomllib.loads(Path("configs/story_pilot.toml").read_text()))
