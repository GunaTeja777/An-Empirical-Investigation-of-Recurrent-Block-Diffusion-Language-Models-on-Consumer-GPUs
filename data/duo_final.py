"""Extend the pinned story stream beyond the paired 5M exposure, one window per document."""

import argparse
import hashlib
import json
from pathlib import Path
import random

from data.stories import documents, fetch, load, WIDTH
from data.tokenize import BOS, EOS
from experiments.story_continue import grams
from experiments.story_noise import SOURCE, DATA, CONTINUE, ROOT as NOISE
from experiments.story_scale import BASE, ROOT as CE, schedule
from minibasil.runtime import digest, save_json
from scripts.baseline_report import read

ROOT = Path("runs/duo-final")
RAW = "cc7134e92af92624e8d67923b7012756d7397e079adfaa0a2d4e8aaad4aa9f89"
SEED = 7735


def prefix():
    first = read(BASE / "protocol.json")["protocol"]
    second = read(CE / "protocol.json")["protocol"]
    files = [
        (BASE / "windows.json", first["windows"]),
        (CE / "data/windows.json", second["windows"]),
        (NOISE / "calibration.json", second["calibration"]),
        (NOISE / "sentence-pairs.json", second["pairs"]),
        (CONTINUE / "data/windows.json", read(CONTINUE / "protocol.json")["windows"]),
        (
            SOURCE / "data/extra.json",
            read(SOURCE / "protocol.json")["protocol"]["data"]["sha256"],
        ),
    ]
    for path, sha in files:
        if digest(path) != sha:
            raise ValueError(f"unverified input: {path}")
    return read(files[0][0]) + read(files[1][0])


def build(root):
    data = root / "data"
    data.mkdir(exist_ok=True, parents=True)
    manifest = data / "manifest.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    raw = fetch(data, "train", 304 * 2**20)
    if (
        digest(data / "train.part") != RAW
        or raw[: 80 * 2**20] != (CE / "data/train.part").read_bytes()
    ):
        raise ValueError("unexpected extended source")
    tok, panels = load(DATA, ("train", "validation", "test", "calibration"))
    previous = (
        prefix()
        + read(CONTINUE / "data/windows.json")
        + read(SOURCE / "data/extra.json")
        + panels["train"]
    )
    held = (
        panels["validation"]
        + panels["test"]
        + panels["calibration"]
        + read(NOISE / "calibration.json")["tuning"]
        + read(CE / "protocol.json")["protocol"]["confirmation"]
    )
    seen = {r["id"] for r in previous + held}
    documents((DATA / "train.part").read_bytes(), tokenizer_ids := set(), 1600)
    seen.update(tokenizer_ids)
    if (
        digest(DATA / "valid.part")
        != read(DATA / "manifest.json")["sha256"]["valid.part"]
    ):
        raise ValueError("validation prefix changed")
    for chunk in (DATA / "valid.part").read_bytes().split(b"<|endoftext|>")[:-1]:
        seen.add(
            hashlib.sha256(
                " ".join(chunk.decode().casefold().split()).encode()
            ).hexdigest()
        )
    reserved = {g for r in held for g in grams(r["ids"], 16)}

    # Bounded-memory fixed-width fingerprints. A collision can only exclude a candidate.
    def spans(ids):
        return {hashlib.blake2b(g, digest_size=12).digest() for g in grams(ids, 32)}

    prior = {g for r in previous for g in spans(r["ids"])}
    del previous
    candidates = documents(raw, seen, 195000)
    del raw, seen
    rng = random.Random(SEED)
    rng.shuffle(candidates)
    stream = iter(candidates)
    sizes = [n for group in schedule() for n in group]
    outputs = {}
    for end in range(5250000, 20000001, 250000):
        rows = []
        while len(rows) < len(sizes):
            key, text = next(stream)
            ids = [BOS, *tok.encode(text).ids, EOS]
            last = len(ids) - WIDTH
            if last < 0:
                continue
            start = last if rng.random() < 0.125 else rng.randint(0, last)
            window = ids[start : start + sizes[len(rows)]]
            sig = spans(window)
            if not sig.isdisjoint(prior) or not grams(window, 16).isdisjoint(reserved):
                continue
            prior.update(sig)
            rows.append(dict(id=key, ids=window, start=start))
        path = data / f"windows-{end}.json"
        content = json.dumps(rows, separators=(",", ":")).encode()
        if path.exists() and path.read_bytes() != content:
            raise ValueError("conflicting previous dataset")
        path.write_bytes(content)
        outputs[path.name] = digest(path)
        if end % 1000000 == 0:
            print("windows ready through", end, flush=True)
    save_json(
        manifest,
        dict(raw=RAW, seed=SEED, files=outputs, ce=digest(CE / "protocol.json")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    build(p.parse_args().root)
