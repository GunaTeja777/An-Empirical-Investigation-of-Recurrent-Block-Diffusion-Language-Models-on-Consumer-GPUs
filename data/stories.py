"""A small pinned TinyStories sample. Fetch bounded prefixes, never the multi-GB corpus."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import urllib.request

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from data.tokenize import BOS, EOS, SPECIAL
from minibasil.runtime import digest, save_json

REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/" + REVISION
SIZES = {"train": 1024, "validation": 64, "calibration": 16, "test": 32}
WIDTH = 96


def fetch(root: Path, split: str, limit: int) -> bytes:
    path = root / f"{split}.part"
    if not path.exists():
        req = urllib.request.Request(
            f"{BASE}/TinyStories-{split}.txt", headers={"Range": f"bytes=0-{limit - 1}"}
        )
        with urllib.request.urlopen(req, timeout=60) as response:
            if response.status == 206 and not response.headers.get(
                "Content-Range", ""
            ).startswith("bytes 0-"):
                raise ValueError("not the start of the file")
            content = response.read(limit)
        if len(content) != limit or b"<|endoftext|>" not in content:
            raise ValueError("invalid TinyStories prefix")
        path.write_bytes(content)
    raw = path.read_bytes()
    if len(raw) != limit:
        raise ValueError("truncated local source")
    return raw


def documents(raw: bytes, seen: set[str], limit: int) -> list[tuple[str, str]]:
    items = []
    # Drop the last, potentially truncated document before decoding UTF-8.
    for block in raw.split(b"<|endoftext|>")[:-1]:
        text = block.decode("utf8").strip()
        normalized = " ".join(text.casefold().split())
        key = hashlib.sha256(normalized.encode()).hexdigest()
        if key in seen or len(normalized) < 400 or any(s in text for s in SPECIAL):
            continue
        seen.add(key)
        items.append((key, text))
        if len(items) == limit:
            return items
    raise ValueError(f"only {len(items)} complete qualifying stories")


def build(root: Path) -> None:
    if (root / "manifest.json").exists():
        raise FileExistsError("dataset exists; use a fresh destination")
    root.mkdir(parents=True, exist_ok=True)
    seen = set()
    train = documents(fetch(root, "train", 4 * 2**20), seen, 1600)
    valid = documents(fetch(root, "valid", 2**20), seen, 320)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        (text for _, text in train),
        trainer=trainers.BpeTrainer(
            vocab_size=4096,
            min_frequency=1,
            special_tokens=SPECIAL,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    if tok.get_vocab_size() != 4096 or [tok.token_to_id(s) for s in SPECIAL] != list(
        range(len(SPECIAL))
    ):
        raise ValueError("unexpected vocabulary")
    tok.save(str(root / "tokenizer.json"))
    rng = random.Random(773)
    prefixes = set()

    def windows(pool):
        rng.shuffle(pool)
        for key, text in pool:
            ids = [BOS, *tok.encode(text).ids, EOS]
            if len(ids) < WIDTH:
                continue
            last = len(ids) - WIDTH
            # Include endings deliberately rather than treating truncations as EOS.
            start = last if rng.random() < 0.125 else rng.randint(0, last)
            window = ids[start : start + WIDTH]
            prefix = tuple(window[:32])
            if prefix in prefixes:
                continue
            prefixes.add(prefix)
            yield dict(id=key, start=start, ids=window)

    streams = {"train": windows(train), "valid": windows(valid)}
    for name, size in SIZES.items():
        stream = streams["train" if name == "train" else "valid"]
        save_json(root / (name + ".json"), [next(stream) for _ in range(size)])
    files = [
        "train.part",
        "valid.part",
        "tokenizer.json",
        *(n + ".json" for n in SIZES),
    ]
    meta = dict(
        revision=REVISION,
        base=BASE,
        seed=773,
        tokenizer_documents=1600,
        sizes=SIZES,
        sha256={name: digest(root / name) for name in files},
    )
    save_json(root / "manifest.json", meta)
    print(meta)


def load(root: Path, names: tuple[str, ...]):
    meta = json.loads((root / "manifest.json").read_text())
    if meta["revision"] != REVISION or any(
        digest(root / f) != meta["sha256"][f]
        for f in ["tokenizer.json", *(name + ".json" for name in names)]
    ):
        raise ValueError("wrong source or modified data")
    panels = {name: json.loads((root / (name + ".json")).read_text()) for name in names}
    rows = [r for panel in panels.values() for r in panel]
    if (
        any(len(panels[name]) != SIZES[name] for name in names)
        or len({r["id"] for r in rows}) != len(rows)
        or len({tuple(r["ids"][:32]) for r in rows}) != len(rows)
        or any(len(r["ids"]) != WIDTH or EOS in r["ids"][:-1] for r in rows)
    ):
        raise ValueError("duplicate or misaligned story")
    return Tokenizer.from_file(str(root / "tokenizer.json")), panels


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/stories/data"))
    build(parser.parse_args().root)
