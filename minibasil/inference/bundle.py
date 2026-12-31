"""Offline, inference-only loader for the MiniBasil DUO release. No pickle or training data."""

import argparse
import json
from pathlib import Path

from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch

from data.tokenize import SPECIAL
from minibasil.config import Model
from minibasil.inference.decode import decode
from minibasil.modeling.network import Transformer
from minibasil.runtime import digest, precision, seed_all

FORMAT = "minibasil-duo-v1"
FILES = ("config.json", "tokenizer.json", "model.safetensors")
PROMPT = "Once upon a time, there was a"


def load_bundle(root: Path | str, device: str = "cpu") -> tuple[Transformer, Tokenizer]:
    """Verify local assets, reconstruct the exact network and load all keys strictly."""
    root = Path(root)
    hashes = json.loads((root / "manifest.json").read_text(encoding="utf8"))["sha256"]
    for name in FILES:
        if digest(root / name) != hashes[name]:
            raise ValueError(f"checksum mismatch: {name}")
    spec = json.loads((root / "config.json").read_text(encoding="utf8"))
    if spec["format"] != FORMAT or spec["objective"] != "duo":
        raise ValueError("not a MiniBasil DUO bundle")
    cfg = Model(**spec["model"])
    if cfg != Model() or spec["parameters"] != cfg.parameters():
        raise ValueError("unexpected MiniBasil architecture")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    if tok.get_vocab_size() != cfg.vocab or any(
        tok.token_to_id(word) != i for i, word in enumerate(SPECIAL)
    ):
        raise ValueError("invalid vocabulary or special IDs")
    model = Transformer(cfg)
    weights = load_file(str(root / "model.safetensors"), device="cpu")
    if any(value.dtype != torch.float32 for value in weights.values()):
        raise ValueError("expected FP32 weights")
    model.load_state_dict(weights, strict=True)
    return model.requires_grad_(False).to(device).eval(), tok


def complete(
    model: Transformer,
    tok: Tokenizer,
    prompt: str,
    *,
    seed: int = 42,
    depth: int = 4,
    budget: int = 24,
) -> dict:
    """Native two-write decoding; preserve the supplied prompt without padding or cropping."""
    prefix = tok.encode(prompt).ids
    if not prefix or len(prefix) % model.cfg.block:
        raise ValueError(
            f"prompt has {len(prefix)} tokens; use a positive multiple of {model.cfg.block}"
        )
    mode = precision(next(model.parameters()).device.type, "auto")
    seed_all(seed)
    out, stats = decode(model, prefix, budget, depth, mode, commit=2)
    return dict(
        prompt=prompt,
        seed=seed,
        depth=depth,
        precision=mode,
        ids=out,
        text=tok.decode(out, skip_special_tokens=False),
        stats=stats,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--depth", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--budget", type=int, default=24)
    args = parser.parse_args()
    torch.set_num_threads(2)
    net, tokenizer = load_bundle(args.bundle, args.device)
    print(
        json.dumps(
            complete(
                net,
                tokenizer,
                args.prompt,
                seed=args.seed,
                depth=args.depth,
                budget=args.budget,
            ),
            indent=2,
        )
    )
