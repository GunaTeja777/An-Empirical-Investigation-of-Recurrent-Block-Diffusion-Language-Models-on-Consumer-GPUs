"""Audit the immutable pilot before running the learning controls."""

import argparse
from pathlib import Path
import torch
from tokenizers import Tokenizer
from data.curriculum import generate
from evaluation.arithmetic import audit
from minibasil.runtime import check_data, digest, save_json, hardware
from training.train import load_model


def prepare(root: Path, pilot: Path):
    torch.set_num_threads(2)
    ckpt = pilot / "sft/tokens-1000000.pt"
    model, state = load_model(ckpt, "cuda")
    if (
        state["data"] != check_data(pilot / "data", "train", "validation")
        or state["prior_tokens"] + state["tokens"] != 1_000_000
    ):
        raise ValueError("pilot data or token count mismatch")
    root.mkdir(exist_ok=False, parents=True)
    save_json(
        root / "source.json",
        dict(checkpoint=digest(ckpt), manifest=state["data"], hardware=hardware()),
    )
    tok = Tokenizer.from_file(str(pilot / "data/tokenizer.json"))
    audit(pilot, model, tok, root / "audit.json", "bf16")
    generate(root / "data", pilot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/arithmetic"))
    parser.add_argument("--pilot", type=Path, default=Path("runs/pilot-1m"))
    args = parser.parse_args()
    prepare(args.out, args.pilot)
