"""Replay uniform validation blocks through every fixed-four confidence commit."""

import argparse
from pathlib import Path

import torch

from data.stories import load
from data.tokenize import EOS
from minibasil.inference.decode import live_inputs
from minibasil.runtime import amp, digest, save_json, seed_all
from scripts.baseline_report import read
from training.train import load_model


@torch.no_grad()
def commits(model, x, mode="bf16"):
    """Vectorized stock one-block commits, before EOS truncation. Never receives labels."""
    b = model.cfg.block
    active = torch.ones_like(x[:, -b:], dtype=torch.bool)
    latent = None
    stages = []
    with amp(x.device.type, mode):
        for remaining in range(b, 0, -2):
            out = model(x, loops=4, latent=latent, **live_inputs(x, b, remaining))
            confidence, pred = out.logits.float().softmax(-1).max(-1)
            choice = confidence.masked_fill(~active, -1).topk(2, dim=1).indices
            # Completed proposal includes the earlier irrevocable commitments.
            stages.append(torch.where(active, pred, x[:, -b:]))
            x[:, -b:].scatter_(1, choice, pred.gather(1, choice))
            active.scatter_(1, choice, False)
            latent = out.latent
    return torch.stack(stages)


def replay(model, ids: torch.Tensor) -> list[dict]:
    targets = []
    proposals = []
    for start in range(8, ids.shape[1], 8):
        y = ids[:, start : start + 8]
        seed_all(674 + start)
        noisy = torch.randint_like(y, model.cfg.vocab)
        seed_all(45000 + start)
        proposals.append(commits(model, torch.cat([ids[:, :start], noisy], 1)))
        targets.append(y)
    gold = torch.cat(targets)
    scores = []
    for j, pred in enumerate(torch.cat(proposals, 1)):
        # In a single block the decoder returns up to and including the first EOS.
        eos = pred.eq(EOS)
        visible = (eos.long().cumsum(1) - eos.long()) == 0
        hit = pred.eq(gold)
        scores.append(
            dict(
                pass_number=j + 1,
                raw_hits=int(hit.sum()),
                hits=int((hit & visible).sum()),
                tokens=gold.numel(),
                blocks=len(gold),
                exact=int((hit & visible).all(1).sum()),
                early_eos=int((~visible[:, -1]).sum()),
            )
        )
    return scores


def run(root: Path):
    torch.set_num_threads(2)
    data = Path("runs/stories/data")
    protocol = read(root / "protocol.json")["protocol"]
    if digest(data / "manifest.json") != protocol["data"]["source"]:
        raise ValueError("different validation set")
    _, panels = load(data, ("validation",))
    ids = torch.tensor([row["ids"] for row in panels["validation"]], device="cuda")
    results = {}
    for family, history in read(root / "summary.json")["curves"].items():
        results[family] = {}
        for row in history:
            t = row["tokens"]
            if t not in protocol["settings"]["milestones"]:
                continue
            path = root / family / f"tokens-{t}.pt"
            if digest(path) != row["checkpoint"]:
                raise ValueError("checkpoint changed")
            model, state = load_model(path, "cuda")
            if state["binding"] != digest(root / "protocol.json"):
                raise ValueError("protocol changed")
            stages = replay(model, ids)
            if stages[0]["raw_hits"] != round(
                row["metrics"]["uniform"] * stages[0]["tokens"]
            ):
                raise ValueError("first pass differs from uniform panel")
            results[family][t] = stages
            print(family, t, [(s["hits"], s["exact"]) for s in stages], flush=True)
            del model
    save_json(root / "block-replay.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/story-pilot"))
    run(p.parse_args().root)
