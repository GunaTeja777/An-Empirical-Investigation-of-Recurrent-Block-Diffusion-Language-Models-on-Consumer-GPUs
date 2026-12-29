"""Inspect the stock decoder without directing its commitments."""

import torch
from data.tokenize import prompt
from evaluation.arithmetic import result, summarize
from minibasil.inference.decode import decode
from minibasil.runtime import seed_all


@torch.no_grad()
def trace(
    model, tok, row: dict, seed: int, mode: str = "bf16", commit: int = 2
) -> list[dict]:
    seed_all(seed)
    frames = []

    def observe(ids, active, latent, remaining, logits, choice):
        probs, tokens = logits.softmax(-1).max(-1)
        # Existing commitments are irreversible. Preview the current argmax on open slots only.
        preview = torch.where(active, tokens, ids[:, -8:])[0].tolist()
        frames.append(
            dict(
                **result(tok, row, preview),
                remaining=remaining,
                preview=preview,
                committed_now=choice[0].tolist(),
                confidence=probs.gather(1, choice)[0].tolist(),
            )
        )

    ids, _ = decode(
        model, prompt(tok, row, 8, False), 8, 4, mode, commit=commit, observe=observe
    )
    if frames[-1]["output"] != result(tok, row, ids)["output"]:
        raise RuntimeError("final preview differs from native generation")
    return frames


def inspect_passes(
    model, tok, rows: list[dict], seed: int, commit: int = 2
) -> list[dict]:
    traces = [trace(model, tok, r, seed + i, commit=commit) for i, r in enumerate(rows)]
    return [summarize(list(step)) for step in zip(*traces, strict=True)]
