"""Inspect the stock decoder without directing its commitments."""

import torch
from data.tokenize import EOS, FINAL, prompt
from evaluation.arithmetic import result, summarize
from minibasil.inference.decode import decode
from minibasil.runtime import seed_all


def numeric_mass(
    logits: torch.Tensor,
    fixed: torch.Tensor,
    preview: torch.Tensor,
    digits: list[int],
    answer: str,
) -> dict:
    """After commits: probability of FINAL, canonical 0..99, EOS. Ignore the suffix."""
    # Point masses for locked slots, original independent position marginals elsewhere.
    p = logits[0].float().softmax(-1)
    p[fixed] = 0
    p[fixed, preview[fixed]] = 1
    one = p[0, FINAL] * p[1, digits].sum() * p[2, EOS]
    two = p[0, FINAL] * p[1, digits[1:]].sum() * p[2, digits].sum() * p[3, EOS]
    gold = [FINAL, *[digits[int(c)] for c in answer], EOS]
    correct = p[torch.arange(len(gold), device=p.device), gold].prod()
    return dict(valid_mass=float(one + two), gold_mass=float(correct))


@torch.no_grad()
def trace(
    model, tok, row: dict, seed: int, mode: str = "bf16", commit: int = 2
) -> list[dict]:
    seed_all(seed)
    frames = []
    digits = [tok.token_to_id(str(i)) for i in range(10)]

    def observe(ids, active, latent, remaining, logits, choice):
        probs, tokens = logits.softmax(-1).max(-1)
        # Existing commitments are irreversible. Preview the current argmax on open slots only.
        preview = torch.where(active, tokens, ids[:, -8:])[0]
        fixed = ~active[0]
        fixed[choice[0]] = True
        frames.append(
            dict(
                **result(tok, row, preview.tolist()),
                **numeric_mass(logits, fixed, preview, digits, row["answer"]),
                remaining=remaining,
                preview=preview.tolist(),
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
