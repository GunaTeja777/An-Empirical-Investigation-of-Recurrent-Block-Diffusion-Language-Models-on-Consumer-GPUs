"""Counterfactual completions with unambiguous, single-token answers."""

import random
import torch

from evaluation.story_decoding import Strategy, block
from minibasil.runtime import seed_all


def make_pairs(tok):
    names = "Lily Tom Ben Sam Tim Lucy Anna Jake Jane Emma Jack Max Ella John Mia Sara Bob Amy".split()
    colors = "red blue green yellow black white pink purple orange brown".split()
    items = "ball book toy hat cup box cake car".split()
    places = "park school garden house beach shop".split()
    animals = "cat dog bird fish duck frog horse rabbit bear mouse pig".split()
    rng = random.Random(4651)
    filler = (
        "It was a lovely morning. The sun was shining and the birds were singing. "
        "It was a nice day to play with friends. They had a lot of fun together."
    )
    rows = []
    seen = set()
    for kind, domain in [
        ("color", colors),
        ("binding", places),
        ("update", colors),
        ("copy", animals),
    ]:
        for i in range(32):
            name = names[(5 * i) % len(names)]
            other = names[(5 * i + 1 + i // len(names)) % len(names)]
            thing = items[i % len(items)]
            a, b = rng.sample(domain, 2)
            pair = []
            for first, second in ((a, b), (b, a)):
                if kind == "color":
                    question = (
                        f" {name} held a {first} {thing}. The color of the {thing} was"
                    )
                elif kind == "binding":
                    subject = other if i % 2 else name
                    question = (
                        f" {name} went to the {first}. {other} went to the {second}. "
                        f"Where did {subject} go? {subject} went to the"
                    )
                elif kind == "update":
                    question = (
                        f" {name} had a {first} {thing}. {name} painted it {second}. "
                        f"Now the color of the {thing} is"
                    )
                else:
                    question = f" {name} said the word {first}. {other} repeated the same word. The word was"
                word = (
                    second
                    if kind == "update" or (kind == "binding" and i % 2)
                    else first
                )
                target = tok.encode(" " + word).ids
                ids = tok.encode(filler + question).ids[-32:]
                if (
                    len(target) != 1
                    or len(ids) != 32
                    or len(tok.encode(question).ids) > 32
                ):
                    raise ValueError("task alignment or answer length")
                if tuple(ids) in seen:
                    raise ValueError("repeated prompt")
                seen.add(tuple(ids))
                pair.append(
                    dict(
                        prefix=ids, prompt=tok.decode(ids), answer=target[0], word=word
                    )
                )
            rows.append(dict(kind=kind, variants=pair))
    return rows


@torch.inference_mode()
def evaluate_pairs(
    model, pairs, k, times, depth, device="cuda", mode="bf16", *, offset=0
):
    """Free decoding first. Candidate comparison never constrains prediction."""
    variants = []
    for side in (0, 1):
        rows = [p["variants"][side] for p in pairs]
        prefix = torch.tensor([r["prefix"] for r in rows], device=device)
        seed_all(4432 + offset)
        x = torch.cat([prefix, torch.randint(4096, (len(rows), 8), device=device)], 1)
        z = []

        def capture(x, latent, remaining, active, new, logits):
            z.append(logits[:, 0].masked_fill(~new[:, :1], 0))

        seed_all(41532 + offset)
        ids = block(model, x, Strategy(k=k), 0, mode, capture, times=times, depth=depth)
        variants.append((ids[:, 0].cpu(), torch.stack(z).sum(0).log_softmax(-1).cpu()))
    targets = torch.tensor([[r["answer"] for r in p["variants"]] for p in pairs])
    predictions = torch.stack([v[0] for v in variants], 1)
    logits = torch.stack([v[1] for v in variants], 1)
    true = logits.gather(2, targets[..., None]).squeeze(2)
    foil = logits.gather(2, targets.flip(1)[..., None]).squeeze(2)
    hit = predictions == targets
    scores = dict(
        free=hit.float().mean(1),
        both=hit.all(1).float(),
        flips=predictions[:, 0].ne(predictions[:, 1]).float(),
        forced=((true > foil).float() + 0.5 * (true == foil)).mean(1),
        both_forced=(true > foil).all(1).float(),
        nll=-true.mean(1),
        context_gain=(true - foil).mean(1),
    )
    result = {}
    for kind in ["all", *sorted({p["kind"] for p in pairs})]:
        mask = torch.tensor([kind == "all" or p["kind"] == kind for p in pairs])
        result[kind] = {name: float(v[mask].mean()) for name, v in scores.items()}
    return dict(
        metrics=result,
        per_pair={k: v.tolist() for k, v in scores.items()},
        predictions=predictions.tolist(),
    )
