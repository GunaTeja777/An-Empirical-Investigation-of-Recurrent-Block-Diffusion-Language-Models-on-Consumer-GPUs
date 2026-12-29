"""Fixed-depth direct-answer probes. No vocabulary restriction or forced stopping."""

from collections import Counter
from pathlib import Path
import torch
from tokenizers import Tokenizer

from data.synthetic import read
from data.tokenize import encode, prompt, EOS, FINAL, PAD
from evaluation.benchmark import grade
from minibasil.diffusion.duo import corrupt, schedule
from minibasil.inference.decode import live_inputs, decode
from minibasil.runtime import amp, seed_all, save_json, check_data


def summarize(rows: list[dict]) -> dict:
    counts = Counter(c for r in rows for c in r["prediction"] if c.isdigit())
    return dict(
        n=len(rows),
        exact=sum(r["correct"] for r in rows) / len(rows),
        digit_accuracy=sum(
            sum(a == b for a, b in zip(r["answer"], r["prediction"])) for r in rows
        )
        / sum(max(len(r["answer"]), len(r["prediction"])) for r in rows),
        eos=sum(r["eos"] for r in rows) / len(rows),
        complete=sum(r["complete"] for r in rows) / len(rows),
        digits=dict(counts),
        pad_tokens=sum(r["pad_tokens"] for r in rows),
        rows=rows,
    )


def result(tok: Tokenizer, r: dict, ids: list[int]) -> dict:
    if EOS in ids:
        ids = ids[: ids.index(EOS) + 1]
    return dict(
        id=r["id"],
        question=r["question"],
        answer=r["answer"],
        eos=EOS in ids,
        pad_tokens=ids.count(PAD),
        **grade(tok, ids, r["answer"], False),
    )


@torch.no_grad()
def generate(
    model, tok, rows, seed: int, mode: str, *, reference: bool = False, commit: int = 2
) -> dict:
    """Vectorize the reference decoder for one block with equally long prompts."""
    model.eval()
    m = model.cfg
    device = next(model.parameters()).device.type
    prefixes = [prompt(tok, r, m.block, False) for r in rows]
    seed_all(seed)
    if reference:
        return summarize(
            [
                result(
                    tok, r, decode(model, p, m.block, m.depth, mode, commit=commit)[0]
                )
                for r, p in zip(rows, prefixes)
            ]
        )
    x = torch.tensor(prefixes, device=device)
    n = x.shape[1]
    b = m.block
    with amp(device, mode):
        if m.diffusion:
            x = torch.cat([x, torch.randint(m.vocab, (len(rows), b), device=device)], 1)
            active = torch.ones_like(x[:, -b:], dtype=torch.bool)
            latent = None
            for remaining in range(b, 0, -commit):
                out = model(
                    x, loops=m.depth, latent=latent, **live_inputs(x, b, remaining)
                )
                latent = out.latent
                conf, word = out.logits.float().softmax(-1).max(-1)
                idx = (
                    conf.masked_fill(~active, -1)
                    .topk(min(remaining, commit), dim=1)
                    .indices
                )
                x[:, -b:].scatter_(1, idx, word.gather(1, idx))
                active.scatter_(1, idx, False)
        else:
            for _ in range(b):
                x = torch.cat([x, model(x, loops=1).logits.argmax(-1)], 1)
    return summarize([result(tok, r, ids) for r, ids in zip(rows, x[:, n:].tolist())])


@torch.no_grad()
def probe(
    model, tok, rows, mode: str, t: float, seed: int = 808, shuffle: bool = False
) -> dict:
    """One pass on a known noisy first block; quantify actual changed vs copied digits."""
    model.eval()
    seed_all(seed)
    m = model.cfg
    device = next(model.parameters()).device.type
    pairs = [encode(tok, dict(r, reasoning=False), m.block, "sft") for r in rows]
    prefix = torch.tensor([x[:s] for x, s in pairs], device=device)
    gold = torch.tensor([x[s : s + m.block] for x, s in pairs], device=device)
    a, _ = schedule(torch.full_like(gold, t, dtype=torch.float32))
    noise = corrupt(gold, a, m.vocab) if t < 1 else torch.randint_like(gold, m.vocab)
    x = torch.cat([prefix.roll(1, 0) if shuffle else prefix, noise], 1)
    kw = live_inputs(x, m.block, m.block)
    kw["sigma"][:, -m.block :] = -a.log()
    with amp(device, mode):
        logits = model(x, loops=m.depth, **kw).logits.float()
    pred = logits.argmax(-1)
    digits = torch.tensor([tok.token_to_id(str(i)) for i in range(10)], device=device)
    mask = torch.isin(gold, digits)
    stats = {}
    for key, region in [
        ("all", mask),
        ("changed", mask & (noise != gold)),
        ("retained", mask & (noise == gold)),
    ]:
        stats[key] = dict(
            n=int(region.sum()), hits=int(((pred == gold) & region).sum())
        )
    stats["p_one_sum"] = float(logits.softmax(-1)[..., digits[1]][mask].sum())
    stats["ones"] = int(((pred == digits[1]) & mask).sum())
    stats["gold_ones"] = int(((gold == digits[1]) & mask).sum())
    stats["answers"] = [result(tok, r, ids) for r, ids in zip(rows, pred.tolist())]
    stats["digit_ids"] = pred[mask].tolist()
    return stats


def audit(pilot: Path, model, tok: Tokenizer, out: Path, mode: str):
    data = pilot / "data"
    check_data(data, "train", "validation")
    train = read(data, "train")
    validation = read(data, "validation")
    assert tok.get_vocab_size() == 4096
    digits = [tok.token_to_id(str(i)) for i in range(10)]
    assert tok.encode("0123456789").ids == digits and len(set(digits)) == 10
    for row in train:
        x, s = encode(tok, row, 8, "sft")
        assert s % 8 == 0 and x[:s] == prompt(tok, row, 8, row["reasoning"])
        assert x.count(EOS) == x.count(FINAL) == 1 and x.index(FINAL) >= s
        assert tok.decode(x[x.index(FINAL) + 1 : x.index(EOS)]) == row["answer"]
        assert not any(x[x.index(EOS) + 1 :])
    distribution = dict(
        kinds=Counter(r["kind"] for r in train),
        traces=sum(r["reasoning"] for r in train),
        single=sum(r["kind"] == "add" and max(r["args"][:2]) < 10 for r in train),
        digit_ids=digits,
        answers=Counter(c for r in train for c in r["answer"] if c.isdigit()),
        first=Counter(r["answer"][0] for r in train),
    )
    # Restrict to one-block direct replies. Permute operands within task and prefix length.
    groups = {}
    for row in validation:
        if len(row["answer"]) <= 6:
            groups.setdefault(
                (row["kind"], len(prompt(tok, row, 8, False))), []
            ).append(row)
    groups = [g for g in groups.values() if len(g) > 1]
    stats = {}
    original = []
    for t, shuffled in [(0.5, False), (0.9, False), (1.0, False), (1.0, True)]:
        probes = [
            probe(model, tok, g, mode, t, 808 + i, shuffled)
            for i, g in enumerate(groups)
        ]
        key = f"{t}-{shuffled}"
        stats[key] = dict(
            n=sum(len(g) for g in groups),
            exact=sum(r["correct"] for p in probes for r in p["answers"]),
            **{
                k: sum(p[k] for p in probes) for k in ("ones", "gold_ones", "p_one_sum")
            },
            **{
                k: dict(
                    n=sum(p[k]["n"] for p in probes),
                    hits=sum(p[k]["hits"] for p in probes),
                )
                for k in ("all", "changed", "retained")
            },
        )
        if shuffled:
            stats[key]["same_argmax"] = sum(
                a == b
                for a, b in zip(original, [i for p in probes for i in p["digit_ids"]])
            )
        else:
            original = [i for p in probes for i in p["digit_ids"]]
    free = [
        r
        for i, g in enumerate(groups)
        for r in generate(model, tok, g, 808 + i, mode)["rows"]
    ]
    save_json(out, dict(distribution=distribution, probes=stats, free=summarize(free)))
    print("audit", stats, flush=True)
