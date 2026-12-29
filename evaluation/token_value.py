"""Unconstrained native decoding, common-noise interventions and prompt-blind controls."""

from collections import Counter
from statistics import mean
from tokenizers import Tokenizer

from data.tokenize import EOS, FINAL, prompt
from evaluation.arithmetic import result, summarize, generate
from evaluation.numerical import neighbor, interval
from minibasil.inference.decode import decode
from minibasil.runtime import seed_all


def baselines(train: list[dict]) -> dict[str, str]:
    """Use unique training questions; length and position modes do not see test labels."""
    if any(r["split"] != "train" for r in train):
        raise ValueError("baselines fit on train only")

    def mode(values):
        counts = Counter(values)
        return min(counts, key=lambda v: (-counts[v], int(v)))

    answers = [r["answer"] for r in train]
    length = mode(map(len, answers))
    common = [a for a in answers if len(a) == length]
    positional = "".join(mode(a[i] for a in common) for i in range(length))
    marginal = mode("".join(answers))
    return {
        "constant10": "10",
        "modal_sum": mode(answers),
        "positional": positional,
        "digit_frequency": marginal * length,
    }


def assess(
    tok: Tokenizer, rows: list[dict], model=None, answer: str | None = None
) -> dict:
    if (model is None) == (answer is None):
        raise ValueError("supply a model or one fixed answer")

    def infer(r, noise):
        if model is not None:
            seed_all(noise)
            ids, _ = decode(model, prompt(tok, r, 8, False), 8, 4, "bf16", commit=2)
        else:
            ids = [FINAL, *tok.encode(answer).ids, EOS]
        return result(tok, r, ids)

    base = []
    edits = []
    for i, r in enumerate(rows):
        noise = 47000 + i
        original = infer(r, noise)
        base.append(original)
        for axis in range(2):
            other = infer(neighbor(r, axis, i), noise)
            expected = int(other["answer"]) - int(original["answer"])
            ok = all(
                p["complete"] and p["prediction"].isdigit() for p in (original, other)
            )
            delta = (
                int(other["prediction"]) - int(original["prediction"]) if ok else None
            )
            edits.append(
                dict(
                    id=r["id"],
                    axis=axis,
                    other=other,
                    expected=expected,
                    delta=delta,
                    changed=original["output"] != other["output"],
                    responsive=delta == expected,
                )
            )
    return dict(
        **summarize(base),
        edits=edits,
        changed=mean(x["changed"] for x in edits),
        responsive=mean(x["responsive"] for x in edits),
        ci95=interval(sum(r["correct"] for r in base), len(base)),
    )


def score_model(model, tok, groups):
    return dict(
        train=generate(model, tok, groups["train"], 6300, "bf16"),
        validation=generate(model, tok, groups["validation"], 6400, "bf16"),
        test=assess(tok, groups["test"], model=model),
    )
