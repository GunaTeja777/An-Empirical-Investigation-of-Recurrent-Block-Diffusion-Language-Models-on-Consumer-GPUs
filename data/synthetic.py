"""Seeded arithmetic with exact independent recomputation and semantic split keys."""

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import sympy as sp

KINDS = (
    "add",
    "subtract",
    "multiply",
    "divide",
    "fraction",
    "equation",
    "sequence",
    "multi",
    "word",
)
SPLITS = ("train", "validation", "test", "ood_range", "ood_template", "ood_composition")


def problem(kind: str, a: int, b: int, c: int, d: int, alternate: bool = False) -> dict:
    A, B, C, D = map(sp.Integer, (a, b, c, d))
    key = (kind, a, b)
    if kind == "add":
        expr = f"{a}+{b}"
        result, check = a + b, A + B
        key = ("add", *sorted((a, b)))
    elif kind == "subtract":
        expr = f"{a}-{b}"
        result, check = a - b, A - B
    elif kind == "multiply":
        expr = f"{a}*{b}"
        result, check = a * b, A * B
        key = (kind, *sorted((a, b)))
    elif kind == "divide":
        expr = f"{a * b}/{b}"
        result, check = a, (A * B) / B
    elif kind == "fraction":
        expr = f"{a}/{b}+{c}/{d}"
        result, check = Fraction(a, b) + Fraction(c, d), A / B + C / D
        key = (kind, *sorted((str(Fraction(a, b)), str(Fraction(c, d)))))
    elif kind == "equation":
        expr = f"{a}*x+{b}={a * c + b}"
        result, check = c, ((A * C + B) - B) / A
        key = (kind, a, b, c)
    elif kind == "sequence":
        expr = ", ".join(str(a + i * b) for i in range(4))
        result, check = a + 4 * b, A + sum([B] * 4)
    elif kind == "multi":
        expr = f"({a}+{b})*{c}-{d}"
        result, check = (a + b) * c - d, A * C + B * C - D
        key = (kind, *sorted((a, b)), c, d)
    elif kind == "word":
        expr = f"{a}*{b}+{c}"
        result, check = a * b + c, A * B + C
        key = (kind, *sorted((a, b)), c)
    elif kind == "composition":
        expr = f"(({a}+{b})*{c}-{d})*{b}+{a}"
        result, check = ((a + b) * c - d) * b + a, A * B * C + B**2 * C - D * B + A
        key = (kind, a, b, c, d)
    else:
        raise ValueError(kind)
    if sp.Rational(str(result)) != check:
        raise ArithmeticError(expr)
    answer = str(result)
    q = f"Compute {expr}." if not alternate else f"What is the value of {expr}?"
    trace = f"{expr}={answer}"
    if kind == "sequence":
        q = (
            "Next in arithmetic sequence: "
            if not alternate
            else "Extend this constant-step list: "
        ) + expr
        trace = f"step={b}; {a + 3 * b}+{b}={answer}"
    elif kind == "equation":
        q = ("Solve for x: " if not alternate else "Find the unknown x in ") + expr
        trace = f"{a}*x={a * c}; x={answer}"
    elif kind == "fraction":
        trace = f"{a * d + b * c}/{b * d}={answer}"
    elif kind in ("word", "multi", "composition"):
        if kind == "word":
            q = (
                f"{a} boxes hold {b} pens each. Add {c} pens. How many pens?"
                if not alternate
                else f"A shop sells {c} singles and {a} packs of {b} stickers. Total stickers sold?"
            )
            trace = f"{a}*{b}={a * b}; {a * b}+{c}={answer}"
        else:
            trace = f"{a}+{b}={a + b}; {a + b}*{c}-{d}={(a + b) * c - d}"
            if kind == "composition":
                trace += f"; {((a + b) * c - d)}*{b}+{a}={answer}"
    return dict(
        id=hashlib.sha256(repr(key).encode()).hexdigest()[:24],
        kind=kind,
        question=q,
        answer=answer,
        trace=trace,
        args=[a, b, c, d],
        alternate=alternate,
    )


def verify(row: dict) -> bool:
    canonical = problem(row["kind"], *row["args"], row["alternate"])
    return all(row[k] == v for k, v in canonical.items())


def read(root: Path, split: str) -> list[dict]:
    if split not in SPLITS:
        raise ValueError(split)
    return [
        json.loads(x)
        for x in (root / f"{split}.jsonl").read_text(encoding="utf8").splitlines()
    ]


def generate(root: Path, train: int = 2000, held: int = 180, seed: int = 17) -> None:
    if min(train, held) < 1:
        raise ValueError("positive split sizes required")
    root.mkdir(exist_ok=True, parents=True)
    ids, questions = set(), set()
    for split in SPLITS:
        rng = random.Random(f"{seed}:{split}")
        lo, hi = (1000, 4999) if split == "ood_range" else (1, 999)
        n = train if split == "train" else held
        with (root / f"{split}.jsonl").open("w", encoding="utf8") as out:
            for i in range(n):
                kind = (
                    "composition"
                    if split == "ood_composition"
                    else KINDS[i % len(KINDS)]
                )
                for _ in range(1000):
                    row = problem(
                        kind,
                        *(rng.randint(lo, hi) for _ in range(4)),
                        alternate=split == "ood_template",
                    )
                    if row["id"] not in ids and row["question"] not in questions:
                        break
                else:
                    raise ValueError("operand space exhausted; expand the generator")
                ids.add(row["id"])
                questions.add(row["question"])
                row.update(split=split, reasoning=bool(rng.getrandbits(1)))
                out.write(json.dumps(row, sort_keys=True) + "\n")
    from data.tokenize import fit

    fit(root)
    files = [root / f"{s}.jsonl" for s in SPLITS] + [root / "tokenizer.json"]
    manifest = dict(
        seed=seed,
        train=train,
        held=held,
        sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
