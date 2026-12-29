"""Byte-level BPE with unmergeable digits and operators; one document per row."""

from itertools import product
from pathlib import Path
import string
import torch
from tokenizers import Tokenizer, Regex, models, trainers, pre_tokenizers, decoders

from data.synthetic import read

SPECIAL = ["<pad>", "<bos>", "<eos>", "<direct>", "<trace>", "<reply>", "<final>"]
PAD, BOS, EOS, DIRECT, TRACE, REPLY, FINAL = range(len(SPECIAL))


def fit(root: Path) -> None:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r"[^\p{L}]"), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=4096,
        min_frequency=1,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    def corpus():
        for row in read(root, "train"):
            yield row["question"] + " " + row["trace"] + " " + row["answer"]
        # Alphabet coverage, not extra math questions. Tiny corpora otherwise
        # exhaust candidate merges well before 4096.
        yield "× ÷ − ± ≤ ≥ ≠ √ π " * 128
        for letters in product(string.ascii_lowercase, repeat=3):
            yield "".join(letters)

    tok.train_from_iterator(corpus(), trainer)
    if tok.get_vocab_size() != 4096:
        raise RuntimeError("incomplete byte BPE")
    tok.save(str(root / "tokenizer.json"))


def prompt(tok: Tokenizer, row: dict, block: int, reasoning: bool) -> list[int]:
    ids = [BOS, TRACE if reasoning else DIRECT, *tok.encode(row["question"]).ids]
    return ids + [PAD] * ((-len(ids) - 1) % block) + [REPLY]


def encode(tok: Tokenizer, row: dict, block: int, stage: str) -> tuple[list[int], int]:
    reasoning = row["reasoning"] if stage != "short" else True
    ids = prompt(tok, row, block, reasoning)
    start = 0 if stage == "pretrain" else len(ids)
    if reasoning:
        ids += tok.encode(row["trace"]).ids
    ids += [FINAL, *tok.encode(row["answer"]).ids, EOS]
    return ids + [PAD] * (-len(ids) % block), start


def batch(
    rows: list[tuple[list[int], int]], context: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(ids) for ids, _ in rows)
    if n > context:
        raise ValueError(
            f"example length {n} exceeds context {context}; no silent truncation"
        )
    ids = torch.tensor([x + [PAD] * (n - len(x)) for x, _ in rows], device=device)
    mask = torch.tensor(
        [[False] * s + [True] * (len(x) - s) + [False] * (n - len(x)) for x, s in rows],
        device=device,
    )
    return ids, mask
