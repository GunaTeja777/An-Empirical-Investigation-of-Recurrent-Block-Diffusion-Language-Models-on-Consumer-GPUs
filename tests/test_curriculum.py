from collections import Counter
import torch
from tokenizers import Tokenizer
from data.curriculum import generate, LEVELS, PARTS, single
from data.synthetic import generate as synthetic, read, verify
from data.tokenize import encode, batch, PAD
from evaluation.arithmetic import generate as predict, probe
from minibasil.config import config
from minibasil.modeling.network import Transformer
from minibasil.runtime import check_data, seed_all
from training.objectives import objective
from baselines.operand_probe import features, fit
from experiments.arithmetic import reversed_pair
from evaluation.arithmetic import summarize


def test_partitions(tmp_path):
    synthetic(tmp_path / "pilot/data", 60, 9, 29)
    root = tmp_path / "arithmetic"
    generate(root, tmp_path / "pilot", size=16)
    seen = set()
    for level in LEVELS:
        check_data(root / level, *PARTS)
        for part in PARTS:
            for row in read(root / level, part):
                assert verify(row) and row["id"] not in seen
                seen.add(row["id"])
                a, b = row["args"][:2]
                if level == "no_carry":
                    assert a + b < 100 and a % 10 + b % 10 < 10
                if level == "carry":
                    assert a + b >= 100 or a % 10 + b % 10 >= 10
    parts = single(73)
    assert list(map(len, parts.values())) == [35, 10, 10]
    assert set(Counter(sum(pair) for pair in parts["train"])) == set(range(19))
    tok = Tokenizer.from_file(str(root / "single/tokenizer.json"))
    rows = read(root / "single", "validation")
    m, _ = config("configs/debug.toml")
    net = Transformer(m)
    torch.nn.init.normal_(net.head.weight, std=0.02)
    for k in (1, 2, 8):
        assert predict(net, tok, rows[:1], 3, "fp32", commit=k) == predict(
            net, tok, rows[:1], 3, "fp32", commit=k, reference=True
        )
    p = probe(net, tok, rows, "fp32", 0.5)
    assert p["all"]["n"] == 15 == p["changed"]["n"] + p["retained"]["n"]
    x, mask = batch([encode(tok, r, 8, "sft") for r in rows], 256, "cpu")
    for name in ("ce", "duo"):
        seed_all(29)
        loss, _ = objective(net, x, mask, 4, 0.9, ignore_pad=True, denoising_loss=name)
        assert not loss[~mask | (x == PAD)].count_nonzero()
        assert torch.isfinite(torch.autograd.grad(loss.sum(), net.head.weight)[0]).all()

    # Positive control uses only the tokenized prompt, never answer/trace fields.
    train = read(root / "single", "train")
    train += [reversed_pair(r) for r in train]
    x = features(train, tok, None)
    y = torch.tensor([float(r["answer"]) for r in train], dtype=torch.double)
    w, b = fit(x, y)
    val = features([{"question": r["question"]} for r in rows], tok, None)
    assert (val @ w + b).round().tolist() == [int(r["answer"]) for r in rows]


def test_digit_metric_penalizes_extra_and_missing_digits():
    fields = dict(correct=False, complete=False, eos=False, pad_tokens=0)
    result = summarize(
        [
            dict(answer="14", prediction="1", **fields),
            dict(answer="2", prediction="222", **fields),
            dict(answer="8", prediction="", **fields),
        ]
    )
    assert result["digit_accuracy"] == 2 / 6
    assert result["digits"] == {"1": 1, "2": 3}
