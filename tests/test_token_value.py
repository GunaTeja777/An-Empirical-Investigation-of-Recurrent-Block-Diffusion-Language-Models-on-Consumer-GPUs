from collections import Counter
import pytest
import torch
from tokenizers import Tokenizer
from data.tokenize import EOS, FINAL, prompt
from data.synthetic import generate
from data.token_value import partition, balanced
from evaluation.token_value import baselines
from minibasil.config import config
from minibasil.inference.decode import decode
from minibasil.modeling.network import Transformer
from minibasil.runtime import seed_all
from training.token_value import DecimalScore, start_logits

DIGITS = list(range(10, 20))


def peaked(text: str):
    z = torch.full((1, 8, 20), -60.0, dtype=torch.double)
    for j, k in enumerate([FINAL, *[10 + int(c) for c in text], EOS]):
        z[0, j, k] = 60
    return z


def test_places_eos_and_marginalization():
    score = DecimalScore(DIGITS, 3)
    for s in ("0", "7", "10", "19", "100", "108", "981"):
        p, m = score.distribution(peaked(s))
        assert p.argmax().item() == int(s) and float(m) == pytest.approx(0.0)
    assert score.distribution(peaked("01"))[1].item() < -60
    z = peaked("1")
    z[0, 2, 10] = 60  # Equal probability of 1 EOS and 10 EOS.
    z[0, 3, EOS] = 60
    p, m = score.distribution(z)
    assert p[0, 1].item() == pytest.approx(0.5) and p[0, 10].item() == pytest.approx(
        0.5
    )
    assert m.item() == pytest.approx(0.0)
    # A confident prediction incurs the number of integer boundaries crossed.
    assert score(peaked("102"), torch.tensor([12]))[1].item() == pytest.approx(90 / 999)
    assert score(peaked("13"), torch.tensor([12]))[1].item() == pytest.approx(1 / 999)
    with pytest.raises(ValueError):
        score(z, torch.tensor([1000]))


def test_score_gradients():
    z = torch.randn(2, 8, 20, dtype=torch.double, requires_grad=True)
    score = DecimalScore(DIGITS)
    y = torch.tensor([1, 17])
    assert torch.autograd.gradcheck(lambda x: score(x, y)[0], (z,), fast_mode=True)
    g = torch.autograd.grad(score(z, y)[0], z)[0]
    assert (
        g[:, 2, EOS].abs().sum() > 0
        and g[:, 3, EOS].abs().sum() > 0
        and g[:, 0, FINAL].abs().sum() > 0
    )
    assert not g[:, 4:].count_nonzero()
    assert torch.isfinite(score(z * 1000, y)[0])


def test_no_answer_and_native_first_pass(tmp_path):
    generate(tmp_path, 60, 9, 29)
    tok = Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    model = Transformer(config("configs/debug.toml")[0]).eval()
    torch.nn.init.normal_(model.head.weight, std=0.02)
    question = "Compute 8+4."
    captured = []

    def observe(ids, active, latent, remaining, logits, choice):
        captured.append(logits.clone())

    seed_all(200)
    decode(
        model,
        prompt(tok, {"question": question}, 8, False),
        8,
        4,
        commit=2,
        observe=observe,
    )
    seed_all(200)
    logits = start_logits(model, tok, [question])
    torch.testing.assert_close(captured[0], logits)
    score = DecimalScore([tok.token_to_id(str(i)) for i in range(10)])
    # Both labels use the same distribution and full answer block.
    a = score(logits, torch.tensor([1]))
    b = score(logits, torch.tensor([17]))
    assert a[2].item() == b[2].item() and a[1].item() != b[1].item()
    a[0].backward()
    assert (
        model.head.weight.grad.abs().sum() > 0
        and model.embedding.weight.grad.abs().sum() > 0
    )


def test_folds_and_balanced_draws():
    used = set()
    for fold in (73, 120, 355):
        groups = partition(fold)
        assert len({r["id"] for part in groups.values() for r in part}) == 55
        ids = {r["id"] for r in groups["test"]}
        assert not ids & used
        used.update(ids)
        for seed in (211, 431):
            schedule = balanced(groups["train"], seed, 76, 5)
            rows = [r for b in schedule for r in b]
            assert len({r["id"] for r in rows}) == 35
            assert Counter(int(r["answer"]) for r in rows) == {i: 20 for i in range(19)}
        with pytest.raises(ValueError):
            baselines(groups["test"])
