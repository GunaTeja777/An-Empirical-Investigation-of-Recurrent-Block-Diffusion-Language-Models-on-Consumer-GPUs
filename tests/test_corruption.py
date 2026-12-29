import torch
from tokenizers import Tokenizer
from data.synthetic import generate
from experiments.corruption import complete_ce, fixed_examples
from data.tokenize import EOS, FINAL
from evaluation.trajectory import numeric_mass, trace
from minibasil.config import config
from minibasil.modeling.network import Transformer
from minibasil.runtime import seed_all


def test_full_and_trace(tmp_path):
    generate(tmp_path, 60, 9, 29)
    tok = Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    net = Transformer(config("configs/debug.toml")[0])
    torch.nn.init.normal_(net.head.weight, std=0.02)
    rows = fixed_examples()
    seed_all(4)
    loss, z = complete_ce(net, tok, rows, "fp32")
    seed_all(4)
    _, other = complete_ce(net, tok, [dict(r, answer="11") for r in rows], "fp32")
    torch.testing.assert_close(z, other)
    assert torch.isfinite(torch.autograd.grad(loss, net.head.weight)[0]).all()
    frames = trace(net, tok, rows[0], 42, "fp32")
    assert [x["remaining"] for x in frames] == [8, 6, 4, 2]
    committed = {}
    for frame in frames:
        assert all(frame["preview"][i] == v for i, v in committed.items())
        for i in frame["committed_now"]:
            committed[i] = frame["preview"][i]
    assert len(committed) == 8
    assert frames[-1]["gold_mass"] == float(frames[-1]["correct"])


def test_post_commit_mass():
    digits = list(range(10, 20))
    z = torch.zeros(1, 8, 20)
    fixed = torch.tensor([True, True, False, True, True, True, True, True])
    preview = torch.tensor([FINAL, digits[1], EOS, EOS, FINAL, EOS, EOS, EOS])
    # EOS or one of ten digits is valid in slot 2; suffix after EOS is irrelevant.
    mass = numeric_mass(z, fixed, preview, digits, "12")
    torch.testing.assert_close(torch.tensor(mass["valid_mass"]), torch.tensor(11 / 20))
    torch.testing.assert_close(torch.tensor(mass["gold_mass"]), torch.tensor(1 / 20))
    preview[1] = digits[0]
    mass = numeric_mass(z, fixed, preview, digits, "12")
    assert mass["gold_mass"] == 0
    torch.testing.assert_close(torch.tensor(mass["valid_mass"]), torch.tensor(1 / 20))
