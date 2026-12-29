import torch
from tokenizers import Tokenizer
from data.synthetic import generate
from experiments.corruption import complete_ce, fixed_examples
from evaluation.trajectory import trace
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
