"""End-to-end checks; scripted rewards here exercise update code, not accuracy."""

from copy import deepcopy
from dataclasses import replace
import pytest
import torch
from tokenizers import Tokenizer

from baselines.factory import control
from data.synthetic import generate, read
from experiments import posttrain
from minibasil.config import config
from minibasil.inference.decode import decode
from minibasil.modeling.network import Transformer
from minibasil.runtime import seed_all
from training.train import train, load_model


def test_reward_gated_update_paths(monkeypatch, tmp_path):
    generate(tmp_path, 9, 2)
    row = read(tmp_path, "train")[0]
    tok = Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    model = Transformer(config("configs/debug.toml")[0])
    anchor = deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    outcomes = iter([True, False, True])
    monkeypatch.setattr(posttrain, "grade", lambda *args: {"correct": next(outcomes)})
    assert posttrain.rl_step(model, anchor, opt, tok, row, 8, 3, group=2) == 4
    assert not torch.equal(model.head.weight, anchor.head.weight)
    assert posttrain.tsd_step(model, anchor, opt, tok, row, 8, 4) == 1
    assert all(torch.isfinite(p).all() for p in model.parameters())


@pytest.mark.parametrize("family", ["ar", "loop-ar", "diffusion"])
def test_controls(tmp_path, family):
    m, c = config("configs/debug.toml")
    generate(tmp_path, 18, 4)
    net = control(m, family, "compute")
    result = train(net, replace(c, flops=1), tmp_path, tmp_path / "run", "cpu")
    assert result["step"] == 1
    model, _ = load_model(tmp_path / "run/last.pt", "cpu")
    generated, stats = decode(model, [1] * 8, 8, net.depth)
    assert generated and stats["layers"] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_replay():
    seed_all(55)
    model = Transformer(config("configs/debug.toml")[0]).cuda()
    seed_all(33)
    first = decode(model, [2] * 8, 8, 4, "fp16")
    seed_all(33)
    second = decode(model, [2] * 8, 8, 4, "fp16")
    assert first[0] == second[0] and first[1]["flops"] == second[1]["flops"]
