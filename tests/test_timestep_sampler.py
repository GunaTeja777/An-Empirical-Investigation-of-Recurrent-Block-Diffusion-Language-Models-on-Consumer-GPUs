from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from minibasil.config import config
from minibasil.diffusion.duo import EPS, sample_block_times
from minibasil.modeling.network import Transformer
from minibasil.runtime import seed_all
from scripts.story_audit import upstream
from training.objectives import objective


@pytest.mark.parametrize("sampler", ["independent", "stratified"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_official_microbatch_stream(sampler, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    repo = Path("tmp/basil")
    if not repo.exists():
        pytest.skip("requires pinned Basil checkout")
    ref = upstream(repo)
    obj = SimpleNamespace(
        model_args=SimpleNamespace(
            antithetic_sampling=sampler == "stratified", sampling_eps=EPS
        )
    )
    shapes = [(8, 12), (8, 12), (3, 2), (1, 1)]
    seed_all(819)
    expected = [ref._sample_block_t(obj, b, n, device) for b, n in shapes]
    seed_all(819)
    actual = [sample_block_times(b, n, device, sampler) for b, n in shapes]
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)
        assert (a >= EPS).all() and (a <= 1).all()
    assert not torch.equal(actual[0], actual[1])


def test_default_and_invalid():
    seed_all(99)
    t = sample_block_times(4, 3, "cpu")
    seed_all(99)
    assert torch.equal(t, EPS + (1 - EPS) * torch.rand(4, 3))
    with pytest.raises(ValueError):
        sample_block_times(2, 4, "cpu", "unknown")


def test_accumulation_stratifies_each_draw_and_weights_valid_tokens(monkeypatch):
    import training.objectives as objectives

    draws = []

    def sample(*args):
        t = sample_block_times(*args)
        draws.append(t.clone())
        return t

    monkeypatch.setattr(objectives, "sample_block_times", sample)
    model = Transformer(config("configs/debug.toml")[0])
    ids = torch.randint(7, 4096, (5, 24))
    parts = [ids[:3], ids[3:]]

    def loss(part):
        mask = torch.ones_like(part, dtype=torch.bool)
        mask[:, :8] = False
        return objective(model, part, mask, 4, 0.9, timestep_sampler="stratified")[
            0
        ].sum()

    seed_all(313)
    for part in parts:
        (loss(part) / 80).backward()
    actual = model.head.weight.grad.clone()
    assert len(draws) == 2
    for d, n in zip(draws, (9, 6), strict=True):
        assert torch.equal(
            (((d.flatten() - EPS) / (1 - EPS)) * n).long().sort().values,
            torch.arange(n),
        )
    seed_all(313)
    expected = torch.autograd.grad(sum(loss(p) for p in parts) / 80, model.head.weight)[
        0
    ]
    torch.testing.assert_close(actual, expected)
    assert actual.norm() > 0


def test_stratified_duo_end_to_end():
    """Compare the actual two-pass training path with the pinned PyTorch oracle."""
    repo = Path("tmp/basil")
    if not repo.exists():
        pytest.skip("requires pinned Basil checkout")
    ref = upstream(repo)
    model = Transformer(config("configs/debug.toml")[0])
    args = SimpleNamespace(
        noise=ref.LogLinear(EPS),
        model_args=SimpleNamespace(
            block_size=8,
            vocab_size=model.cfg.vocab,
            antithetic_sampling=True,
            sampling_eps=EPS,
        ),
    )
    ids = torch.randint(7, model.cfg.vocab, (3, 24))
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[:, :8] = False
    valid[-1, -8:] = False
    seed_all(291)
    times = ref._sample_block_t(args, 3, 3, "cpu")
    a, da, _ = ref._block_and_position_alpha(args, times, 24)
    a[~valid] = 1
    noisy = ref._q_xt(args, ids, a)
    captured = []

    def observe(module, inputs, kwargs, output):
        captured.append((inputs[0][:, 24:], kwargs["sigma"][:, 24:], output))

    handle = model.register_forward_hook(observe, with_kwargs=True)
    seed_all(291)
    try:
        actual, _ = objective(model, ids, valid, 4, 0.9, timestep_sampler="stratified")
    finally:
        handle.remove()
    assert len(captured) == 2
    for x, sigma, _ in captured:
        assert torch.equal(noisy, x)
        torch.testing.assert_close(sigma, -a.log())
    assert not actual[~valid].any()
    logits = captured[-1][2].logits
    oracle = ref.pytorch_duo_loss(
        logits[valid], noisy[valid], ids[valid], a[valid], da[valid], valid[valid]
    )
    weights = ref.token_weights(valid, torch.zeros_like(ids), "token")
    loss = actual.sum() / valid.sum()
    expected = (oracle * weights[valid]).sum()
    torch.testing.assert_close(loss, expected, atol=5e-5, rtol=3e-4)
    torch.testing.assert_close(
        torch.autograd.grad(loss, logits, retain_graph=True)[0],
        torch.autograd.grad(expected, logits)[0],
        atol=2e-6,
        rtol=5e-4,
    )
