import importlib.util
import os
from pathlib import Path

import pytest
import torch

from baselines.factory import control
from minibasil.config import Model, config
from minibasil.diffusion.duo import block_mask, corrupt, duo, schedule
from minibasil.modeling.network import Transformer
from minibasil.inference.policy import Policy
from training.objectives import objective

torch.set_num_threads(2)


def tiny():
    return config("configs/debug.toml")[0]


def live_model():
    m = Transformer(tiny())
    # AdaLN-zero and a zero head would make leakage tests vacuous.
    with torch.no_grad():
        for p in m.parameters():
            if not p.count_nonzero():
                p.normal_(0, 0.1)
    return m


def test_parameters():
    cfg = Model()
    assert cfg.parameters() == 14_896_768
    assert sum(p.numel() for p in Transformer(cfg).parameters()) == cfg.parameters()
    for family in ("ar", "loop-ar", "diffusion"):
        assert abs(control(cfg, family).parameters() - cfg.parameters()) < 2400


def test_mask():
    mask = block_mask(16, 8)
    assert mask[0].nonzero().flatten().tolist() == list(range(8))
    assert mask[16].nonzero().flatten().tolist() == list(range(16, 24))
    assert mask[24].nonzero().flatten().tolist() == [*range(8), *range(24, 32)]


def test_leakage_and_feedback():
    m = live_model()
    x = torch.randint(100, (1, 48))

    def run(x, latent=None):
        torch.manual_seed(8)
        return m(
            x,
            loops=2,
            positions=torch.arange(24).repeat(2),
            mask=block_mask(24, 8),
            sigma=torch.zeros_like(x),
            tail=24,
            latent=latent,
        )

    y = run(x)
    other = x.clone()
    other[:, 8:24] += 1
    other[:, 40:] += 1
    torch.testing.assert_close(run(other).logits[:, :16], y.logits[:, :16])
    assert not torch.equal(run(other).logits[:, 16:], y.logits[:, 16:])
    assert y.logits.shape == (1, 24, 4096)
    torch.testing.assert_close(run(x, torch.zeros_like(y.latent)).logits, y.logits)
    change = run(x, y.latent)
    assert not torch.equal(change.logits, y.logits)
    assert (
        torch.autograd.grad(change.logits.sum(), y.latent, allow_unused=True)[0] is None
    )
    ar = Transformer(control(tiny(), "ar"))
    torch.testing.assert_close(
        ar(x, loops=1, tail=48).logits[:, :8], ar(other, loops=1, tail=48).logits[:, :8]
    )


def test_shared_and_probes():
    m = live_model()
    calls = []
    m.core[0].register_forward_hook(lambda *args: calls.append(1))
    x = torch.randint(10, (1, 8))

    def run(policy=None, loops=4):
        torch.manual_seed(3)
        return m(
            x,
            loops=loops,
            mask=block_mask(4, 4),
            sigma=torch.ones_like(x),
            tail=4,
            policy=policy,
            active=torch.ones(1, 4, dtype=torch.bool),
        )

    full = run()
    assert len(calls) == 4 and full.reads == 1
    slow = run(Policy("entropy", 2.0))
    assert slow.reads == 4
    torch.testing.assert_close(slow.logits, full.logits)
    for metric, step in [("stability", 2), ("probability", 1), ("entropy", 1)]:
        out = run(Policy(metric, -1.0))
        assert out.loops == step
        torch.testing.assert_close(out.logits, run(loops=step).logits)


def test_schedule_corruption():
    a, da = schedule(torch.tensor([0.0, 0.5, 1.0]))
    torch.testing.assert_close(a, torch.tensor([1.0, 0.5005, 0.001]))
    assert torch.allclose(da, torch.full_like(da, -0.999))
    torch.manual_seed(42)
    x = torch.zeros(40000, dtype=torch.long)
    assert torch.equal(corrupt(x, a[0], 4), x)
    assert abs((corrupt(x, a[1], 4) == 0).float().mean() - 0.625) < 0.01


def test_gradient():
    z = torch.randn(4, 7, dtype=torch.double, requires_grad=True)
    x = torch.arange(4)
    y = torch.tensor([0, 2, 1, 3])
    a, da = schedule(torch.tensor([0.001, 0.33, 0.94, 0.0], dtype=torch.double))

    def f(logits):
        return duo(logits, x, y, a, da, a < 1)

    assert torch.autograd.gradcheck(f, (z,))
    loss = f(z * 1000)
    assert torch.isfinite(loss).all() and loss[-1] == 0
    assert torch.isfinite(torch.autograd.grad(loss.sum(), z)[0]).all()


def test_official_reference():
    src = Path(os.getenv("BASIL_ROOT", "tmp/basil")) / "src/rl/duo_loss.py"
    if not src.exists():
        pytest.skip("set BASIL_ROOT to pinned official checkout")
    spec = importlib.util.spec_from_file_location("upstream", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(10)
    z = torch.randn(2, 8, 4096, requires_grad=True)
    a, da = schedule(torch.linspace(0.02, 1, 16).view(2, 8))
    x = torch.arange(16).view(2, 8)
    args = (z, x, x + x % 2, a, da, a < 1)
    ours = duo(*args)
    ref = mod.pytorch_duo_loss(*args)
    torch.testing.assert_close(ours, ref, rtol=2e-4, atol=3e-4)
    torch.testing.assert_close(
        torch.autograd.grad(ours.sum(), z)[0],
        torch.autograd.grad(ref.sum(), z)[0],
        rtol=3e-4,
        atol=3e-5,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("family", ["mini", "ar", "loop-ar", "diffusion"])
def test_training(device, family):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    m = Transformer(control(tiny(), family), True).to(device)
    ids = torch.randint(100, (2, 16), device=device)
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        loss, cost = objective(m, ids, ids > 0, m.cfg.depth, 0.9, 0.2)
    assert cost > 0
    loss.mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()
    )
