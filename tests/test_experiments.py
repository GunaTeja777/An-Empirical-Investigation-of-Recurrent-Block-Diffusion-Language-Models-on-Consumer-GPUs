import torch
import pytest
from experiments.posttrain import clipped_gdsd, temporal_loss
from evaluation.report import paired


def test_optional_objectives():
    x = torch.zeros(2, 2, requires_grad=True)
    rewards = torch.tensor([1.0, 0.0])
    loss = clipped_gdsd(x, x.detach(), x.detach(), rewards, torch.tensor([8, 16]))
    loss.backward()
    assert x.grad[0].max() < 0 < x.grad[1].min()
    z = torch.randn(4, 32, requires_grad=True)
    loss = temporal_loss(z, torch.randn_like(z), z.detach())
    loss.backward()
    assert loss > 0 and torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


def test_paired():
    def result(seed, adaptive):
        return dict(
            seed=seed,
            mode="adaptive" if adaptive else "fixed-4",
            split="test",
            binding={},
            rows=[
                dict(
                    id=i, flops=70 if adaptive else 100, seconds=1.0, correct=i % 2 == 0
                )
                for i in range(12)
            ],
        )

    pairs = [(result(i, False), result(i, True)) for i in range(3)]
    summary = paired(pairs, 100)
    assert summary["meets_point_targets"] and not summary["exploratory"]
    assert summary["metrics"]["compute_saved_pct"]["value"] == pytest.approx(30)
    with pytest.raises(ValueError):
        paired(pairs + pairs)
