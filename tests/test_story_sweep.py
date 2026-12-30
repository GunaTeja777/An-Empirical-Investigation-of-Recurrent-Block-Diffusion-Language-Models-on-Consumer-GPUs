import torch
import pytest

from data.tokenize import PAD
from experiments.story_sweep import observed_loss
from minibasil.config import config
from minibasil.modeling.network import Transformer
from minibasil.runtime import seed_all
from training.objectives import objective


@pytest.mark.parametrize("family", ["ce", "duo"])
def test_instrumentation_is_inert(family):
    model = Transformer(config("configs/debug.toml")[0])
    ids = torch.randint(10, 4096, (3, 24))
    ids[0, -1] = PAD
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[:, :8] = False
    seed_all(90)
    ref, _ = objective(
        model, ids, valid, 4, 0.9, ignore_pad=True, denoising_loss=family
    )
    grad = torch.autograd.grad(ref.sum() / 47, model.head.weight)[0]
    seed_all(90)
    loss, per, obs, mask = observed_loss(model, ids, valid, family, "fp32")
    assert mask.sum() == 47 and not per[~mask].any()
    assert torch.equal(ref, per)
    assert torch.equal(grad, torch.autograd.grad(loss, model.head.weight)[0])
    assert torch.equal(obs["xt"][:, :8], ids[:, :8])
    assert not obs["sigma"][:, :8].any()
    assert not obs["sigma"].reshape(3, 3, 8).diff(dim=2).any()
    assert not model._forward_pre_hooks


def test_frequency_recovery_and_ranking():
    from evaluation.story_recovery import decision
    from scripts.story_selection import rank

    def trial(hits, lr, nll):
        levels = [
            dict(
                t=t,
                per_story=[[4, hits, 1]] * 8,
                all_nll=nll,
                all_unigram=6.0,
                context_gain=0.1,
            )
            for t in (0.25, 1.0)
        ]
        return dict(lr=lr, decision=decision(levels))

    mode = trial(1, 0.0001, 4.0)
    good = trial(2, 0.0004, 5.0)
    assert not mode["decision"]["meaningful"]
    assert good["decision"]["meaningful"]
    assert good["decision"]["interval"] == [0.25, 0.25]
    assert rank(good) < rank(mode)
    assert rank(good) < rank(trial(2, 0.0008, 5.0))


def test_first_pass_masks_and_interventions():
    from collections import Counter
    from evaluation.story_recovery import probe_level

    model = Transformer(config("configs/debug.toml")[0])
    ids = torch.randint(10, 80, (8, 24))
    # A zero output head always predicts 0 irrespective of context/time.
    p = probe_level(model, ids, Counter({10: 23}), 0.5, "fp32")
    assert p["changed"]["n"] + p["retained"]["n"] == 128
    assert p["changed"]["hits"] == 0
    assert p["changed"]["time_flips"] == p["changed"]["rotation_flips"] == 0
    assert p["context_gain"] == 0


def test_loss_contributions():
    from evaluation.story_recovery import summarize_updates

    rec = dict(
        grad_norm=11.0,
        time_grad_norm=1.0,
        changed=352,
        retained=352,
        changed_loss=1056.0,
        retained_loss=352.0,
        loss=2.0,
    )
    summary = summarize_updates([rec], 10.0)
    assert summary["changed"]["loss_share"] == 0.75 and summary["clipped"] == 1
    with pytest.raises(ValueError):
        summarize_updates([dict(rec, loss=3.0)], 10.0)
