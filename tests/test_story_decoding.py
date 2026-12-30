import pytest
import torch

from data.tokenize import EOS
from evaluation.commit_metrics import metrics
from evaluation.story_decoding import ARMS, block, trace, interventions, visible_hits
from minibasil.config import config
from minibasil.inference.decode import decode
from minibasil.modeling.network import Transformer
from minibasil.runtime import seed_all


@pytest.fixture
def model():
    seed_all(101)
    m = Transformer(config("configs/debug.toml")[0]).eval()
    with torch.no_grad():
        m.head.weight.normal_(std=0.03)
        m.loophole.weight.fill_(0.1)
    return m


@pytest.mark.parametrize("key", ["reference", "one", "four", "all"])
def test_confidence_matches_stock(model, key):
    prefix = list(range(10, 26))
    seed_all(421)
    ids, stats = decode(model, prefix, 8, 4, commit=ARMS[key].k)
    seed_all(421)
    x = torch.cat([torch.tensor([prefix]), torch.randint(4096, (1, 8))], 1)
    out = block(model, x, ARMS[key], 4, "fp32")[0].tolist()
    if EOS in out:
        out = out[: out.index(EOS) + 1]
    assert ids == out
    assert stats["passes"] == 8 // ARMS[key].k


@pytest.mark.parametrize("key", list(ARMS))
def test_order_and_label_isolation(model, key):
    x = torch.randint(4096, (2, 16))
    original = x.clone()
    gold = torch.randint_like(x[:, -8:], 4096)
    seed_all(22)
    frames, answer = trace(model, x, gold, ARMS[key], 33, "fp32")
    seed_all(22)
    other, output = trace(model, x, (gold + 1) % 4096, ARMS[key], 33, "fp32")
    assert torch.equal(answer, output) and torch.equal(x, original)
    assert torch.stack([r["new"] for r in frames]).sum(0).eq(1).all()
    for j, (f, g) in enumerate(zip(frames, other, strict=True)):
        assert torch.equal(f["new"], g["new"])
        assert f["new"].sum(1).eq(ARMS[key].k).all()
        if key == "ltr":
            assert f["new"][:, 2 * j : 2 * j + 2].all()
        if key != "revise":
            assert torch.equal(answer[f["new"]], f["pred"][f["new"]])
    if key == "revise":
        assert torch.equal(answer, frames[-1]["pred"])


def test_repair_counterfactual_reuses_inputs_and_rng(model):
    x = torch.randint(4096, (3, 16))
    gold = x[:, -8:].clone()
    seed_all(49)
    frames, _ = trace(model, x, gold, ARMS["reference"], 9, "fp32")
    end = torch.get_rng_state()
    seed_all(49)
    probes = interventions(model, x, gold, frames, "fp32")
    assert torch.equal(torch.get_rng_state(), end)
    assert torch.equal(probes[0]["oracle"]["pred"], frames[0]["pred"])
    for p in probes[1:]:
        # With gold equal to initial noise, fixing all writes restores the inputs.
        assert torch.equal(p["no_writes"]["nll"], p["repair_all"]["nll"])
    assert torch.equal(probes[1]["oracle"]["nll"], probes[1]["repair_last"]["nll"])


def test_calibration_bins_and_eos():
    hit = torch.tensor([True, False, True])
    conf = torch.tensor([0.8, 0.8, 1.0])
    data = dict(hit=hit, confidence=conf, entropy=conf, nll=conf)
    result = metrics(data, torch.ones_like(hit))
    assert result["ece"] == pytest.approx(0.2)
    assert result["top1_brier"] == pytest.approx(0.68 / 3)
    assert metrics(data, torch.zeros_like(hit)) is None
    ids = torch.tensor([[10, EOS, 11, EOS]])
    assert visible_hits(ids, ids).tolist() == [[True, True, False, False]]


def test_factorial_interactions_are_shared_and_add_up():
    from scripts.story_attribution import decompose

    # A write × time interaction contributes equally to those two factors.
    values = {
        b: torch.tensor([float(5 + (b & 1) + 6 * ((b & 3) == 3))]) for b in range(8)
    }
    effects = decompose(values)
    torch.testing.assert_close(effects["writes"], torch.tensor([4.0]))
    torch.testing.assert_close(effects["time"], torch.tensor([3.0]))
    torch.testing.assert_close(effects["feedback"], torch.tensor([0.0]))
    torch.testing.assert_close(sum(effects.values()), values[7] - values[0])
