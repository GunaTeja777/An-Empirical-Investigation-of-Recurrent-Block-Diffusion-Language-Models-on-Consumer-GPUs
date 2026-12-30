import pytest
import torch

from data.stories import load
from evaluation.context_completion import make_pairs
from evaluation.story_decoding import block, Strategy
from experiments.story_noise import DATA, grid, ROOT
from experiments.story_mismatch import replay
from minibasil.config import config
from minibasil.inference.decode import decode
from minibasil.modeling.network import Transformer
from minibasil.runtime import seed_all
from scripts.baseline_report import read
from scripts.story_context_control import natural


@pytest.fixture
def net():
    seed_all(233)
    model = Transformer(config("configs/debug.toml")[0]).eval()
    with torch.no_grad():
        model.head.weight.normal_(std=0.04)
        model.loophole.weight.fill_(0.3)
    return model


@pytest.mark.parametrize("depth,k", [(1, 2), (2, 2), (3, 2), (4, 2), (4, 4), (4, 8)])
def test_original_schedule_and_depth_reproduce_native(net, depth, k):
    prefix = list(range(10, 34))
    seed_all(77)
    expected, _ = decode(net, prefix, 8, depth, commit=k)
    seed_all(77)
    x = torch.cat([torch.tensor([prefix]), torch.randint(4096, (1, 8))], 1)
    actual = block(
        net, x, Strategy(k=k), 0, "fp32", depth=depth, times=grid(k)["original"]
    )
    assert actual[0, : len(expected)].tolist() == expected


def test_conditioning_changes_only_live_block_and_keeps_noise(net):
    x = torch.randint(4096, (3, 32))
    for name in ("mid", "full", "original"):
        seen = []

        def observe(ids, latent, kw):
            seen.append((ids.clone(), kw["sigma"].clone()))

        seed_all(930)
        times = grid(2)[name]
        block(net, x, Strategy(), 0, "fp32", times=times, before=observe)
        for t, (ids, sigma) in zip(times, seen, strict=True):
            assert not sigma[:, :-8].any()
            assert torch.equal(ids[:, :-8], x[:, :-8])
            torch.testing.assert_close(
                sigma[:, -8:],
                torch.full((3, 8), -torch.log(torch.tensor(0.001 + 0.999 * (1 - t)))),
            )
        assert torch.equal(seen[0][0], x)
    with pytest.raises(ValueError):
        block(net, x, Strategy(), 0, "fp32", times=(1.0,))


def test_intervention_isolated_from_generation(net):
    x = torch.randint(4096, (4, 24))
    y = torch.randint(4096, (4, 8))
    outputs = []
    for gold, repair in [(y, True), ((y + 1) % 4096, True), (y, False)]:
        seed_all(91)
        result = replay(net, x, gold, 2, grid(2)["full"], 3, repair, "fp32")
        outputs.append((result, torch.get_rng_state()))
    for result, rng in outputs[1:]:
        assert torch.equal(rng, outputs[0][1])
        for current, expected in zip(result, outputs[0][0], strict=True):
            for k in ("new", "pred", "confidence", "before"):
                assert torch.equal(current[k], expected[k])


def test_fact_pairs_are_balanced():
    if not (DATA / "manifest.json").exists():
        pytest.skip("requires local story tokenizer")
    tok, _ = load(DATA, ("validation",))
    for pairs in [make_pairs(tok), natural(tok, make_pairs(tok))]:
        assert len(pairs) == 128
        assert (
            len({tuple(row["prefix"]) for p in pairs for row in p["variants"]}) == 256
        )
        for p in pairs:
            a, b = p["variants"]
            assert a["answer"] != b["answer"]
            assert sum(
                x != y for x, y in zip(a["prefix"], b["prefix"], strict=True)
            ) in (1, 2)
            for row in (a, b):
                assert len(row["prefix"]) == 32
                assert tok.encode(" " + row["word"]).ids == [row["answer"]]
                assert row["answer"] in row["prefix"]


def test_calibration_and_rollout_files():
    if not (ROOT / "duo/aliases.json").exists():
        pytest.skip("requires completed local experiment")
    cal = read(ROOT / "calibration.json")
    assert len(cal["tuning"]) == 48
    assert set(cal["evaluation"]).isdisjoint({r["id"] for r in cal["tuning"]})
    for f in ("ce", "duo"):
        aliases = read(ROOT / f / "aliases.json")
        for k in (2, 4, 8):
            fit = cal["fits"][f][str(k)]
            assert fit["nll"][fit["winner"]] == min(fit["nll"].values())
            for name in ("original", "full", "mid", "calibrated"):
                key = f"{name}-{k}"
                row = read(ROOT / f / (aliases.get(key, key) + ".json"))
                assert len(row["panel"]["passes"]) == 8 // k
                assert row["panel"]["selected"]["n"] == 5632
                assert len(row["generation"]["rows"]) == 64
                if name == "calibrated":
                    assert row["times"] == fit["times"]
