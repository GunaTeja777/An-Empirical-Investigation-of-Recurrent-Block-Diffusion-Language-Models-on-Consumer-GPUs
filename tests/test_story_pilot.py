from pathlib import Path

import pytest
from data.story_pilot import plan, windows_required
from experiments.story_pilot import batches, plateau
from scripts.baseline_report import read

MILESTONES = [100000, 250000, 500000, 1000000]


def test_balanced_exact_token_boundaries():
    train = [dict(ids=[9] * 96)] * 1024
    sizes = windows_required(MILESTONES)
    extra = [dict(ids=[9] * n) for n in sizes]
    seen = 0
    assert len(sizes) == 9395
    for target, parts in batches(train, extra, MILESTONES):
        for part in parts:
            assert 1 <= len(part) <= 8
            for row in part:
                length = len(row["ids"])
                assert length % 8 == 0 and 16 <= length <= 96
                seen += length
        assert target == seen
    assert seen == 1000000
    with pytest.raises(ValueError):
        plan(96, 104)


def test_stop_only_after_two_flat_intervals():
    a = dict(recovery=0.07, uniform=0.07, nll=6.2, context=0.001, repeat3=0.95)
    assert not plateau([a, a])
    assert plateau([a, a, a])
    assert not plateau([a, a, dict(a, context=0.1)])
    assert not plateau([a, dict(a, nll=5.5), dict(a, nll=5.5)])


def test_unique_windows_if_available():
    root = Path("runs/story-pilot/data")
    if not (root / "extra.json").exists():
        pytest.skip("requires local sample")
    base = Path("runs/stories/data")
    all_rows = [
        r
        for split in ("train", "validation", "calibration", "test")
        for r in read(base / (split + ".json"))
    ]
    extra = read(root / "extra.json")
    assert [len(r["ids"]) for r in extra] == windows_required(MILESTONES)
    all_rows += extra
    assert len({r["id"] for r in all_rows}) == len(all_rows)
    assert len({tuple(r["ids"][:32]) for r in all_rows}) == len(all_rows)
    assert all(not set(r["ids"][8:-1]).intersection({0, 1, 2}) for r in extra)


def test_document_pairing_and_frequency_controls():
    from scripts.story_pilot_report import expanding_unigram, paired

    levels = [dict(t=0.5, per_story=[[2, 1, 1], [2, 1, 0]])]
    same = paired(levels, levels)
    assert same == dict(delta=0, interval=[0, 0])
    with pytest.raises(ValueError):
        paired(levels, [dict(t=0.5, per_story=[[1, 1, 1], [3, 1, 0]])])
    rows = [dict(ids=[1] * 8 + [4] * 8), dict(ids=[1] * 8 + [5] * 16)]
    result = expanding_unigram(rows, rows[:1], [16, 40])
    assert result[16]["accuracy"] == 1 and result[40]["accuracy"] == 0
    assert result[16]["nll"] < result[40]["nll"]


def test_uniform_commit_replay_matches_native():
    import torch
    from data.tokenize import EOS
    from minibasil.config import config
    from minibasil.inference.decode import decode
    from minibasil.modeling.network import Transformer
    from minibasil.runtime import seed_all
    from scripts.story_block_replay import commits

    seed_all(123)
    model = Transformer(config("configs/debug.toml")[0]).eval()
    with torch.no_grad():
        model.head.weight.normal_(std=0.01)
    prefix = list(range(10, 26))
    seed_all(73)
    native, _ = decode(model, prefix, 8, 4, commit=2)
    seed_all(73)
    x = torch.cat((torch.tensor([prefix]), torch.randint(model.cfg.vocab, (1, 8))), 1)
    replay = commits(model, x, "fp32")[-1, 0].tolist()
    if EOS in replay:
        replay = replay[: replay.index(EOS) + 1]
    assert replay == native
