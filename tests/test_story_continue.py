from pathlib import Path

import numpy as np
import pytest
import torch

from data.story_pilot import plan
from experiments.story_continue import DATA, SOURCE, ROOT, TARGETS, grams, groups
from experiments.story_progress import compare, records, selected, story_means
from scripts.baseline_report import read


def test_continuation_budget():
    sizes = [n for group in plan(96, 250000) for n in group]
    rows = [dict(ids=list(range(n))) for n in sizes * 2]
    n = 1000000
    for target, batches in groups(rows):
        assert len(batches) == 326
        n += sum(len(x["ids"]) for b in batches for x in b)
        assert n == target
    assert n == TARGETS[-1] == 1500000
    with pytest.raises(ValueError):
        list(groups(rows[:-1]))


def test_fresh_story_exclusion():
    path = ROOT / "data/windows.json"
    if not path.is_file():
        pytest.skip("requires local continuation")
    held = [
        r
        for key in ("validation", "calibration", "test")
        for r in read(DATA / f"{key}.json")
    ]
    prior = read(SOURCE / "data/extra.json") + read(DATA / "train.json") + held
    new = read(path)
    all_rows = prior + new
    assert len({r["id"] for r in all_rows}) == len(all_rows)
    assert len(new) == 5210
    reserved = {g for r in held for g in grams(r["ids"], 16)}
    fresh = set()
    for r in new:
        ids = r["ids"]
        assert grams(ids, 16).isdisjoint(reserved)
        spans = grams(ids, 32)
        assert fresh.isdisjoint(spans)
        fresh.update(spans)
    assert all(grams(r["ids"], 32).isdisjoint(fresh) for r in prior)


def test_paired_recovery_and_ece_reduction():
    # Prefix-major replay: keep all eleven starts from each story together.
    x = torch.arange(64).repeat(11).view(-1, 1).expand(-1, 8)
    assert story_means(x) == list(range(64))
    frames = []
    for i in range(4):
        new = torch.zeros_like(x, dtype=torch.bool)
        new[:, 2 * i : 2 * i + 2] = True
        frames.append(
            dict(
                new=new,
                hit=new,
                proposal=new,
                confidence=torch.full_like(x, 0.8, dtype=torch.float32),
                entropy=x.float(),
                nll=new.float(),
            )
        )
    assert selected(frames, "nll").eq(1).all()
    rec = records(frames, None)
    assert np.mean(rec["scores"]["raw"]) == 1
    assert compare(rec, rec)["ece"]["interval"] == [0.0, 0.0]
    perfect = dict(rec, bins=np.zeros((20, 64)))
    assert compare(rec, perfect)["ece"]["delta"] == pytest.approx(0.2)


def test_grams_include_partial_rows_and_shifted_matches():
    ids = list(range(96))
    assert len(grams(ids, 32)) == 65
    assert grams(ids[4:20], 16) <= grams(ids, 16)
    assert not grams(ids[:16], 32)


def test_saved_optimizer_continuity_when_available():
    for family in ("ce", "duo"):
        for slots, step in [(1250000, 1631), (1500000, 1957)]:
            file = Path(ROOT) / family / f"tokens-{slots}.pt"
            if not file.exists():
                pytest.skip("requires completed continuation")
            state = torch.load(file, map_location="cpu", weights_only=True)
            assert state["step"] == step
            assert state["tokens"] == slots
            assert state["family"] == family
            moments = state["optimizer"]["state"].values()
            assert len(moments) == 73
            assert all(
                int(x["step"]) == step
                and torch.isfinite(x["exp_avg_sq"]).all()
                and torch.isfinite(x["exp_avg"]).all()
                for x in moments
            )


def test_saved_panel_pairing_if_available():
    import json

    for f in ("ce", "duo"):
        for slots in (1000000, *TARGETS):
            file = ROOT / f / f"decoding-{slots}.json"
            if not file.exists():
                pytest.skip("requires saved replays")
            report = json.loads(file.read_text(encoding="utf8"))
            if slots == 1000000:
                baseline = report
            assert report["validation_ids"] == baseline["validation_ids"]
            assert len(set(report["validation_ids"])) == 64
            for key, arm in report["arms"].items():
                assert arm["first"] == report["arms"]["reference"]["first"]
                assert arm["selected"]["n"] == 5632
                assert len(report["continuations"][key]["rows"]) == 64
                if slots != 1000000:
                    delta = report["vs_1m"]["arms"][key]
                    for name, field in (("nll", "nll"), ("ece", "ece")):
                        expected = (
                            arm["selected"][field]
                            - baseline["arms"][key]["selected"][field]
                        )
                        assert delta[name]["delta"] == pytest.approx(expected, abs=2e-6)
                    assert delta["final"]["delta"] == pytest.approx(
                        arm["final"] - baseline["arms"][key]["final"], abs=1e-7
                    )
