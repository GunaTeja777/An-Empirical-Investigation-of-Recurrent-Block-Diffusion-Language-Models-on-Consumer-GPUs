"""Small synthetic tests plus non-destructive checks of any local scaling results."""

from copy import deepcopy

import pytest

from experiments.story_scale import (
    ARMS,
    ROOT,
    START,
    STEP,
    decision,
    minibatches,
    schedule,
)
from scripts.baseline_report import read


@pytest.mark.parametrize(
    "key,change,stop",
    [
        ("nll", -0.049, True),
        ("nll", -0.05, False),
        ("final", 0.005, False),
        ("final", 0.0049, True),
        ("forced", 0.02, False),
        ("both", 0.01, False),
        ("both", 0.009, True),
        ("nll", 0.1, True),
        ("recovery", 0.2, True),
    ],
)
def test_ce_gate(key, change, stop):
    a = {
        arm: dict(
            metrics=dict(nll=6.0, final=0.08, recovery=0.2),
            facts=dict(both=0.0, forced=0.5),
        )
        for arm in ARMS
    }
    b = deepcopy(a)
    b["generated"]["facts" if key in ("both", "forced") else "metrics"][key] += change
    assert decision(a, b)["stop"] is stop
    assert decision(a, a)["stop"]


def test_segment_schedule():
    rows = [dict(ids=range(n)) for _ in range(2) for group in schedule() for n in group]
    batches = list(minibatches(rows, 1))
    assert batches[0][0] is rows[len(rows) // 2]
    assert sum(len(row["ids"]) for batch in batches for row in batch) == STEP
    assert len(batches) == 326
    with pytest.raises(ValueError):
        list(minibatches(rows[:-1], 1))


def test_frontier_requires_competitive_fixed_depths():
    from scripts.story_scale_report import frontier

    points = {
        "fixed-1": (14, 5),
        "fixed-2": (19, 8),
        "fixed-3": (24, 9),
        "fixed-4": (28, 8),
        "adaptive": (22, 7.5),
    }
    assert frontier(points) == ["fixed-1", "fixed-2", "fixed-3"]
    points["adaptive"] = (19, 9)
    assert frontier(points) == ["fixed-1", "adaptive"]


def test_generation_gate_cannot_pass_on_reference_agreement_alone():
    from scripts.story_scale_report import screen

    row = dict(
        metrics=dict(final=0.15, repeat3=0.02),
        confirm=dict(final=0.11),
        facts=dict(free=0.12, both=0, forced=0.50),
    )
    assert not all(screen(row).values())
    row["facts"].update(both=0.08, forced=0.6)
    assert all(screen(row).values())


def test_local_scaling_exposure():
    if not (ROOT / "protocol.json").exists():
        pytest.skip("needs local study")
    spec = read(ROOT / "protocol.json")["protocol"]
    rows = read(ROOT / "data/windows.json")
    ids = {r["id"] for r in rows}
    confirm = {r["id"] for r in spec["confirmation"]}
    assert len(rows) == len(ids) == 31260
    assert sum(len(r["ids"]) for r in rows) == spec["cap"] - START
    assert len(confirm) == 64 and not confirm.intersection(spec["validation"])
    assert ids.isdisjoint(confirm.union(spec["validation"]))
    for arm in ARMS:
        parent = spec["parents"][arm]
        expected = 2609
        for path in sorted((ROOT / arm).glob("train-*.json")):
            result = read(path)
            expected += 326
            assert result["parent"] == parent and result["step"] == expected
            assert result["tokens"] <= spec["cap"]
            assert result["interval"]["slots"] == STEP
            assert (result["interval"]["proposal_flops"] > 0) == (arm == "generated")
            parent = result["checkpoint"]
    if (ROOT / "decision.json").exists():
        s = read(ROOT / "summary.json")
        gate = read(ROOT / "decision.json")
        assert gate == decision(s["3000000"], s["4000000"])
        if gate["stop"]:
            assert "5000000" not in s
            for arm in ARMS:
                assert not (ROOT / arm / "tokens-4250000.pt").exists()
