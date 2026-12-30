from collections import Counter

from data.graded import carry
from experiments.repetition import build, schedule
from scripts.repetition_report import paired_interval


def test_same_targets_and_exposures():
    groups, validation = build(set())
    excluded = {groups[0][0]["id"], validation[0]["id"]}
    groups, validation = build(excluded)
    all_rows = [x for group in groups for x in group] + validation
    assert len(validation) == 128
    assert len({r["id"] for r in all_rows} - excluded) == len(all_rows) == 640
    assert not any(carry(*r["args"][:2]) for r in all_rows)
    assert {r["answer"] for r in validation} <= {g[0]["answer"] for g in groups}
    for seed in (42, 43):
        order = schedule(groups, seed)
        assert order == schedule(groups, seed)
        assert len(order) == 4096
        assert len(set(order[:512])) == 512
        assert set(Counter(order).values()) == {8}
        assert set(Counter(i for i, _ in order).values()) == {64}
        assert all(groups[i][j]["answer"] == groups[i][0]["answer"] for i, j in order)


def test_paired_interval():
    result = paired_interval([0.5, 0.5, 0.5])
    assert result == {"delta": 0.5, "bootstrap95": [0.5, 0.5]}
    result = paired_interval([-0.5, 0.0, 0.5])
    assert result["delta"] == 0
    assert result["bootstrap95"] == [-0.5, 0.5]
