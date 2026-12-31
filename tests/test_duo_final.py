"""Final DUO decision rules, safety stops and matched training provenance."""

from copy import deepcopy

import pytest
import torch

from experiments.duo_final import (
    gate,
    Monitor,
    PARENT,
    ROOT,
    START,
    STEP,
    TARGETS,
    segment,
)
from scripts.baseline_report import read


def row():
    return dict(
        metrics=dict(final=0.08, nll=7.0),
        confirm=dict(final=0.08, nll=7.0),
        facts=dict(both=0.0, free=0.05),
        recovery=dict(recovery=0.20),
    )


def test_stagnation_and_cap():
    a = row()
    b = deepcopy(a)
    assert gate(a, b, 0)["stop"]
    b["recovery"]["recovery"] += 0.01
    result = gate(a, b, 0)
    assert not result["stop"] and result["streak"] == 1
    assert gate(a, b, 1)["stop"]
    b["facts"]["free"] += 0.03
    assert gate(a, b, 1)["stop"]  # No correct minimal pair
    b["facts"]["both"] = 0.001
    assert gate(a, b, 1)["streak"] == 0
    assert TARGETS == (1500000, 5000000, 10000000, 15000000, 20000000)


@pytest.mark.parametrize("metric,gain", [("nll", -0.05), ("final", 0.005)])
def test_gain_requires_confirmation(metric, gain):
    a, b = row(), row()
    b["metrics"][metric] += gain
    assert gate(a, b, 0)["stop"]
    b["confirm"][metric] += gain / 5
    assert not gate(a, b, 0)["stop"]


def test_nonfinite_and_diverging_updates():
    model = torch.nn.Linear(2, 3)
    monitor = Monitor()
    for step, loss in enumerate([21, 22, 5, 24, 25]):
        monitor(model, step, dict(loss=loss, grad_norm=8.0))
    with pytest.raises(FloatingPointError):
        monitor(model, 5, dict(loss=23.0, grad_norm=8.0))
    for key in ("loss", "grad_norm"):
        values = dict(loss=3.0, grad_norm=1.0)
        values[key] = float("nan")
        with pytest.raises(FloatingPointError):
            Monitor()(model, 1, values)
    with torch.no_grad():
        model.bias.fill_(float("inf"))
    with pytest.raises(FloatingPointError):
        Monitor()(model, 1, dict(loss=3.0, grad_norm=1.0))


def test_final_stream_and_lineage():
    if not (ROOT / "data/manifest.json").exists():
        pytest.skip("requires local pinned extension")
    protocol = read(ROOT / "protocol.json")["protocol"]
    assert protocol["parent"] == PARENT and protocol["sampler"] == "stratified"
    assert protocol["lr"] == 0.0008
    for t in (5250000, 10000000, 15000000, 20000000):
        assert sum(len(r["ids"]) for g in segment(ROOT, [], t) for r in g) == STEP
    previous = PARENT
    i = 1957
    for t in range(START + STEP, TARGETS[-1] + 1, STEP):
        path = ROOT / "duo" / f"train-{t}.json"
        if not path.exists():
            break
        r = read(path)
        assert r["tokens"] == t and r["step"] == i + 326 and r["parent"] == previous
        assert r["flops"] > 0 and r["interval_seconds"] > 0
        previous, i = r["checkpoint"], r["step"]


def test_final_scores_if_available():
    if not (ROOT / "summary.json").exists():
        pytest.skip("requires local evaluation")
    data = read(ROOT / "summary.json")
    assert list(map(int, data)) == list(TARGETS[: len(data)])
    streak = 0
    prev = None
    for k, r in data.items():
        assert set(r["depths"]) == {"1", "2", "3", "4"}
        for depth, entry in r["depths"].items():
            assert entry["timing"]["layers"] == 704 * 4 * (4 + 2 * int(depth))
            assert len(entry["by_draw"]) == 3
        if prev:
            assert not prev.get("decision", {}).get("stop")
            assert r["decision"] == gate(prev, r, streak)
            streak = r["decision"]["streak"]
        prev = r


def test_terminal_checkpoint_and_review():
    from experiments.duo_final import SOURCE, digest, restore
    from scripts.story_scale_report import screen

    if not (ROOT / "audit.json").exists():
        pytest.skip("requires completed DUO audit")
    history = read(ROOT / "summary.json")
    token = next(reversed(history))
    row = history[token]
    assert int(token) == TARGETS[-1] or row["decision"]["stop"]
    net, opt, cursor = restore(
        ROOT / "duo" / f"tokens-{token}.pt",
        "duo",
        read(SOURCE / "protocol.json")["protocol"],
        digest(ROOT / "protocol.json"),
        int(token),
        row["checkpoint"],
    )
    assert net.cfg.parameters() == 14896768 and len(opt.state) == 73
    assert cursor["step"] == 1957 + 326 * ((int(token) - START) // STEP)
    review = read(ROOT / "audit.json")["evaluation"][token]
    if (ROOT / "coherent.json").exists():
        scores = read(ROOT / "coherent.json")
        assert scores["review_sha256"] == digest(ROOT / "review.json")
        assert len(read(ROOT / "review.json")) == 12 * len(history)
        assert review["eligible"] == (
            all(screen(row).values()) and review["coherent"] >= 6
        )
