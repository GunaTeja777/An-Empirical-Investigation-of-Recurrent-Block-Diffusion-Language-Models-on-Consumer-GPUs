import json
from collections import Counter

import pytest
import torch

from data.stories import documents, load, REVISION
from evaluation.stories import next_block, quality, ready
from minibasil.config import config
from minibasil.modeling.network import Transformer
from baselines.factory import control


def test_split_and_tail():
    text = b"Some words in a story. " * 28
    raw = text + b"<|endoftext|>" + text.upper() + b"<|endoftext|>" + b"truncated"
    seen = set()
    assert documents(raw, seen, 1)[0][1].startswith("Some")
    with pytest.raises(ValueError):
        documents(raw, seen, 1)


def test_bad_hash(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(revision=REVISION, sha256={"tokenizer.json": "stale"}))
    )
    (tmp_path / "tokenizer.json").write_text("changed")
    with pytest.raises(ValueError):
        load(tmp_path, ("train",))


def test_quality_gate():
    q = quality([7, 8] * 12, {(7, 8), (8, 7)})
    assert q["repeat3"] > 0.8 and q["supported"] == 1
    record = dict(
        generation=dict(quality=q, reference=q),
        probe=dict(unigram_nll=7, uniform=dict(nll=5), mismatched=dict(nll=6)),
    )
    assert not ready(record)
    record["generation"]["quality"] = quality(
        list(range(8, 32)), {(i, i + 1) for i in range(8, 32)}
    )
    assert ready(record)
    record["probe"]["mismatched"]["nll"] = 5.01
    assert not ready(record)


@pytest.mark.parametrize("ar", [False, True])
def test_no_target_in_first_prediction(ar):
    cfg = config("configs/debug.toml")[0]
    net = Transformer(control(cfg, "ar") if ar else cfg)
    torch.nn.init.normal_(net.head.weight, std=0.01)
    ids = torch.randint(7, 4096, (4, 40))
    originals = ids.clone()
    ids[:, 33:] = 9
    p, q = [next_block(net, x, Counter(), 32, "fp32") for x in (originals, ids)]
    kind = "teacher" if ar else "uniform"
    assert p[kind]["first_nll"] == q[kind]["first_nll"]
    if not ar:
        assert sum(p["half"][k]["n"] for k in ("retained", "changed")) == 32


def test_adaptive_quality_and_overhead(tmp_path):
    from experiments.story_depth import select, run

    def score(cost, repeat):
        return dict(
            totals=dict(flops=cost),
            quality=dict(distinct2=0.85, repeat3=repeat, supported=0.8, ordinary=24),
        )

    scores = {"fixed-4": score(100, 0.04), "too_repetitive": score(30, 0.21)}
    assert select(scores) == "fixed-4"
    scores.update(expensive=score(110, 0.03), early=score(75, 0.05))
    assert select(scores) == "early"
    (tmp_path / "duo").mkdir()
    (tmp_path / "duo/curve-128.json").write_text('{"probe": {}}')
    with pytest.raises(ValueError, match="Quality screen"):
        run(tmp_path, "duo")
    assert not (tmp_path / "duo/depth").exists()
