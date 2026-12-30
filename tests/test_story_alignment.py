import torch
import pytest
from minibasil.config import config
from minibasil.modeling.network import Transformer
from minibasil.runtime import seed_all
from experiments.story_alignment import propose, partition, packed, aligned_loss, work


@pytest.fixture
def model():
    seed_all(370)
    net = Transformer(config("configs/debug.toml")[0])
    with torch.no_grad():
        net.head.weight.normal_(std=0.1)
        net.loophole.weight.fill_(0.4)
    return net


@pytest.mark.parametrize("arm", ["observed", "generated"])
def test_blind_selection_and_no_answer_leakage(model, arm):
    ids = torch.randint(10, 4096, (2, 32))
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[:, :8] = False
    noise = torch.randint_like(ids, 4096)

    def trial(source):
        seed_all(2)
        mask, words = propose(model, source, noise)
        x, targets = partition(source, valid, noise, mask, words, arm)
        assert mask.reshape(-1, 8).sum(1).eq(2).all()
        assert targets.sum() == 36
        assert torch.equal(x[targets], noise[targets])
        assert torch.equal(
            x[mask & valid], (source if arm == "observed" else words)[mask & valid]
        )
        h = packed(model, source, x, 0.75, latent_only=True).latent
        out = packed(model, source, x, 0.75, latent=h)
        return mask, words, x, targets, out.logits

    ref = trial(ids)
    # Proposal must not see the clean block, even at its observed positions.
    altered = ids.clone()
    altered[:, 16:] = (altered[:, 16:] + 10) % 4096
    other = trial(altered)
    for a, b in zip(ref[:2], other[:2], strict=True):
        torch.testing.assert_close(a[:, :24], b[:, :24], rtol=0, atol=0)
    # Change every label of this block and all future tokens, leaving observations alone.
    altered[:, 16:24] = torch.where(ref[3][:, 16:24], altered[:, 16:24], ids[:, 16:24])
    for a, b in zip(ref, trial(altered), strict=True):
        torch.testing.assert_close(a[:, :24], b[:, :24], rtol=0, atol=0)


def test_frozen_teacher_and_cost(model):
    import copy

    teacher = copy.deepcopy(model).eval()
    x = torch.randint(10, 4096, (2, 24))
    valid = torch.ones_like(x, dtype=torch.bool)
    valid[:, :8] = False
    valid[1, -8:] = False
    props = []
    for arm in ("observed", "generated"):
        seed_all(9)
        loss, p = aligned_loss(model, teacher, x, valid, arm, "fp32")
        props.append(p)
        loss.backward()
        assert torch.isfinite(loss) and model.head.weight.grad.norm() > 0
        assert all(p.grad is None for p in teacher.parameters())
    assert torch.equal(*props)
    main, extra = work(model.cfg, 2, 24, True)
    assert extra > 0 and work(model.cfg, 2, 24, False) == (main, 0)


def test_draw_aggregation_preserves_clusters_and_pools_signed_bins():
    from experiments.story_alignment_eval import combine

    def draw(sign):
        return dict(
            offset=sign,
            stats=dict(scores=dict(final=[1, 0]), bins=[[sign * 0.5, sign * 0.25]]),
            generation=dict(
                mean={"repeat3": 0},
                rows=[dict(metrics=dict(repeat3=0)), dict(metrics=dict(repeat3=1))],
            ),
            panel=dict(
                final=0.5,
                exact=0,
                selected=dict(nll=1, ece=0.375),
                passes=[dict(new=dict(accuracy=0.5))],
            ),
            tasks=dict(
                per_pair=dict(free=[0.5, 0, 1]), metrics=dict(all=dict(free=0.5, nll=5))
            ),
        )

    summary, stories, pairs = combine([draw(-1), draw(1)])
    assert summary["metrics"]["ece"] == 0
    assert summary["by_draw"][0]["nll"] == 1
    assert summary["by_draw"][0]["facts"]["nll"] == 5
    assert summary["metrics"]["repeat3"] == 0.5
    assert stories["scores"]["final"] == [1, 0]
    assert pairs["per_pair"]["free"] == [0.5, 0, 1]


def test_completed_arms_match():
    from experiments.story_alignment import ROOT, ARMS, MILESTONES, OFFSETS
    from scripts.baseline_report import read

    if not (ROOT / "generated/train-2000000.json").exists():
        pytest.skip("local checkpoints required")
    spec = read(ROOT / "protocol.json")["protocol"]
    windows = read(ROOT / "windows.json")
    assert sum(len(w["ids"]) for w in windows) == 500000
    assert len({w["id"] for w in windows}) == len(windows)
    assert not set(spec["validation"]).intersection(w["id"] for w in windows)
    for t in MILESTONES:
        snaps = [read(ROOT / arm / f"train-{t}.json") for arm in ARMS]
        if t == MILESTONES[0]:
            assert {r["parent"] for r in snaps} == {spec["parent"]}
        assert {r["tokens"] for r in snaps} == {t}
        a, b, c = [r["interval"] for r in snaps]
        assert a["slots"] == b["slots"] == c["slots"] == 250000
        assert a["updates"] == b["updates"] == c["updates"] == 326
        assert a["flops"] == b["flops"] == c["flops"]
        assert a["proposal_flops"] == 0 < b["proposal_flops"] == c["proposal_flops"]
        assert a["targets"] > b["targets"] == c["targets"]
        assert b["proposal_hash"] == c["proposal_hash"]
    assert spec["offsets"] == list(OFFSETS)


def test_depth_cost_includes_failed_probe(model):
    from experiments.story_alignment_depth import contrast, summarize
    from minibasil.inference.decode import decode
    from minibasil.inference.policy import Policy

    def run(policy):
        seed_all(29)
        answer, cost = decode(model, list(range(10, 26)), 8, 4, policy=policy, commit=2)
        return answer, cost

    fixed, baseline = run(None)
    output, probed = run(Policy("probability", 1.0, (1,)))
    assert fixed == output
    assert probed["checks"] == probed["passes"] == 4
    assert probed["layers"] == baseline["layers"] + 3 * 4
    assert probed["flops"] == baseline["flops"] + probed["probe_flops"]
    assert probed["probe_flops"] > 0
    _, early = run(Policy("probability", 0.0, (1,)))
    rows = [dict(seed=i, metrics=dict(accuracy=0), cost=early) for i in range(3)]
    assert summarize(rows)["avg_loops"] == 1
    assert contrast(rows, rows)["accuracy"]["interval"] == [0, 0]
    with pytest.raises(ValueError):
        contrast(rows, rows[::-1])
