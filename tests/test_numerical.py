from copy import deepcopy
import pytest
import torch
from tokenizers import Tokenizer

from data.synthetic import generate, problem
from data.tokenize import REPLY
from evaluation.numerical import assess, contrast, interval, neighbor
from experiments.numerical import losses, plan, update
from minibasil.config import config
from minibasil.runtime import seed_all
from minibasil.modeling.network import Transformer
from training.numerical import NumericalHead, Scaling, inputs


def examples():
    return [
        dict(problem("add", a, b, 1, 1), reasoning=False, split="train")
        for a, b in ((0, 2), (5, 8), (9, 3))
    ]


def test_scaling_schedule_and_contrasts():
    rows = examples()
    s = Scaling.from_train(rows)
    y = torch.tensor([2.0, 13.0, 12.0])
    assert s.normalize(y).mean().abs() < 1e-6
    torch.testing.assert_close(s.restore(s.normalize(y)), y)
    with pytest.raises(ValueError):
        Scaling.from_train([dict(r, split="test") for r in rows])
    c = dict(batch=8, steps=100)
    a = plan(rows, 211, c)
    assert a == plan(rows, 211, c) and a != plan(rows, 431, c)
    assert sum(len(b) * 24 for b in a) * 4 == 76800
    for i, r in enumerate(rows):
        for axis in (0, 1):
            other = neighbor(r, axis, i)
            assert abs(int(r["answer"]) - int(other["answer"])) == 1
            assert other["args"][1 - axis] == r["args"][1 - axis]
    assert interval(0, 10) == pytest.approx([0, 0.3084971])
    before = dict(
        answer="9",
        estimate=8,
        complete=True,
        prediction="7",
        output="7",
        question="4+5",
    )
    after = dict(before, answer="10", estimate=8.2, prediction="6", output="6")
    assert not contrast(before, after)["correct_delta"]
    assert contrast(before, dict(after, prediction="8"))["correct_delta"]


def test_prompt_only_and_control_isolation(tmp_path):
    generate(tmp_path, 60, 9, 29)
    tok = Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    rows = examples()
    x, slots = inputs(tok, rows, "cpu")
    assert x.shape == (3, 16) and (x[:, -1] == REPLY).all()
    assert torch.equal(
        x, inputs(tok, [dict(question=r["question"]) for r in rows], "cpu")[0]
    )
    m, _ = config("configs/debug.toml")
    net = Transformer(m)
    torch.nn.init.normal_(net.head.weight, std=0.01)
    head = NumericalHead(m.width)
    assert sum(p.numel() for p in head.parameters()) == 2 * m.width + 1
    c = {"self_cond": 0.9}
    scale = Scaling.from_train(rows)

    def execute(joint, probe):
        model, h = deepcopy(net), deepcopy(head)
        seed_all(87)
        opt = torch.optim.AdamW(
            [*model.parameters(), *h.parameters()], lr=0.0004, foreach=False
        )
        ce, mse, z = losses(model, h, scale, tok, rows, c, joint)
        if probe:
            report = update(model, h, opt, ce, mse, 0.25)
            assert bool(report["aux_embedding_norm"]) == joint
        else:
            ce.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        return model, z

    control, z = execute(False, True)
    plain, _ = execute(False, False)
    joint, z2 = execute(True, True)
    torch.testing.assert_close(z, z2, rtol=0, atol=0)
    for a, b in zip(control.parameters(), plain.parameters()):
        assert torch.equal(a, b)
    assert not torch.equal(control.embedding.weight, joint.embedding.weight)
    # Manipulating answers and traces must not affect estimates or free outputs.
    altered = [dict(r, answer="99", trace="wrong") for r in rows]
    for r1, r2 in zip(
        assess(net, head, scale, tok, rows, False)["rows"],
        assess(net, head, scale, tok, altered, False)["rows"],
    ):
        assert r1["output"] == r2["output"] and r1["estimate"] == r2["estimate"]
