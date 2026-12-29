from dataclasses import replace
import random
import torch
from data.synthetic import generate
from data.tokenize import PAD, EOS, FINAL, batch
from minibasil.config import config
from minibasil.inference.decode import decode
from minibasil.modeling.network import Transformer, Output
from training.objectives import objective
from training.train import TokenBoundary, scored_count, train


def test_pad_loss_and_corruption():
    m, _ = config("configs/debug.toml")
    net = Transformer(m)
    pairs = [
        ([1, 3, 10, 11, 12, 0, 0, 5, FINAL, 23, EOS, 0, 0, 0, 0, 0], 8),
        ([1, 3, 13, 14, 15, 0, 0, 5, FINAL, 21, 22, EOS, 0, 0, 0, 0] + [0] * 8, 8),
    ]
    x, valid = batch(pairs, m.context, "cpu")
    captures = []

    def hook(module, args, kwargs):
        captures.append(kwargs["sigma"][:, x.size(1) :])

    net.register_forward_pre_hook(hook, with_kwargs=True)
    for mode in ("pretrain", "sft"):
        rows = [(ids, 0 if mode == "pretrain" else s) for ids, s in pairs]
        x, valid = batch(rows, m.context, "cpu")
        losses, _ = objective(net, x, valid, 2, 0.9, ignore_pad=True)
        scored = valid & (x != PAD)
        assert scored.sum() == sum(scored_count(pair, False, True) for pair in rows)
        assert not losses[~scored].count_nonzero()
        assert (losses[x == EOS] > 0).all() and (losses[x == FINAL] > 0).all()
        for sigma in captures[-2:]:
            assert (sigma[valid] > 0).all() and (sigma[~valid] == 0).all()
            assert (sigma[:, 8:16] == sigma[:, 8:9]).all()


def test_eos_order_and_padding():
    m, _ = config("configs/debug.toml")
    model = Transformer(m)

    def scripted(ids, **kwargs):
        # EOS is most confident and therefore committed first, not leftmost.
        logits = torch.zeros(1, 8, m.vocab)
        for i, t in enumerate([FINAL, 25, EOS, PAD, PAD, PAD, PAD, PAD]):
            logits[0, i, t] = 30 if i == 2 else 8 + i
        return Output(logits, torch.zeros(1, 8, m.width), 1, 1, [], 0)

    model.forward = scripted
    ids, s = decode(model, [1] * 8, 16, 1)
    assert ids == [FINAL, 25, EOS] and s["passes"] == 8 and s["commits"] == 8
    assert s["pad_tokens"] == 0 and s["eos"]


def test_exact_milestones(tmp_path):
    rng = random.getstate()
    try:
        boundary = TokenBoundary([([1] * n, 0) for n in (24, 32, 48, 72)], 100000)
        samples = boundary.draw(100000, 5000)
        assert sum(len(x) for x, _ in samples) == 100000
    finally:
        random.setstate(rng)
    generate(tmp_path, 60, 9)
    m, c = config("configs/debug.toml")
    c = replace(c, tokens=256, checkpoint_tokens=256, ignore_pad=True)
    snapshots = []

    def callback(net, record, path):
        snapshots.append((record["tokens"], path))

    train(m, c, tmp_path, tmp_path / "run", "cpu", on_checkpoint=callback)
    train(
        m,
        replace(c, tokens=512),
        tmp_path,
        tmp_path / "run",
        "cpu",
        resume=True,
        on_checkpoint=callback,
    )
    assert [n for n, _ in snapshots] == [256, 512]
    for n, path in snapshots:
        ckpt = torch.load(path, weights_only=True)
        assert (
            ckpt["tokens"] == n
            and 0 < ckpt["supervised_tokens"] < n
            and ckpt["optimizer"]["state"]
        )
