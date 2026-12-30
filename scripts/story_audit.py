"""CPU audit of MiniBasil's DUO path against executable functions from pinned Basil."""

import argparse
import ast
from pathlib import Path
import subprocess
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from data.stories import load
from experiments.story_sweep import observed_loss
from minibasil.diffusion.duo import block_mask, corrupt, schedule
from minibasil.inference.decode import decode
from minibasil.runtime import save_json, seed_all
from training.train import load_model

REV = "4df164f4ad5c331e0c702e3b9184942864496357"


def upstream(repo: Path):
    # Read committed source, not the working tree. Only compile named standalone
    # definitions; the complete modules require TorchTitan/Triton.
    modules = {
        "basil_train/duo/noise.py": ["LogLinear"],
        "basil_train/duo/mask.py": ["block_diff_mask"],
        "basil_train/duo/weights.py": ["token_weights"],
        "basil_train/duo/engine.py": ["confidence_draw"],
        "rl/duo_loss.py": ["pytorch_duo_loss"],
        "basil_train/titan/models/duodit/model.py": [
            "_sample_block_t",
            "_q_xt",
            "_block_and_position_alpha",
        ],
    }
    ns = {"torch": torch, "F": F}
    for name, requested in modules.items():
        raw = subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{REV}:src/{name}"]
        )
        nodes = [
            node
            for node in ast.walk(ast.parse(raw))
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and node.name in requested
        ]
        if len(nodes) != len(requested):
            raise RuntimeError(name)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), name, "exec"), ns)
    return SimpleNamespace(**{k: v for k, v in ns.items() if not k.startswith("__")})


def check_sampling(ref, args):
    seed_all(234)
    t = ref._sample_block_t(args, 128, 12, "cpu")
    seed_all(234)
    torch.testing.assert_close(t, 0.001 + 0.999 * torch.rand(128, 12), rtol=0, atol=0)
    args.model_args.antithetic_sampling = True
    strat = ref._sample_block_t(args, 128, 12, "cpu")
    args.model_args.antithetic_sampling = False
    bins = (((strat.flatten().double() - 0.001) / 0.999) * strat.numel()).long()
    assert torch.equal(bins.sort().values, torch.arange(strat.numel()))
    idx = torch.arange(192)
    assert torch.equal(
        block_mask(96, 8),
        ref.block_diff_mask(0, 0, idx[:, None], idx[None, :], block_size=8, n=96),
    )
    results = []
    x = torch.full((256, 1024), 17, dtype=torch.long)
    for time in (0.001, 0.1, 0.25, 0.5, 0.75, 1.0):
        a, d = schedule(torch.full(x.shape, time))
        rd, ra = args.noise(torch.full(x.shape, time))
        assert torch.equal(a, ra) and torch.equal(d, rd)
        seed_all(691)
        y = corrupt(x, a, 4096)
        seed_all(691)
        assert torch.equal(y, ref._q_xt(args, x, a))
        target = float((1 - a[0, 0]) * (1 - 1 / 4096))
        freq = float(y.ne(x).float().mean())
        assert abs(freq - target) < 0.004
        results.append(dict(t=time, changed=freq, expected=target))
    return results


def check_objective(ref, args, model, ids):
    model.train()
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[:, :8] = False
    seed_all(186)
    t = ref._sample_block_t(args, len(ids), 12, "cpu")
    a, da, _ = ref._block_and_position_alpha(args, t, 96)
    a[~mask] = 1.0
    da[~mask] = 0.0
    xt = ref._q_xt(args, ids, a)
    seen = []

    def capture(module, inputs, kw, output):
        seen.append((kw, output))

    seed_all(186)
    handle = model.register_forward_hook(capture, with_kwargs=True)
    try:
        loss, per, stored, scored = observed_loss(model, ids, mask, "duo", "fp32")
    finally:
        handle.remove()
    assert torch.equal(stored["xt"], xt) and torch.equal(scored, mask)
    torch.testing.assert_close(stored["sigma"], -a.log())
    assert len(seen) == 2 and not seen[0][1].latent.requires_grad
    assert seen[1][0]["loops"] == seen[0][0]["loops"] == 4
    for source, passed in zip(seen[0][1].latent, seen[1][0]["latent"], strict=True):
        assert not passed.any() or torch.equal(source, passed)
    assert torch.equal(seen[1][0]["positions"], torch.arange(96).repeat(2))
    z = seen[1][1].logits
    weights = ref.token_weights(mask, torch.zeros_like(ids), "token")
    oracle = ref.pytorch_duo_loss(
        z[mask], xt[mask], ids[mask], a[mask], da[mask], mask[mask]
    )
    expected = (oracle * weights[mask]).sum()
    torch.testing.assert_close(per[mask], oracle, atol=5e-4, rtol=3e-4)
    torch.testing.assert_close(loss, expected, atol=5e-5, rtol=3e-4)
    g1 = torch.autograd.grad(loss, z, retain_graph=True)[0]
    g2 = torch.autograd.grad(expected, z)[0]
    torch.testing.assert_close(g1, g2, atol=2e-6, rtol=5e-4)
    assert not g1[~mask].any()
    return dict(
        valid=int(mask.sum()),
        native=float(loss.detach()),
        weighted_reference=float(expected.detach()),
        max_gradient_error=float((g1 - g2).abs().max()),
        max_token_error=float((per[mask] - oracle.detach()).abs().max()),
    )


def check_commits(ref, args, model, prefix):
    seed_all(956)
    frames = []
    states = []

    def forward(module, inputs, kw, output):
        states.append((kw["sigma"].clone(), kw.get("latent"), output.latent))

    def observe(ids, active, latent, remaining, logits, choice):
        draw, commit = ref.confidence_draw(
            logits,
            active,
            score="top1",
            commit_k=2,
            temperature=0.0,
            top_p=1.0,
            use_float64=False,
        )
        assert torch.equal(commit, torch.zeros_like(active).scatter_(1, choice, True))
        before = ids[:, -8:].clone()
        if remaining < 8:
            assert torch.equal(before, frames[-1][1])
        frames.append((remaining, torch.where(commit, draw, before)))

    handle = model.register_forward_hook(forward, with_kwargs=True)
    try:
        answer, stats = decode(model, prefix, 16, 4, commit=2, observe=observe)
    finally:
        handle.remove()
    assert stats["passes"] == 8
    sigmas = -args.noise.alpha_t(torch.linspace(1, 0, 5)[:-1]).log()
    for i, (sigma, latent, output) in enumerate(states):
        assert frames[i][0] == 8 - 2 * (i % 4)
        assert not sigma[:, :-8].any()
        torch.testing.assert_close(sigma[:, -8:], sigmas[i % 4].expand(1, 8))
        assert latent is (None if i % 4 == 0 else states[i - 1][2])
    expected = frames[3][1][0].tolist() + frames[7][1][0].tolist()
    assert answer == expected
    return dict(passes=len(states), sigmas=sigmas.tolist(), committed=answer)


def audit(repo: Path, source: Path):
    torch.set_num_threads(2)
    ref = upstream(repo)
    args = SimpleNamespace(
        noise=ref.LogLinear(0.001),
        model_args=SimpleNamespace(
            block_size=8, vocab_size=4096, sampling_eps=0.001, antithetic_sampling=False
        ),
    )
    _, panels = load(source / "data", ("validation",))
    model, _ = load_model(source / "duo/step128.pt", "cpu")
    ce, _ = load_model(source / "ce/step128.pt", "cpu")
    ids = torch.tensor([r["ids"] for r in panels["validation"][:4]])
    return dict(
        revision=REV,
        sampling=check_sampling(ref, args),
        objective=check_objective(ref, args, model, ids),
        decoding=check_commits(ref, args, model, ids[0, :32].tolist()),
        decoding_ce=check_commits(ref, args, ce, ids[0, :32].tolist()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, default=Path("tmp/basil"))
    p.add_argument("--source", type=Path, default=Path("runs/stories"))
    p.add_argument("--out", type=Path, default=Path("runs/story-sweep/audit.json"))
    cfg = p.parse_args()
    result = audit(cfg.repo, cfg.source)
    save_json(cfg.out, result)
    print(result)
