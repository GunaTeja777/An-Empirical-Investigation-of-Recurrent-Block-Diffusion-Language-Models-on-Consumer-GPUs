"""Experimental RLVR and temporal distillation; never part of the primary run."""

import argparse
from copy import deepcopy
import math
from pathlib import Path
import time

import torch
from torch import Tensor
from tokenizers import Tokenizer
from data.synthetic import read, verify
from data.tokenize import PAD, prompt, batch
from evaluation.benchmark import grade
from minibasil.inference.decode import decode, live_inputs
from minibasil.runtime import seed_all, check_data, save_json
from training.objectives import objective
from training.train import load_model


def clipped_gdsd(
    current: Tensor, old: Tensor, reference: Tensor, rewards: Tensor, lengths: Tensor
) -> Tensor:
    """One prompt group; [rollouts, MC draws] scores, paper Eq. 3."""
    if rewards.numel() < 2:
        raise ValueError("leave-one-out requires multiple rollouts")
    adv = rewards - (rewards.sum() - rewards) / (len(rewards) - 1)
    scale = lengths[:, None].float() / 200
    delta = (current.float() - old.detach()).clamp(
        math.log(0.8) * scale, math.log(1.2) * scale
    )
    target = (delta / 100 - 34.4 * adv[:, None]).square()
    return (
        target
        + 0.167 * (current - reference.detach()).square() / (2 * lengths[:, None])
    ).mean()


def temporal_loss(logits: Tensor, teacher: Tensor, reference: Tensor) -> Tensor:
    """Top-eight JS at commit support + full reverse KL to the frozen anchor."""
    logp = logits.float().log_softmax(-1)
    q, index = teacher.detach().float().softmax(-1).topk(8)
    selected = logp.gather(-1, index)
    p = selected.exp()
    logm = ((p + q) * 0.5).clamp_min(1e-30).log()
    js = 0.5 * (p * (selected - logm) + q * (q.clamp_min(1e-30).log() - logm)).sum(-1)
    kl = (logp.exp() * (logp - reference.detach().float().log_softmax(-1))).sum(-1)
    return (js + 0.05 * kl).mean()


def update(opt, model):
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)


def rl_step(
    model, anchor, opt, tok, row, budget: int, seed: int, group: int = 4
) -> int:
    """Same noisy states and recurrence seeds for current, old and reference."""
    m = model.cfg
    device = next(model.parameters()).device.type
    prefix = prompt(tok, row, m.block, True)
    old = deepcopy(model).eval().requires_grad_(False)
    pairs = []
    rewards = []
    for i in range(group):
        seed_all(seed + i)
        ids, _ = decode(old, prefix, budget, m.depth, temperature=0.7)
        rewards.append(float(grade(tok, ids, row["answer"], True)["correct"]))
        pairs.append((prefix + ids + [PAD] * (-len(ids) % m.block), len(prefix)))
    if min(rewards) == max(rewards):
        return 0
    x, valid = batch(pairs, m.context, device)
    lengths = valid.sum(-1)
    reward = torch.tensor(rewards, device=device)
    for epoch in range(4):
        for draw in range(2):

            def score(net):
                seed_all(seed + epoch * 2 + draw)
                loss, _ = objective(net, x, valid, m.depth, 1.0)
                return -loss.sum(-1, keepdim=True)

            with torch.no_grad():
                prev, ref = score(old), score(anchor)
            model.train()
            loss = clipped_gdsd(score(model), prev, ref, reward, lengths)
            (loss / 2).backward()
        update(opt, model)
    return 4


def tsd_step(model, anchor, opt, tok, row, budget: int, seed: int) -> int:
    """Reward-gated teacher trajectory. Replay an early state of every block."""
    m = model.cfg
    states = []
    targets = []

    def collect(ids, active, latent, remaining, logits, choice):
        if remaining == m.block:
            targets.append(torch.empty_like(logits))
        if remaining == m.block - 1:
            states.append((ids.clone(), active.clone(), latent.clone(), remaining))
        index = choice[..., None].expand(-1, -1, logits.size(-1))
        targets[-1].scatter_(1, index, logits.gather(1, index))

    seed_all(seed)
    answer, _ = decode(
        anchor, prompt(tok, row, m.block, True), budget, m.depth, observe=collect
    )
    if not grade(tok, answer, row["answer"], True)["correct"]:
        return 0
    model.train()
    for i, ((ids, active, latent, remaining), target) in enumerate(
        zip(states, targets, strict=True)
    ):
        args = live_inputs(ids, m.block, remaining)

        def readout(net):
            seed_all(seed + i)
            return net(ids, loops=m.depth, latent=latent, **args).logits[active]

        with torch.no_grad():
            ref = readout(anchor)
        (temporal_loss(readout(model), target[active], ref) / len(states)).backward()
    update(opt, model)
    return 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["rl", "tsd"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--prompts", type=int, default=1)
    parser.add_argument("--budget", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_all(args.seed)
    model, state = load_model(args.checkpoint, device)
    if model.cfg.family != "mini" or check_data(args.data, "train") != state["data"]:
        raise ValueError("MiniBasil and original train data required")
    model.checkpointing = True
    anchor = deepcopy(model).requires_grad_(False).eval()
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-6, foreach=False)
    n = 0
    start = time.perf_counter()
    for i, row in enumerate(read(args.data, "train")[: args.prompts]):
        if not verify(row):
            raise ValueError("unverified training question")
        step = rl_step if args.method == "rl" else tsd_step
        n += step(model, anchor, opt, tok, row, args.budget, args.seed + 100 * i)
    stats = dict(
        updates=n,
        method=args.method,
        seed=args.seed,
        seconds=time.perf_counter() - start,
    )
    save_json(args.out / "posttrain.json", stats)
    if n:
        torch.save(
            dict(**state, posttrain=stats, weights=model.state_dict()),
            args.out / "posttrained.pt",
        )
    print(stats)


if __name__ == "__main__":
    main()
