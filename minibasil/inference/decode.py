"""Reference batch-one decoder. Deliberately no hidden prefix cache."""

from dataclasses import dataclass, asdict
from typing import Callable
import time
import torch
from torch import Tensor

from data.tokenize import EOS, PAD
from minibasil.diffusion.duo import schedule
from minibasil.inference.policy import Policy
from minibasil.modeling.cost import layers, ops
from minibasil.modeling.network import Transformer
from minibasil.runtime import amp, sync


@dataclass
class Stats:
    passes: int = 0
    loops: int = 0
    layers: int = 0
    reads: int = 0
    checks: int = 0
    flops: int = 0
    probe_flops: int = 0
    commits: int = 0


def live_inputs(ids: Tensor, block: int, remaining: int) -> dict:
    pos = torch.arange(ids.size(1), device=ids.device) // block
    sigma = torch.zeros_like(ids, dtype=torch.float32)
    alpha, _ = schedule(torch.tensor(remaining / block, device=ids.device))
    sigma[:, -block:] = -alpha.log()
    return dict(mask=pos[:, None] >= pos, sigma=sigma, tail=block)


@torch.no_grad()
def decode(
    model: Transformer,
    prefix: list[int],
    budget: int,
    depth: int,
    mode: str = "fp32",
    policy: Policy | None = None,
    commit: int = 1,
    observe: Callable | None = None,
    temperature: float = 0.0,
) -> tuple[list[int], dict]:
    """Confidence-order commits; retain uncommitted uniform draws. Stop after EOS block."""
    m = model.cfg
    device = next(model.parameters()).device.type
    if policy and m.family != "mini":
        raise ValueError("adaptive policy requires MiniBasil")
    if (
        budget <= 0
        or len(prefix) + budget > m.context
        or (m.diffusion and (len(prefix) % m.block or budget % m.block))
    ):
        raise ValueError(
            "align diffusion prefix and budget to blocks and respect context"
        )
    if commit < 1 or commit > m.block:
        raise ValueError("commit out of range")
    model.eval()
    stats = Stats()
    sync(device)
    start = time.perf_counter()
    ids = torch.tensor([prefix], device=device)
    generated = []
    block = m.block if m.diffusion else 1
    with amp(device, mode):
        for _ in range(budget // block):
            if m.diffusion:
                ids = torch.cat(
                    [ids, torch.randint(m.vocab, (1, block), device=device)], 1
                )
            latent = None
            active = torch.ones((1, block), device=device, dtype=torch.bool)
            remaining = block
            while remaining:
                args = live_inputs(ids, block, remaining) if m.diffusion else {}
                out = model(
                    ids,
                    loops=depth,
                    latent=latent,
                    policy=policy,
                    active=active,
                    **args,
                )
                n = ids.size(1)
                stats.passes += 1
                stats.loops += out.loops if m.recurrent else 0
                stats.layers += layers(m, out.loops, out.reads)
                stats.reads += out.reads
                stats.checks += out.checks
                cost = ops(
                    m,
                    n,
                    block,
                    out.loops,
                    out.reads,
                    checks=out.checks,
                    metric=policy.metric if policy else "",
                    feedback=latent is not None,
                )
                stats.flops += cost + 6 * block * m.vocab + block * block
                if policy:
                    stats.probe_flops += cost - ops(
                        m, n, block, out.loops, 1, feedback=latent is not None
                    )
                logits = out.logits.float()
                probs = logits.softmax(-1)
                confidence, token = probs.max(-1)
                k = min(remaining, commit)
                choice = confidence.masked_fill(~active, -1).topk(k, dim=1).indices
                if temperature > 0:
                    token = torch.multinomial(
                        (logits[0] / temperature).softmax(-1), 1
                    ).T
                if observe:
                    observe(ids, active, latent, remaining, logits, choice)
                if m.diffusion:
                    ids[:, -block:].scatter_(1, choice, token.gather(1, choice))
                    latent = out.latent
                else:
                    ids = torch.cat([ids, token], 1)
                active.scatter_(1, choice, False)
                remaining -= k
                stats.commits += k
            chunk = ids[0, -block:].tolist()
            if EOS in chunk:
                generated += chunk[: chunk.index(EOS) + 1]
                break
            generated += chunk
    sync(device)
    return generated, dict(
        **asdict(stats),
        tokens=len(generated),
        pad_tokens=generated.count(PAD),
        eos=EOS in generated,
        seconds=time.perf_counter() - start,
    )
