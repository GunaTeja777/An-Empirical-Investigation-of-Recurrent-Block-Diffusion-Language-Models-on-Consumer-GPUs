"""Uniform-state diffusion, with tokenwise negative ELBO in ratio form."""

import torch
from torch import Tensor

EPS = 1e-3


def sample_block_times(
    rows: int, blocks: int, device: torch.device | str, sampler: str = "independent"
) -> Tensor:
    """One draw per row/block. Basil stratifies over this microbatch only."""
    if sampler not in ("independent", "stratified") or min(rows, blocks) < 1:
        raise ValueError(
            "expected positive dimensions and independent or stratified sampling"
        )
    u = torch.rand((rows, blocks), device=device)
    if sampler == "stratified":
        n = u.numel()
        strata = torch.arange(n, device=device, dtype=u.dtype)
        draws = (u.flatten() + strata) / n
        u = draws[torch.randperm(n, device=device)].view(rows, blocks)
    return (1 - EPS) * u + EPS


def schedule(t: Tensor) -> tuple[Tensor, Tensor]:
    return EPS + (1 - EPS) * (1 - t), torch.full_like(t, EPS - 1)


def corrupt(x: Tensor, alpha: Tensor, vocab: int) -> Tensor:
    replacement = torch.randint(vocab, x.shape, device=x.device)
    return torch.where(torch.rand(x.shape, device=x.device) < 1 - alpha, replacement, x)


def block_mask(n: int, block: int, device="cpu") -> Tensor:
    """Allowed edges for clean;noisy. Positions restart at n."""
    i = torch.arange(n, device=device) // block
    delta = i[:, None] - i
    return torch.cat(
        (
            torch.cat((delta >= 0, torch.zeros_like(delta, dtype=torch.bool)), 1),
            torch.cat((delta > 0, delta == 0), 1),
        )
    )


def duo(
    logits: Tensor,
    xt: Tensor,
    x0: Tensor,
    alpha: Tensor,
    derivative: Tensor,
    valid: Tensor,
) -> Tensor:
    """Exact DUO (paper App. M), no logit clipping or low-variance surrogate.

    For each candidate j, r=xbar_j/xbar_xt and s=y_j/y_xt.
    Accumulate r * (exp(log(s/r))-1-log(s/r)) to avoid cancellation.
    Invalid positions are made nonsingular BEFORE any division.
    """
    z = logits if logits.dtype == torch.float64 else logits.float()
    v = z.size(-1)
    a = torch.where(valid, alpha, 0.5).to(z.dtype).unsqueeze(-1)
    scale = v * a
    y = 1 - a + scale * z.softmax(-1)
    truth = (1 - a).expand_as(y).scatter(-1, x0[..., None], 1 - a + scale)
    observed = xt[..., None]
    r = truth / truth.gather(-1, observed)
    s = y / y.gather(-1, observed)
    log_ratio = s.log() - r.log()
    divergence = (r * (torch.expm1(log_ratio) - log_ratio)).sum(-1)
    return torch.where(valid, -derivative / scale.squeeze(-1) * divergence, 0.0)
