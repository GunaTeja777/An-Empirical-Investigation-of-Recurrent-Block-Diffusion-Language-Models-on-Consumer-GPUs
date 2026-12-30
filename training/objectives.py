import torch
from torch import Tensor
from torch.nn import functional as F

from data.tokenize import PAD
from minibasil.modeling.network import Transformer
from minibasil.modeling.cost import ops
from minibasil.diffusion.duo import (
    block_mask,
    corrupt,
    duo,
    sample_block_times,
    schedule,
)


def objective(
    model: Transformer,
    ids: Tensor,
    valid: Tensor,
    loops: int,
    rate: float,
    aux: float = 0.0,
    *,
    ignore_pad: bool = False,
    denoising_loss: str = "duo",
    timestep_sampler: str = "independent",
) -> tuple[Tensor, int]:
    """Per-token losses and estimated work for this microbatch (excluding optimizer)."""
    m = model.cfg
    if denoising_loss not in ("duo", "ce"):
        raise ValueError("unknown denoising objective")
    b, n = ids.shape
    # The corruption region must still cover alignment slots: leaving them
    # clean and giving them sigma=0 would reveal the true answer length.
    scored = valid & ids.ne(PAD) if ignore_pad else valid
    train = model.training
    if not m.diffusion:
        result = model(ids[:, :-1], loops=loops, tail=n - 1, auxiliary=aux > 0)

        def score(z):
            ce = F.cross_entropy(
                z.float().transpose(1, 2), ids[:, 1:], reduction="none"
            )
            return F.pad(ce, (1, 0)) * scored

        cost = ops(m, n - 1, n - 1, loops, result.reads)
        extra = 0
    else:
        t = sample_block_times(b, n // m.block, ids.device, timestep_sampler)
        a, da = schedule(t.repeat_interleave(m.block, 1))
        a = torch.where(valid, a, 1.0)
        xt = corrupt(ids, a, m.vocab)
        pair = torch.cat([ids, xt], 1)
        kwargs = dict(
            mask=block_mask(n, m.block, ids.device),
            positions=torch.arange(n, device=ids.device).repeat(2),
            sigma=torch.cat([torch.zeros_like(a), -a.log()], 1),
            loops=loops,
            tail=n,
        )
        latent = None
        extra = 0
        if rate > 0:
            # Never let no-grad casts enter the graded pass's AMP cache.
            with (
                torch.no_grad(),
                torch.autocast(
                    ids.device.type,
                    enabled=torch.is_autocast_enabled(ids.device.type),
                    dtype=torch.get_autocast_dtype(ids.device.type),
                    cache_enabled=False,
                ),
            ):
                latent = model(pair, **kwargs, latent_only=True).latent
                if rate < 1:
                    latent = latent * (torch.rand(b, 1, 1, device=ids.device) < rate)
            extra = ops(m, 2 * n, n, loops, 1, latent_only=True)
        result = model(pair, **kwargs, latent=latent, auxiliary=aux > 0)

        def score(z):
            if denoising_loss == "ce":
                return (
                    F.cross_entropy(z.float().transpose(1, 2), ids, reduction="none")
                    * scored
                )
            return duo(z, xt, ids, a, da, scored)

        cost = ops(m, 2 * n, n, loops, result.reads, feedback=latent is not None)
    loss = score(result.logits)
    if result.intermediate:
        loss = (
            loss + aux * torch.stack([score(z) for z in result.intermediate]).mean(0)
        ) / (1 + aux)
    # Backprop ~2 forwards; checkpoint replay adds block work, not the head.
    replay = 0
    if train and model.checkpointing:
        seq = 2 * n if m.diffusion else n - 1
        replay = ops(m, seq, 0, loops, result.reads, blocks_only=True)
    return loss, b * (extra + (3 if train else 1) * cost + replay)
