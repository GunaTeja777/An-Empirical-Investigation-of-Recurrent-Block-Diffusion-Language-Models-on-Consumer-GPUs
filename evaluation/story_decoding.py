"""Diagnostic decoders. The production decoder is not modified."""

from dataclasses import dataclass
import torch
from torch import Tensor

from data.tokenize import EOS
from minibasil.diffusion.duo import schedule
from minibasil.inference.decode import live_inputs
from minibasil.runtime import amp


@dataclass(frozen=True)
class Strategy:
    order: str = "confidence"
    k: int = 2
    revise: bool = False

    def __post_init__(self):
        if self.k not in (1, 2, 4, 8) or self.order not in (
            "confidence",
            "random",
            "ltr",
        ):
            raise ValueError("unsupported commitment schedule")


ARMS = {
    "reference": Strategy(),
    "random": Strategy("random"),
    "ltr": Strategy("ltr"),
    "one": Strategy(k=1),
    "four": Strategy(k=4),
    "all": Strategy(k=8),
    "revise": Strategy(revise=True),
}


def choose(
    conf: Tensor, active: Tensor, arm: Strategy, priorities: Tensor | None
) -> Tensor:
    scores = conf if priorities is None else priorities
    idx = scores.masked_fill(~active, -1).topk(arm.k, dim=1).indices
    return torch.zeros_like(active).scatter_(1, idx, True)


@torch.inference_mode()
def block(
    model,
    x: Tensor,
    arm: Strategy,
    order_seed: int,
    mode="bf16",
    observe=None,
    *,
    depth: int = 4,
    times: tuple[float, ...] | None = None,
    before=None,
) -> Tensor:
    """Decode one initialized block. Observer receives pre-write, label-free tensors."""
    if times is not None and (
        len(times) != 8 // arm.k or not all(0 < t <= 1 for t in times)
    ):
        raise ValueError("one valid time per denoising pass required")
    x = x.clone()
    live = x[:, -8:]
    active = torch.ones_like(live, dtype=torch.bool)
    priority = None
    if arm.order == "ltr":
        priority = torch.arange(8, 0, -1, device=x.device).expand_as(live)
    if arm.order == "random":
        # Separate stream so token order does not perturb recurrent state draws.
        rng = torch.Generator(device=x.device).manual_seed(order_seed)
        priority = torch.rand(live.shape, device=x.device, generator=rng)
    latent = None
    with amp(x.device.type, mode):
        for j, remaining in enumerate(range(8, 0, -arm.k)):
            kw = live_inputs(x, 8, remaining)
            if times is not None and times[j] != remaining / 8:
                a, _ = schedule(
                    torch.tensor(times[j], device=x.device, dtype=torch.float32)
                )
                kw["sigma"][:, -8:] = -a.log()
            if before is not None:
                before(x, latent, kw)
            out = model(x, loops=depth, latent=latent, **kw)
            logits = out.logits.float()
            conf, pred = logits.softmax(-1).max(-1)
            new = choose(conf, active, arm, priority)
            if observe is not None:
                observe(x, latent, remaining, active, new, logits)
            write = new | ~active if arm.revise else new
            live.copy_(torch.where(write, pred, live))
            active = active & ~new
            latent = out.latent
    return live


def measure(logits: Tensor, gold: Tensor) -> dict[str, Tensor]:
    logp = logits.float().log_softmax(-1)
    probs = logp.exp()
    conf, pred = logits.float().softmax(-1).max(-1)
    return dict(
        pred=pred,
        hit=pred.eq(gold),
        confidence=conf,
        entropy=-(probs * logp).sum(-1),
        nll=-logp.gather(-1, gold[..., None]).squeeze(-1),
    )


def visible_hits(pred: Tensor, gold: Tensor) -> Tensor:
    eos = pred.eq(EOS).long()
    return pred.eq(gold) & (eos.cumsum(1) == eos)


@torch.inference_mode()
def trace(model, initial, gold, arm, seed, mode="bf16"):
    frames = []

    def record(x, latent, remaining, active, new, logits):
        data = measure(logits, gold)
        before = x[:, -8:].clone()
        proposal = (
            data["pred"] if arm.revise else torch.where(active, data["pred"], before)
        )
        frames.append(
            dict(
                **data,
                before=before,
                active=active,
                new=new,
                proposal=visible_hits(proposal, gold),
            )
        )

    output = block(model, initial, arm, seed, mode, record)
    return frames, output


@torch.inference_mode()
def interventions(model, initial, gold, reference, mode="bf16"):
    """Lock reference order. Only this diagnostic may insert gold tokens.

    Recreate each factual forward, then change one input at a time with the
    same random recurrent state. Oracle feedback follows its own corrected path.
    """
    x = initial.clone()
    oracle = initial.clone()
    latent = oracle_latent = None
    results = []
    dev = x.device
    devices = [dev.index] if dev.type == "cuda" else []
    with amp(dev.type, mode):
        for j, frame in enumerate(reference):
            remaining = 8 - 2 * j
            kw = live_inputs(x, 8, remaining)
            given = frame["new"]
            probes = {}

            def counter(name, ids, feedback, inputs):
                with torch.random.fork_rng(devices=devices):
                    out = model(ids, loops=4, latent=feedback, **inputs)
                    probes[name] = measure(out.logits, gold)
                    return out.latent

            oracle_latent = counter("oracle", oracle, oracle_latent, kw)
            if j:
                last = reference[j - 1]["new"]
                fixed = x.clone()
                fixed[:, -8:] = torch.where(last, gold, x[:, -8:])
                counter("repair_last", fixed, latent, kw)
                counter("repair_all", oracle, latent, kw)
                counter("no_writes", initial, latent, kw)
                counter("no_latent", x, None, kw)
                counter("full_time", x, latent, live_inputs(x, 8, 8))
                counter("full_time_no_latent", x, None, live_inputs(x, 8, 8))
            out = model(x, loops=4, latent=latent, **kw)
            if not torch.equal(
                frame["pred"], out.logits.float().softmax(-1).argmax(-1)
            ):
                raise ValueError("factual trajectory diverged")
            latent = out.latent
            x[:, -8:] = torch.where(given, frame["pred"], x[:, -8:])
            oracle[:, -8:] = torch.where(given, gold, oracle[:, -8:])
            results.append(probes)
    return results
