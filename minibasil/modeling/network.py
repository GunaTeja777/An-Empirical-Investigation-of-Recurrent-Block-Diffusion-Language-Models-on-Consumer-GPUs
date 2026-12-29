"""Dense PyTorch realization of the looped DiT; causal controls share its blocks."""

from dataclasses import dataclass
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from minibasil.config import Model
from minibasil.inference.policy import Policy


def zero(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


class Block(nn.Module):
    def __init__(self, cfg: Model):
        super().__init__()
        d = cfg.width
        self.heads = cfg.heads
        self.norm1 = nn.LayerNorm(d, bias=False)
        self.norm2 = nn.LayerNorm(d, bias=False)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(
            nn.Linear(d, cfg.ffn), nn.GELU(approximate="tanh"), nn.Linear(cfg.ffn, d)
        )
        self.mod = zero(nn.Linear(cfg.cond, 6 * d)) if cfg.diffusion else None

    def forward(
        self,
        x: Tensor,
        cond: Tensor | None,
        mask: Tensor,
        angles: tuple[Tensor, Tensor],
    ) -> Tensor:
        b, n, d = x.shape
        if self.mod is not None:
            u, s, g, v, t, h = self.mod(cond).chunk(6, -1)
        else:
            u = s = v = t = 0.0
            g = h = 1.0
        a = self.norm1(x) * (1 + s) + u
        q, k, value = (
            self.qkv(a).reshape(b, n, 3, self.heads, -1).transpose(1, 3).unbind(2)
        )
        cos, sin = (part.to(q.dtype) for part in angles)
        a = F.scaled_dot_product_attention(
            rotate(q, cos, sin), rotate(k, cos, sin), value, attn_mask=mask
        )
        x = x + g * self.out(a.transpose(1, 2).reshape(b, n, d))
        return x + h * self.ff(self.norm2(x) * (1 + t) + v)


@dataclass
class Output:
    logits: Tensor | None
    latent: Tensor
    loops: int
    reads: int
    intermediate: list[Tensor]
    checks: int


class Transformer(nn.Module):
    def __init__(self, cfg: Model, checkpointing: bool = False):
        super().__init__()
        self.cfg = cfg
        self.checkpointing = checkpointing
        d, c = cfg.width, cfg.cond
        self.embedding = nn.Embedding(cfg.vocab, d)
        nn.init.uniform_(self.embedding.weight, -(d**-0.5), d**-0.5)
        self.prelude = nn.ModuleList(Block(cfg) for _ in range(cfg.prelude))
        self.core = nn.ModuleList(Block(cfg) for _ in range(cfg.core))
        self.coda = nn.ModuleList(Block(cfg) for _ in range(cfg.coda))
        self.norm = nn.LayerNorm(d, bias=False)
        self.head = nn.Linear(d, cfg.vocab, bias=False)
        head = d // cfg.heads
        self.register_buffer(
            "freq", 500000.0 ** (-torch.arange(0, head, 2) / head), persistent=False
        )
        if cfg.recurrent:
            self.write = nn.Linear(d, d, bias=False)
            self.gate = nn.Parameter(torch.zeros(d))
            self.log_rate = nn.Parameter(torch.zeros(d))
        if cfg.diffusion:
            self.time = nn.Sequential(
                nn.Linear(256, c), nn.SiLU(), nn.Linear(c, c), nn.SiLU()
            )
            self.register_buffer(
                "omega", 10000.0 ** (-torch.arange(128) / 128), persistent=False
            )
            self.final_mod = zero(nn.Linear(c, 2 * d))
            self.loophole = zero(nn.LayerNorm(d, bias=False))
            zero(self.head)
        # Match DiTBackbone.init_weights; retain the zero modulation/head scheme.
        excluded = {self.head, self.final_mod} if cfg.diffusion else set()
        excluded.update(b.mod for b in (*self.prelude, *self.core, *self.coda))
        for module in self.modules():
            if isinstance(module, nn.Linear) and module not in excluded:
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        assert sum(p.numel() for p in self.parameters()) == cfg.parameters()

    def forward(
        self,
        ids: Tensor,
        *,
        loops: int,
        mask: Tensor | None = None,
        sigma: Tensor | None = None,
        positions: Tensor | None = None,
        latent: Tensor | None = None,
        tail: int = 1,
        auxiliary: bool = False,
        policy: Policy | None = None,
        active: Tensor | None = None,
        latent_only: bool = False,
    ) -> Output:
        """Read out the last tail positions; coda never mutates recurrent state."""
        cfg = self.cfg
        if not 1 <= loops <= cfg.depth:
            raise ValueError("invalid recurrent depth")
        n = ids.shape[1]
        if positions is None:
            positions = torch.arange(n, device=ids.device)
        if mask is None:
            if cfg.diffusion:
                raise ValueError("diffusion requires an explicit mask")
            mask = positions[:, None] >= positions
        phase = (positions[:, None] * self.freq).repeat(1, 2)
        angles = (phase.cos(), phase.sin())
        x = self.embedding(ids)
        cond = None
        if cfg.diffusion:
            angle = sigma[..., None] * self.omega
            cond = self.time(torch.cat((angle.cos(), angle.sin()), -1))
            if latent is not None:
                x = torch.cat(
                    (x[:, :-tail], x[:, -tail:] + self.loophole(latent.detach())), 1
                )

        def stack(layers: nn.ModuleList, state: Tensor) -> Tensor:
            for layer in layers:
                if self.checkpointing and self.training and torch.is_grad_enabled():
                    state = checkpoint(
                        layer, state, cond, mask, angles, use_reentrant=False
                    )
                else:
                    state = layer(state, cond, mask, angles)
            return state

        source = stack(self.prelude, x)
        state = torch.randn_like(source) * cfg.width**-0.5 if cfg.recurrent else source
        previous = None
        reads = checks = 0
        intermediate = []
        for step in range(1, loops + 1):
            if cfg.recurrent:
                delta = F.softplus(self.gate)
                state = torch.exp(
                    -delta * self.log_rate.exp()
                ) * state + delta * self.write(source)
            state = stack(self.core, state)
            probe = policy is not None and step in policy.probes and step < loops
            if step < loops and not (probe or auxiliary):
                continue
            reads += 1
            hidden = stack(self.coda, state)[:, -tail:]
            if latent_only:
                return Output(None, hidden, step, reads, [], 0)
            h = self.norm(hidden)
            if cfg.diffusion:
                shift, scale = self.final_mod(cond[:, -tail:]).chunk(2, -1)
                h = h * (1 + scale) + shift
            logits = self.head(h)
            if step == loops:
                break
            if probe:
                checks += 1
                stop, previous = policy.decide(logits, active, previous)
                if stop:
                    break
            if auxiliary:
                intermediate.append(logits)
        return Output(logits, hidden, step, reads, intermediate, checks)
