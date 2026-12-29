"""Ordered scoring of canonical decimals using unmodified native token logits."""

import torch
from torch import Tensor, nn
from tokenizers import Tokenizer
from data.tokenize import FINAL, EOS, prompt
from minibasil.inference.decode import live_inputs
from minibasil.modeling.network import Transformer


class DecimalScore(nn.Module):
    """One-block nonnegative integers, no leading zeros, positions after EOS marginalized."""

    def __init__(
        self, digits: list[int], places: int = 2, validity_weight: float = 0.05
    ):
        super().__init__()
        if (
            not 1 <= places <= 3
            or len(set(digits)) != 10
            or len(digits) != 10
            or {FINAL, EOS}.intersection(digits)
        ):
            raise ValueError("need ten distinct digit IDs and 1-3 places")
        self.validity_weight = validity_weight
        paths = [
            [FINAL, *[digits[int(c)] for c in str(i)], EOS] for i in range(10**places)
        ]
        self.register_buffer(
            "paths", torch.tensor([p + [-1] * (places + 2 - len(p)) for p in paths])
        )
        self.register_buffer("thresholds", torch.arange(len(paths) - 1))

    def distribution(self, logits: Tensor) -> tuple[Tensor, Tensor]:
        """Return conditional probabilities in numeric order and log total valid mass."""
        n = self.paths.size(1)
        if logits.size(1) < n:
            raise ValueError("insufficient space for FINAL, digits and EOS")
        z = logits[:, :n]
        logp = (z if z.dtype == torch.float64 else z.float()).log_softmax(-1)
        index = self.paths.T.unsqueeze(0).expand(len(z), -1, -1)
        score = logp.gather(2, index.clamp_min(0)).masked_fill(index < 0, 0.0).sum(1)
        return score.softmax(-1), score.logsumexp(-1)

    def forward(self, logits: Tensor, target: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # Discrete CRPS: squared CDF error over all integer decision boundaries.
        # Matrix product avoids non-deterministic CUDA floating-point cumsum.
        if (
            target.shape != (len(logits),)
            or target.dtype != torch.long
            or not ((target >= 0) & (target < len(self.paths))).all()
        ):
            raise ValueError("one in-domain integer target per example required")
        probs, log_mass = self.distribution(logits)
        k = self.thresholds
        cdf = probs[:, :-1] @ (k[:, None] <= k).to(probs.dtype)
        crps = (cdf - (target[:, None] <= k).to(probs.dtype)).square().mean()
        invalid = -log_mass.mean()
        return crps + self.validity_weight * invalid, crps, invalid


def start_logits(model: Transformer, tok: Tokenizer, questions: list[str]) -> Tensor:
    """Exact native first denoising pass. No reply, gold length, padding mask or teacher."""
    m = model.cfg
    prefixes = [prompt(tok, {"question": q}, m.block, False) for q in questions]
    device = next(model.parameters()).device
    x = torch.tensor(prefixes, device=device)
    initial = torch.randint(m.vocab, (len(x), m.block), device=device)
    ids = torch.cat([x, initial], dim=1)
    return model(ids, loops=m.depth, **live_inputs(ids, m.block, m.block)).logits
