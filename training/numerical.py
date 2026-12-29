"""Diagnostic CE with an isolated prompt-only scalar head. No decoder dependency."""

from dataclasses import dataclass
import statistics

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from data.tokenize import prompt, REPLY
from minibasil.modeling.network import Transformer


@dataclass(frozen=True)
class Scaling:
    mean: float
    std: float

    @classmethod
    def from_train(cls, rows: list[dict]) -> "Scaling":
        if not rows or any(r["split"] != "train" for r in rows):
            raise ValueError("training targets only")
        values = [int(r["answer"]) for r in rows]
        std = statistics.pstdev(values)
        if std == 0:
            raise ValueError("constant targets")
        return cls(statistics.mean(values), std)

    def normalize(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.std

    def restore(self, z: Tensor) -> Tensor:
        return self.std * z + self.mean


def inputs(tok: Tokenizer, rows: list[dict], device: str) -> tuple[Tensor, Tensor]:
    """Only question strings reach prompt(); no response IDs, latents or labels."""
    ids = [prompt(tok, {"question": row["question"]}, 8, False) for row in rows]
    digits = {tok.token_to_id(str(i)) for i in range(10)}
    slots = [[i for i, v in enumerate(x) if v in digits] for x in ids]
    if any(len(x) != 16 or x[-1] != REPLY or len(s) != 2 for x, s in zip(ids, slots)):
        raise ValueError("expected aligned single-digit prompts")
    return torch.tensor(ids, device=device), torch.tensor(slots, device=device)


class NumericalHead(nn.Linear):
    def __init__(self, width: int):
        super().__init__(2 * width, 1)

    def forward(
        self, model: Transformer, ids: Tensor, slots: Tensor, *, joint: bool
    ) -> Tensor:
        # Deliberately a fresh pass with clean prefix only. Never reuse CE activations.
        with torch.set_grad_enabled(torch.is_grad_enabled() and joint):
            block = torch.arange(ids.size(1), device=ids.device) // model.cfg.block
            state = model(
                ids,
                loops=model.cfg.depth,
                tail=ids.size(1),
                latent_only=True,
                mask=block[:, None] >= block,
                sigma=torch.zeros_like(ids, dtype=torch.float32),
            ).latent
            selected = state.gather(1, slots[..., None].expand(-1, -1, state.size(-1)))
            features = F.layer_norm(selected.float(), (state.size(-1),)).flatten(1)
        return super().forward(features).float().squeeze(-1)
