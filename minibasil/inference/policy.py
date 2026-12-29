from dataclasses import dataclass
import math
from torch import Tensor


@dataclass(frozen=True)
class Policy:
    metric: str
    threshold: float
    probes: tuple[int, ...] = (1, 2, 3)

    def decide(
        self, logits: Tensor, active: Tensor, previous: Tensor | None
    ) -> tuple[bool, Tensor | None]:
        """One live block per call. Score only still-uncommitted positions."""
        if self.metric == "stability":
            pred = logits.argmax(-1)
            if previous is None:
                return False, pred
            values = (pred == previous).float()
        elif self.metric == "probability":
            values = logits.float().softmax(-1).amax(-1)
        elif self.metric == "entropy":
            logp = logits.float().log_softmax(-1)
            values = 1 + (logp.exp() * logp).sum(-1) / math.log(logits.size(-1))
        else:
            raise ValueError(self.metric)
        score = (values * active).sum() / active.sum()
        return bool(score >= self.threshold), None
