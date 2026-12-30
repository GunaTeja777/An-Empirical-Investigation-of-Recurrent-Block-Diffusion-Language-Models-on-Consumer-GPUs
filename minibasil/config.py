from dataclasses import dataclass
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class Model:
    width: int = 384
    heads: int = 6
    ffn: int = 1536
    cond: int = 64
    vocab: int = 4096
    context: int = 256
    block: int = 8
    prelude: int = 1
    core: int = 2
    coda: int = 3
    loops: int = 4
    family: str = "mini"

    def __post_init__(self):
        if (
            min(
                self.width,
                self.heads,
                self.cond,
                self.context,
                self.block,
                self.ffn,
                self.loops,
                self.core,
            )
            < 1
            or self.vocab != 4096
        ):
            raise ValueError("invalid model dimensions or tokenizer vocabulary")
        if (
            self.width % (2 * self.heads)
            or self.context % self.block
            or self.family not in ("mini", "ar", "loop-ar", "diffusion")
        ):
            raise ValueError("invalid head size, block size or family")

    @property
    def diffusion(self) -> bool:
        return self.family in ("mini", "diffusion")

    @property
    def recurrent(self) -> bool:
        return self.family in ("mini", "loop-ar")

    @property
    def depth(self) -> int:
        return self.loops if self.recurrent else 1

    def parameters(self) -> int:
        d, f, c = self.width, self.ffn, self.cond
        layers = self.prelude + self.core + self.coda
        total = 2 * d * self.vocab + d + layers * (4 * d * d + 2 * d * f + f + 3 * d)
        if self.diffusion:
            total += (6 * layers + 2) * d * (c + 1) + (258 + c) * c + d
        if self.recurrent:
            total += d * d + 2 * d
        return total


@dataclass
class Train:
    batch: int = 2
    accum: int = 1
    tokens: int = 1024
    lr: float = 0.0003
    checkpointing: bool = False
    validate_every: int = 10
    self_cond: float = 0.9
    auxiliary: float = 0.0
    fixed: int = 0
    seed: int = 42
    stage: str = "pretrain"
    precision: str = "auto"
    flops: float = 0.0
    ignore_pad: bool = False
    checkpoint_tokens: int = 0
    timestep_sampler: str = "independent"


def config(path: str | Path) -> tuple[Model, Train]:
    obj = tomllib.loads(Path(path).read_text(encoding="utf8"))
    return Model(**obj["model"]), Train(**obj["train"])
