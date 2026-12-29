"""Dense forward operation accounting. A multiply-add counts as two FLOPs."""

from minibasil.config import Model


def layers(m: Model, loops: int, reads: int) -> int:
    return m.prelude + m.core * loops + m.coda * reads


def ops(
    m: Model,
    n: int,
    tail: int,
    loops: int,
    reads: int,
    *,
    latent_only: bool = False,
    checks: int = 0,
    metric: str = "",
    feedback: bool = False,
    blocks_only: bool = False,
) -> int:
    d, c, v = m.width, m.cond, m.vocab
    layer = 2 * n * (4 * d * d + 2 * d * m.ffn) + 4 * n * n * d
    # Approximate layernorm, RoPE, residuals, GELU, attention softmax.
    layer += n * (24 * d + 8 * m.ffn + 5 * n * m.heads)
    head = 2 * d * v + 6 * d
    total = 0
    if m.diffusion:
        layer += n * (12 * d * c + 10 * d)
        total += n * (2 * (256 * c + c * c) + 512 + 8 * c)
        head += 4 * c * d + 4 * d
        if feedback:
            total += tail * 7 * d
    if blocks_only:
        return layers(m, loops, reads) * layer
    total += layers(m, loops, reads) * layer
    if m.recurrent:
        total += loops * (n * (2 * d * d + 3 * d) + 6 * d)
    if not latent_only:
        total += reads * tail * head
    if checks:
        total += (
            checks
            * tail
            * ({"entropy": 8, "probability": 6, "stability": 1}[metric] * v + 4)
        )
    return total
