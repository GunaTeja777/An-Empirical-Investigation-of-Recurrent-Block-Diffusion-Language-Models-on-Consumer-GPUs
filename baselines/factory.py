from dataclasses import replace
from minibasil.config import Model


def control(target: Model, family: str, match: str = "parameters") -> Model:
    """Adjust only FFN width to the nearest parameter count; no dummy weights."""
    cfg = replace(target, family=family)
    if match == "parameters":
        one = replace(cfg, ffn=cfg.ffn + 1).parameters() - cfg.parameters()
        cfg = replace(
            cfg, ffn=cfg.ffn + round((target.parameters() - cfg.parameters()) / one)
        )
    elif match != "compute":
        raise ValueError(match)
    return cfg
