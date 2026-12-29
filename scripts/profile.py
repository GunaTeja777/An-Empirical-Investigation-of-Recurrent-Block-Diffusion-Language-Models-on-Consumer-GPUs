"""Bounded full-size verification: short real-data run plus one max-context stress step."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from data.synthetic import generate
from minibasil.config import config
from minibasil.modeling.network import Transformer
from minibasil.runtime import hardware, precision, amp, save_json, seed_all, sync
from training.objectives import objective
from training.train import train


def profile(out: Path, device: str, estimate: int):
    m, c = config("configs/mini.toml")
    data = out / "data"
    generate(data, 512, 18)
    stats = train(m, replace(c, tokens=4096), data, out / "fit", device)
    rows = [json.loads(x) for x in (out / "fit/train.jsonl").read_text().splitlines()][
        2:
    ]
    rate = sum(r["step_tokens"] for r in rows) / sum(r["step_seconds"] for r in rows)
    seed_all(c.seed)
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model = Transformer(m, True).to(device)
    opt = torch.optim.AdamW(model.parameters(), foreach=False)
    ids = torch.randint(m.vocab, (c.batch, m.context), device=device)
    with amp(device, precision(device, c.precision)):
        losses, _ = objective(
            model, ids, torch.ones_like(ids, dtype=torch.bool), 4, 0.9
        )
    losses.mean().backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    sync(device)
    result = dict(
        hardware=hardware(),
        parameters=m.parameters(),
        measured=stats,
        warm_steps=len(rows),
        warm_tokens_s=rate,
        projected_tokens=estimate,
        projected_hours=estimate / rate / 3600,
        max_context=m.context,
        stress_loss=float(losses.detach().mean()),
        stress_peak_mib=torch.cuda.max_memory_allocated() / 2**20
        if device == "cuda"
        else None,
    )
    save_json(out / "profile.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/profile"))
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--estimate",
        type=int,
        default=100_000_000,
        help="projection only; does not set the run length",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    profile(args.out, args.device, args.estimate)
