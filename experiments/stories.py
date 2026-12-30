"""Single-pass TinyStories objective comparison; no threshold tuning or test access."""

import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import mean
import time
import tomllib

import torch
from data.stories import load, WIDTH, SIZES
from evaluation.stories import generations, next_block, ready, training_stats
from experiments.baseline import model_for, scalar_loss
from experiments.corruption import optimizer, step
from experiments.paired_fit import fingerprint
from minibasil.runtime import digest, hardware, save_json, seed_all, sync


@torch.no_grad()
def validate(net, tok, family, c, rows, stats):
    net.eval()
    seed_all(480)
    val = [(r["ids"], 8) for r in rows]
    losses = [
        float(scalar_loss(net, val[i : i + 8], family)) for i in range(0, len(val), 8)
    ]
    panel = torch.tensor([r["ids"] for r in rows], device="cuda")
    probe = next_block(net, panel, stats[0], c["prefix"])
    generation = generations(
        net, tok, rows[: c["generations"]], stats[1], c, net.cfg.depth
    )
    return dict(validation_loss=mean(losses), probe=probe, generation=generation)


def train(root: Path, families: list[str]) -> None:
    c = tomllib.loads(Path("configs/stories.toml").read_text())
    b = c["batch"]
    if (
        c["milestones"][-1] * b != SIZES["train"]
        or c["milestones"] != [32, 64, 128]
        or c["prefix"] != 32
        or c["continuation"] != 24
        or not 1 <= c["generations"] <= 64
    ):
        raise ValueError("one-pass study only")
    torch.set_num_threads(2)
    tok, panels = load(root / "data", ("train", "validation"))
    stats = training_stats(panels["train"])
    examples = [(r["ids"], 8) for r in panels["train"]]
    device = hardware()
    for family in families:
        folder = root / family
        folder.mkdir(exist_ok=False)
        net = model_for(family, c)
        initial = fingerprint(net)
        opt = optimizer(net, c["lr"])
        save_json(
            folder / "protocol.json",
            dict(
                family=family,
                settings=c,
                hardware=device,
                manifest=digest(root / "data/manifest.json"),
                parameters=net.cfg.parameters(),
                initial=initial,
            ),
        )
        elapsed = 0.0
        logs = []
        torch.cuda.reset_peak_memory_stats()
        for i in range(1, c["milestones"][-1] + 1):
            net.train()
            seed_all(62000 + i)
            sync("cuda")
            start = time.perf_counter()
            loss = scalar_loss(net, examples[(i - 1) * b : i * b], family)
            logs.append(step(net, opt, loss, c["clip"]))
            sync("cuda")
            elapsed += time.perf_counter() - start
            if i not in c["milestones"]:
                continue
            metrics = validate(net, tok, family, c, panels["validation"], stats)
            info = dict(
                step=i,
                tokens=i * b * WIDTH,
                targets=i * b * (WIDTH - 8),
                seconds=elapsed,
                tokens_s=i * b * WIDTH / elapsed,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                train_loss=mean(x["loss"] for x in logs),
                clipped=sum(x["grad_norm"] > c["clip"] for x in logs),
                window=len(logs),
                passes_gate=ready(metrics),
                **metrics,
            )
            save_json(folder / f"curve-{i}.json", info)
            print(
                family,
                i,
                "loss",
                round(info["validation_loss"], 3),
                "speed",
                round(info["tokens_s"]),
                "quality",
                info["generation"]["quality"],
                "gate",
                info["passes_gate"],
                flush=True,
            )
            logs.clear()
        torch.save(
            dict(
                model=asdict(net.cfg),
                weights=net.state_dict(),
                optimizer=opt.state_dict(),
                step=i,
                tokens=info["tokens"],
                family=family,
            ),
            folder / "step128.pt",
        )
        del net, opt, loss


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/stories"))
    p.add_argument("--family", choices=("ar", "ce", "duo"))
    args = p.parse_args()
    train(args.root, [args.family] if args.family else ["ar", "ce", "duo"])
