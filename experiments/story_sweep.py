"""Instrumented replay of the one-pass TinyStories experiment. Original objectives only."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import tomllib

import torch

from data.stories import load, WIDTH
from data.tokenize import batch, PAD
from evaluation.stories import training_stats
from experiments.baseline import model_for
from experiments.corruption import optimizer
from experiments.paired_fit import fingerprint
from experiments.stories import validate
from minibasil.runtime import amp, digest, hardware, save_json, seed_all, sync
from training.objectives import objective
from training.train import load_model


def observed_loss(model, ids, valid, family, precision="bf16"):
    """Observe the actual graded stream without changing the RNG, forward or reduction."""
    n = ids.size(1)
    captured = {}

    def observe(module, args, kwargs):
        if not kwargs.get("latent_only", False):
            captured.update(xt=args[0][:, n:], sigma=kwargs["sigma"][:, n:])

    hook = model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        with amp(ids.device.type, precision):
            per, _ = objective(
                model,
                ids,
                valid,
                model.cfg.depth,
                0.9,
                ignore_pad=True,
                denoising_loss=family,
            )
            scored = valid & ids.ne(PAD)
            loss = per.sum() / scored.sum()
    finally:
        hook.remove()
    return loss, per.detach(), captured, scored


def update(model, opt, rows, family, clip):
    x, valid = batch(rows, model.cfg.context, "cuda")
    loss, per, observed, scored = observed_loss(model, x, valid, family)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    time_norm = torch.stack([p.grad.norm() for p in model.time.parameters()]).norm()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), clip, error_if_nonfinite=True
    )
    opt.step()
    changed = scored & (observed["xt"] != x)
    retained = scored & ~changed
    return dict(
        loss=float(loss.detach()),
        grad_norm=float(norm),
        time_grad_norm=float(time_norm),
        changed=int(changed.sum()),
        retained=int(retained.sum()),
        changed_loss=float((per * changed).sum()),
        retained_loss=float((per * retained).sum()),
    )


def run(source: Path, root: Path):
    study = tomllib.loads(Path("configs/story_sweep.toml").read_text())
    baseline = json.loads((source / "ce/protocol.json").read_text())
    cfg = baseline["settings"]
    data_hash = digest(source / "data/manifest.json")
    if (
        data_hash != baseline["manifest"]
        or study["steps"] != 128
        or any(study[k] != cfg[k] for k in ("seed", "clip", "batch"))
        or cfg["batch"] != 8
        or cfg["milestones"] != [32, 64, 128]
        or study["rates"] != [0.0001, 0.0004, 0.0008]
    ):
        raise ValueError("expected the bounded original protocol")
    tok, panels = load(source / "data", ("train", "validation"))
    stats = training_stats(panels["train"])
    rows = [(r["ids"], 8) for r in panels["train"]]
    torch.set_num_threads(2)
    meta = dict(
        study=study,
        settings=cfg,
        initial=baseline["initial"],
        manifest=data_hash,
        hardware=hardware(),
        source_checkpoints={
            k: digest(source / k / "step128.pt") for k in ("ar", "ce", "duo")
        },
    )
    root.mkdir(parents=True, exist_ok=True)
    path = root / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != meta:
            raise ValueError("different study; use a fresh output location")
    else:
        save_json(path, meta)
    for lr in (cfg["lr"], *[r for r in study["rates"] if r != cfg["lr"]]):
        for family in ("ce", "duo"):
            folder = root / f"{family}-{lr}"
            if (folder / "finished.json").exists():
                continue
            folder.mkdir(exist_ok=False)
            model = model_for(family, cfg)
            if (
                fingerprint(model) != baseline["initial"]
                or model.cfg.parameters() != 14896768
            ):
                raise RuntimeError("initialization mismatch")
            opt = optimizer(model, lr)
            logs = []
            elapsed = 0.0
            torch.cuda.reset_peak_memory_stats()
            for i in range(1, study["steps"] + 1):
                model.train()
                seed_all(62000 + i)
                sync("cuda")
                start = perf_counter()
                result = update(
                    model, opt, rows[(i - 1) * 8 : i * 8], family, cfg["clip"]
                )
                sync("cuda")
                elapsed += perf_counter() - start
                logs.append(result)
                if i not in cfg["milestones"]:
                    continue
                save_json(folder / "updates.json", logs)
                if i in (64, 128):
                    torch.save(
                        dict(
                            weights=model.state_dict(),
                            optimizer=opt.state_dict(),
                            family=family,
                            model=asdict(model.cfg),
                            step=i,
                            tokens=i * 8 * WIDTH,
                            lr=lr,
                        ),
                        folder / f"step{i}.pt",
                    )
                metrics = validate(model, tok, family, cfg, panels["validation"], stats)
                save_json(
                    folder / f"curve-{i}.json",
                    dict(
                        step=i,
                        seconds=elapsed,
                        tokens=i * 8 * WIDTH,
                        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                        **metrics,
                    ),
                )
                print(
                    folder.name,
                    i,
                    round(metrics["validation_loss"], 3),
                    metrics["probe"]["half"]["changed"],
                    round(i * 8 * WIDTH / elapsed),
                    "tok/s",
                    flush=True,
                )
            replay = None
            if lr == cfg["lr"]:
                old, _ = load_model(source / family / "step128.pt", "cpu")
                replay = fingerprint(old) == fingerprint(model)
                del old
                if not replay:
                    raise RuntimeError("control failed to reproduce")
            save_json(
                folder / "finished.json",
                dict(sha256=digest(folder / "step128.pt"), replay=replay),
            )
            del model, opt


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("runs/stories"))
    p.add_argument("--root", type=Path, default=Path("runs/story-sweep"))
    a = p.parse_args()
    run(a.source, a.root)
