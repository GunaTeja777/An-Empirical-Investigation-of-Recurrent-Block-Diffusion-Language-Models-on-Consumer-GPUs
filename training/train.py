"""Single-device, deterministic optimizer-step checkpoints."""

from dataclasses import asdict
import json
from pathlib import Path
import random
import time
from typing import Callable
from collections import defaultdict

import torch
from tokenizers import Tokenizer

from data.synthetic import read, verify
from data.tokenize import encode, batch, PAD
from minibasil.config import Model, Train
from minibasil.modeling.network import Transformer
from minibasil.runtime import (
    amp,
    check_data,
    hardware,
    precision,
    save_json,
    seed_all,
    sync,
)
from training.objectives import objective


def load_model(path: Path, device: str) -> tuple[Transformer, dict]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Transformer(Model(**state["model"]))
    model.load_state_dict(state.pop("weights"))
    state.pop("optimizer", None)
    return model.to(device).eval(), state


class TokenBoundary:
    """Draw ordinary batches except near a checkpoint, where whole rows must fit."""

    def __init__(self, rows, interval: int):
        self.rows = rows
        self.buckets = defaultdict(list)
        for row in rows:
            self.buckets[len(row[0])].append(row)
        # Reachability, not truncation or artificial padding, makes checkpoints exact.
        self.possible = bytearray(interval + 1)
        self.possible[0] = 1
        for n in range(1, interval + 1):
            self.possible[n] = any(
                n >= k and self.possible[n - k] for k in self.buckets
            )
        if not self.possible[interval]:
            raise ValueError("checkpoint interval cannot be tiled by whole examples")

    def draw(self, remaining: int, size: int):
        rows = []
        for _ in range(size):
            if not remaining:
                break
            row = random.choice(self.rows)
            length = len(row[0])
            if length > remaining or not self.possible[remaining - length]:
                legal = [
                    k
                    for k in self.buckets
                    if k <= remaining and self.possible[remaining - k]
                ]
                length = random.choice(legal)
                row = random.choice(self.buckets[length])
            rows.append(row)
            remaining -= length
        return rows


def scored_count(pair, causal: bool, ignore_pad: bool) -> int:
    ids, start = pair
    start = max(start, int(causal))
    return len(ids) - start - (ids[start:].count(PAD) if ignore_pad else 0)


def train(
    m: Model,
    c: Train,
    data: Path,
    out: Path,
    device: str,
    *,
    resume: bool = False,
    init: Path | None = None,
    on_checkpoint: Callable[[Transformer, dict, Path], None] | None = None,
) -> dict:
    if (
        min(c.batch, c.accum, c.tokens, c.validate_every) < 1
        or c.fixed not in range(m.depth + 1)
        or not 0 <= c.self_cond <= 1
        or c.auxiliary < 0
        or c.timestep_sampler not in ("independent", "stratified")
    ):
        raise ValueError("invalid training settings")
    if c.stage not in ("pretrain", "sft", "short") or (resume and init):
        raise ValueError("invalid stage or initialization")
    seed_all(c.seed)
    out.mkdir(exist_ok=True, parents=True)
    path = out / "last.pt"
    if not resume and path.exists():
        raise FileExistsError("choose a new run directory or --resume")
    fingerprint = check_data(data, "train", "validation")
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))

    def prepare(split):
        examples = read(data, split)
        if c.stage == "short" and not all(map(verify, examples)):
            raise ValueError("unverified solution")
        return [encode(tok, r, m.block, c.stage) for r in examples]

    if c.checkpoint_tokens and (
        c.checkpoint_tokens < 0 or c.flops or c.tokens % c.checkpoint_tokens
    ):
        raise ValueError(
            "exact token checkpoints require whole intervals and a token budget"
        )
    rows = prepare("train")
    boundary = TokenBoundary(rows, c.checkpoint_tokens) if c.checkpoint_tokens else None
    val = prepare("validation")
    model = Transformer(m, c.checkpointing).to(device)
    groups = [
        {
            "params": [
                p
                for p in model.parameters()
                if (p.ndim >= 2 and p is not model.embedding.weight) == decay
            ],
            "weight_decay": 0.1 if decay else 0.0,
        }
        for decay in (False, True)
    ]
    opt = torch.optim.AdamW(groups, lr=c.lr, betas=(0.9, 0.95), foreach=False)
    mode = precision(device, c.precision)
    scaler = torch.amp.GradScaler(device, enabled=mode == "fp16")
    step = seen = work = 0
    elapsed = 0.0
    prior_tokens = 0
    prior_flops = 0
    prior_hours = 0.0
    origin = None
    supervised = 0
    if resume or init:
        state = torch.load(
            path if resume else init, map_location="cpu", weights_only=True
        )
        if state["model"] != asdict(m) or state["data"] != fingerprint:
            raise ValueError("checkpoint model or dataset mismatch")
        model.load_state_dict(state["weights"])
        prior_tokens = state.get("prior_tokens", 0)
        prior_flops = state.get("prior_flops", 0)
        prior_hours = state.get("prior_gpu_hours", 0.0)
        origin = state.get("initialized_from")
        if init:
            prior_tokens += state["tokens"]
            prior_flops += state["flops"]
            prior_hours += state["seconds"] / 3600 if state["device"] == "cuda" else 0.0
            origin = str(init)
        if resume:
            if state["device"] != device or state["precision"] != mode:
                raise ValueError(
                    "resume requires the original device type and precision"
                )

            for k, v in asdict(c).items():
                if (
                    k not in ("tokens", "flops")
                    and state["train"].get(k, getattr(Train(), k)) != v
                ):
                    raise ValueError(f"resume mismatch: {k}")
            supervised = state.get("supervised_tokens", 0)
            opt.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            step, seen, work, elapsed = (
                state[k] for k in ("step", "tokens", "flops", "seconds")
            )
        del state
    meta = dict(
        model=asdict(m),
        train=asdict(c),
        data=fingerprint,
        parameters=m.parameters(),
        device=device,
        precision=mode,
        hardware=hardware(),
        initialized_from=origin,
        prior_tokens=prior_tokens,
        prior_flops=prior_flops,
        prior_gpu_hours=prior_hours,
    )
    save_json(out / "config.json", meta)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def finished():
        return work >= c.flops if c.flops > 0 else seen >= c.tokens

    if finished():
        return json.loads((out / "summary.json").read_text())
    while not finished():
        # No hidden sampler state: step and seed reconstruct all draws on resume.
        seed_all(
            (
                c.seed * 1_000_000_007
                + step
                + 100_000_000 * ("pretrain", "sft", "short").index(c.stage)
            )
            % (2**63 - 1)
        )
        model.train()
        sync(device)
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        total = 0.0
        count = 0
        depths = []
        if boundary:
            left = c.checkpoint_tokens - seen % c.checkpoint_tokens
            selected = boundary.draw(left, c.batch * c.accum)
            micro = [
                selected[i : i + c.batch] for i in range(0, len(selected), c.batch)
            ]
        else:
            micro = [random.choices(rows, k=c.batch) for _ in range(c.accum)]
        scored = sum(
            scored_count(pair, not m.diffusion, c.ignore_pad)
            for part in micro
            for pair in part
        )
        if not scored:
            raise ValueError("empty target batch")
        supervised += scored
        for part in micro:
            ids, valid = batch(part, m.context, device)
            count += sum(len(x) for x, _ in part)
            loops = c.fixed or random.randint(1, m.depth)
            depths.append(loops)
            with amp(device, mode):
                losses, cost = objective(
                    model,
                    ids,
                    valid,
                    loops,
                    c.self_cond,
                    c.auxiliary,
                    ignore_pad=c.ignore_pad,
                    timestep_sampler=c.timestep_sampler,
                )
                loss = losses.sum() / scored
            scaler.scale(loss).backward()
            total = total + loss.detach()
            work += cost
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled()
        )
        scaler.step(opt)
        scaler.update()
        sync(device)
        duration = time.perf_counter() - start
        elapsed += duration
        step += 1
        seen += count
        record = dict(
            step=step,
            tokens=seen,
            flops=work,
            loss=float(total),
            grad_norm=float(norm),
            loops=depths,
            seconds=elapsed,
            step_seconds=duration,
            step_tokens=count,
            supervised_tokens=supervised,
            tokens_s=seen / elapsed,
            gpu_hours=elapsed / 3600 if device == "cuda" else 0.0,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20
            if device == "cuda"
            else None,
        )
        if not torch.isfinite(total):
            raise FloatingPointError(record)
        milestone = bool(boundary and seen % c.checkpoint_tokens == 0)
        save = (
            finished() or milestone or (not boundary and step % c.validate_every == 0)
        )
        if save:
            model.eval()
            seed_all(10_000_000)
            summed = denom = 0
            with torch.no_grad(), amp(device, mode):
                for i in range(0, min(len(val), 4 * c.batch), c.batch):
                    x, mask = batch(val[i : i + c.batch], m.context, device)
                    losses, _ = objective(
                        model,
                        x,
                        mask,
                        c.fixed or m.depth,
                        float(c.self_cond > 0),
                        ignore_pad=c.ignore_pad,
                        timestep_sampler=c.timestep_sampler,
                    )
                    summed += float(losses.sum())
                    denom += sum(
                        scored_count(pair, not m.diffusion, c.ignore_pad)
                        for pair in val[i : i + c.batch]
                    )
            record["validation_loss"] = summed / denom
            tmp = path.with_suffix(".tmp")
            torch.save(
                dict(
                    **meta,
                    weights=model.state_dict(),
                    optimizer=opt.state_dict(),
                    scaler=scaler.state_dict(),
                    step=step,
                    tokens=seen,
                    supervised_tokens=supervised,
                    flops=work,
                    seconds=elapsed,
                ),
                tmp,
            )
            tmp.replace(path)
            if milestone:
                snapshot = out / f"tokens-{prior_tokens + seen:07d}.pt"
                snapshot.hardlink_to(path)
                if on_checkpoint:
                    on_checkpoint(model, record, snapshot)
            save_json(out / "summary.json", record)
        with (out / "train.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(record) + "\n")
        if save or (boundary and step % c.validate_every == 0):
            print(json.dumps(record), flush=True)
    return record
