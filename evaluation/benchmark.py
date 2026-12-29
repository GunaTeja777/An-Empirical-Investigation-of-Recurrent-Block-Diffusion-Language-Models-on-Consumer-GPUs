"""Frozen-policy, matched-prompt evaluation and validation-only threshold search."""

from dataclasses import asdict
import json
from pathlib import Path
import re
import time
import urllib.request

import torch
from tokenizers import Tokenizer

from data.synthetic import read
from data.tokenize import EOS, FINAL, prompt
from minibasil.inference.decode import decode
from minibasil.inference.policy import Policy
from minibasil.runtime import (
    check_data,
    digest,
    hardware,
    precision,
    save_json,
    seed_all,
    sync,
)
from training.train import load_model


def grade(tok: Tokenizer, ids: list[int], answer: str, reasoning: bool) -> dict:
    """Require one final delimiter, a terminated numeric answer and strict string equality."""
    end = bool(ids and ids[-1] == EOS)
    one = ids.count(FINAL) == 1
    idx = ids.index(FINAL) if one else -1
    pred = (
        tok.decode(ids[idx + 1 : -1], skip_special_tokens=False).strip()
        if end and one
        else ""
    )
    trace = tok.decode(ids[:idx], skip_special_tokens=True).strip() if idx > 0 else ""
    complete = bool(
        end
        and one
        and (not reasoning or bool(trace))
        and re.fullmatch(r"-?\d+(?:/\d+|\.\d+)?", pred)
    )
    return dict(
        prediction=pred,
        complete=complete,
        correct=complete and pred == answer,
        output=tok.decode(ids, skip_special_tokens=False),
    )


def gsm8k(root: Path) -> list[dict]:
    """Official OpenAI test file only. No importer for training."""
    path = root / "gsm8k-test.jsonl"
    if not path.exists():
        url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
        with urllib.request.urlopen(url, timeout=60) as response:
            raw = response.read()
        if len(raw.splitlines()) != 1319:
            raise ValueError("invalid GSM8K test split")
        path.write_bytes(raw)
    rows = []
    train = {r["question"].strip().casefold() for r in read(root, "train")}
    for i, line in enumerate(path.read_text(encoding="utf8").splitlines()):
        r = json.loads(line)
        if r["question"].strip().casefold() in train:
            raise ValueError("GSM8K overlap with synthetic training")
        rows.append(
            dict(
                id=f"gsm8k-{i}",
                question=r["question"],
                answer=r["answer"].split("#### ")[-1].replace(",", "").strip(),
                kind="gsm8k",
            )
        )
    if len(rows) != 1319:
        raise ValueError("incomplete test file")
    return rows


def summarize(rows: list[dict]) -> dict:
    def total(name):
        return sum(r[name] for r in rows)

    n = len(rows)
    seconds = total("seconds")
    return dict(
        n=n,
        total_flops=total("flops"),
        total_layers=total("layers"),
        total_tokens=total("tokens"),
        pad_tokens=total("pad_tokens"),
        padding_rate=total("pad_tokens") / max(1, total("tokens")),
        any_pad_rate=sum(r["pad_tokens"] > 0 for r in rows) / n,
        eos_rate=total("eos") / n,
        total_seconds=seconds,
        accuracy=total("correct") / n,
        completion=total("complete") / n,
        loops=total("loops") / max(1, total("passes")),
        layers=total("layers") / n,
        reads=total("reads") / n,
        checks=total("checks") / n,
        passes=total("passes") / n,
        tokens_s=total("tokens") / seconds,
        latency_ms=seconds * 1000 / n,
        correct_min=total("correct") * 60 / seconds,
        flops=total("flops") / n,
        probe_flops=total("probe_flops") / n,
        overflow=total("overflow"),
    )


def policies() -> dict[str, Policy]:
    options = {}
    for metric, thresholds in [
        ("entropy", (0.01, 0.10, 0.4, 0.8)),
        ("probability", (0.05, 0.3, 0.7, 0.95)),
        ("stability", (0.5, 0.875, 1.0)),
    ]:
        for threshold in thresholds:
            for probes in (
                [(1, 2, 3), (1, 2)]
                if metric == "stability"
                else [(1, 2, 3), (1,), (2,)]
            ):
                name = f"{metric}:{threshold}:" + ",".join(map(str, probes))
                options[name] = Policy(metric, threshold, probes)
    return options


def choose(scores: dict) -> str:
    baseline = scores["fixed-4"]
    acceptable = [
        k
        for k in scores
        if k != "fixed-4" and scores[k]["accuracy"] >= baseline["accuracy"] - 0.02
    ]
    return (
        min(acceptable, key=lambda k: (scores[k]["flops"], -scores[k]["accuracy"], k))
        if acceptable
        else "fixed-4"
    )


def benchmark(
    checkpoint: Path,
    data: Path,
    out: Path,
    device: str,
    split: str,
    limit: int,
    budget: int,
    reasoning: bool,
    commit: int = 1,
    calibrate: bool = False,
    policy_file: Path | None = None,
    fast: bool = False,
    pilot: bool = False,
) -> dict:
    if calibrate and split != "validation":
        raise ValueError("threshold fitting is validation only")
    model, state = load_model(checkpoint, device)
    m = model.cfg
    mode = precision(device, state["train"]["precision"])
    fingerprint = check_data(data, "train" if split == "gsm8k" else split)
    if fingerprint != state["data"]:
        raise ValueError("changed data after training")
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    examples = gsm8k(data) if split == "gsm8k" else read(data, split)
    if limit < 0:
        raise ValueError("negative sample limit")
    if limit:
        examples = examples[:limit]
    if not examples or budget <= 0 or budget % m.block or budget >= m.context:
        raise ValueError("invalid examples or generation budget")
    seed = state["train"]["seed"]
    binding = dict(
        checkpoint=digest(checkpoint),
        data=fingerprint,
        budget=budget,
        reasoning=reasoning,
        commit=commit,
        precision=mode,
    )
    modes = {f"fixed-{i}": (i, None) for i in range(1, m.depth + 1)}
    if calibrate:
        if m.family != "mini":
            raise ValueError("calibration requires MiniBasil")
        grid = policies()
        if pilot:
            # Predeclared pilot subset: two thresholds per metric, sparse probes.
            names = (
                "entropy:0.4:1",
                "entropy:0.8:1,2,3",
                "probability:0.3:2",
                "probability:0.7:1,2,3",
                "stability:0.875:1,2",
                "stability:1.0:1,2,3",
            )
            grid = {name: grid[name] for name in names}
        elif fast:
            grid = {
                k: v
                for k, v in grid.items()
                if v.probes == (1, 2, 3) and v.threshold in (0.01, 0.05, 0.5)
            }
        modes = {"fixed-4": (4, None), **{k: (4, v) for k, v in grid.items()}}
    elif policy_file:
        lock = json.loads(policy_file.read_text())
        if lock["binding"] != binding or lock["split"] != "validation":
            raise ValueError("policy checkpoint or generation settings mismatch")
        p = lock["policy"]
        modes["adaptive"] = (4, Policy(**p) if p else None)
    out.mkdir(exist_ok=True, parents=True)
    scores = {}
    meta = dict(
        binding=binding,
        seed=seed,
        split=split,
        hardware=hardware(),
        family=m.family,
        parameters=m.parameters(),
        train_flops=state.get("prior_flops", 0) + state["flops"],
        training_gpu_hours=state.get("prior_gpu_hours", 0)
        + (state["seconds"] / 3600 if state["device"] == "cuda" else 0),
        gsm8k_sha256=digest(data / "gsm8k-test.jsonl") if split == "gsm8k" else None,
    )
    if policy_file and not calibrate:
        meta["selection"] = lock["selected"]
    if not calibrate and (out / "adaptive.json").exists() and "adaptive" not in modes:
        raise FileExistsError(
            "use a fresh result directory to avoid stale adaptive rows"
        )
    for name, (depth, policy) in modes.items():
        # Warm allocator, AMP casts and selected execution path outside timing.
        seed_all(seed)
        decode(model, [0] * m.block, m.block, depth, mode, policy, commit)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        rows = []
        for r in examples:
            seed_all((seed + int.from_bytes(r["id"].encode(), "little")) % (2**63 - 1))
            sync(device)
            start = time.perf_counter()
            prefix = prompt(tok, r, m.block, reasoning)
            overflow = len(prefix) + budget > m.context
            if overflow:
                # No silent truncation or selective denominator.
                from minibasil.inference.decode import Stats

                ids, stats = (
                    [],
                    dict(
                        **asdict(Stats()),
                        tokens=0,
                        seconds=0.0,
                        pad_tokens=0,
                        eos=False,
                    ),
                )
            else:
                ids, stats = decode(model, prefix, budget, depth, mode, policy, commit)
            result = grade(tok, ids, r["answer"], reasoning)
            stats["decoder_seconds"] = stats["seconds"]
            stats["seconds"] = time.perf_counter() - start
            rows.append(
                dict(
                    id=r["id"],
                    question=r["question"],
                    kind=r["kind"],
                    answer=r["answer"],
                    overflow=overflow,
                    **result,
                    **stats,
                )
            )
        summary = summarize(rows)
        summary["peak_mib"] = (
            torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None
        )
        scores[name] = summary
        if not calibrate:
            save_json(
                out / f"{name}.json",
                dict(**meta, mode=name, summary=summary, rows=rows),
            )
    if calibrate:
        winner = choose(scores)
        save_json(
            out / "policy.json",
            dict(
                **meta,
                selected=winner,
                policy=asdict(grid[winner]) if winner in grid else None,
                candidates=scores,
            ),
        )
    save_json(out / "scores.json", scores)
    return scores
