"""Audit the smoke failure and require genuine free decoding before the pilot."""

from collections import Counter
import argparse
from pathlib import Path
import time
import torch
from tokenizers import Tokenizer
from data.synthetic import problem, read
from data.tokenize import encode, batch, prompt, PAD, EOS, FINAL
from evaluation.benchmark import grade
from minibasil.config import config
from minibasil.inference.decode import decode
from minibasil.modeling.network import Transformer
from minibasil.runtime import seed_all, amp, save_json, precision, hardware, check_data
from training.train import load_model
from training.objectives import objective


def distribution(tok, rows, stage):
    pairs = [encode(tok, r, 8, stage) for r in rows]
    counts = Counter(t for ids, s in pairs for t in ids[s:])
    total = counts.total()
    assert counts[EOS] == counts[FINAL] == len(rows)
    return dict(
        rows=len(rows),
        aligned=sum(len(x) for x, _ in pairs),
        targets=total,
        scored_without_pad=total - counts[PAD],
        pad_fraction=counts[PAD] / total,
        eos_count=counts[EOS],
        top={tok.id_to_token(t): n for t, n in counts.most_common(12)},
    )


def audit(root: Path, device: str, out: Path):
    data = root / "data"
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    model, state = load_model(root / "fit/last.pt", device)
    assert check_data(data, "train", "validation") == state["data"]
    train = read(data, "train")
    stats = {stage: distribution(tok, train, stage) for stage in ("pretrain", "sft")}
    examples = []
    for r in read(data, "validation")[:3]:
        seed_all((42 + int.from_bytes(r["id"].encode(), "little")) % (2**63 - 1))
        prefix = prompt(tok, r, 8, False)
        observed = []

        def observe(ids, active, latent, remaining, logits, choice):
            pred = logits.softmax(-1)
            observed.append(
                dict(
                    open=remaining,
                    top=pred.argmax(-1)[active].tolist(),
                    pad=float(pred[..., PAD][active].mean()),
                    eos=float(pred[..., EOS][active].mean()),
                    final=float(pred[..., FINAL][active].mean()),
                    committed=choice[0].tolist(),
                )
            )

        ids, _ = decode(
            model, prefix, 16, 4, precision(device, "auto"), commit=2, observe=observe
        )
        examples.append(
            dict(
                question=r["question"],
                output=tok.decode(ids, skip_special_tokens=False),
                passes=observed,
            )
        )
    save_json(out / "audit.json", dict(distribution=stats, examples=examples))
    print(ascii(stats), ascii(examples[0]), flush=True)


def overfit(root: Path, device: str, out: Path, steps: int):
    tok = Tokenizer.from_file(str(root / "data/tokenizer.json"))
    rows = [
        dict(problem("add", a, b, 1, 1), reasoning=False) for a, b in [(2, 3), (3, 4)]
    ]
    pairs = [encode(tok, r, 8, "sft") for r in rows]
    assert len({s for _, s in pairs}) == 1
    seed_all(321)
    m, _ = config("configs/mini.toml")
    model = Transformer(m).to(device)
    mode = precision(device, "auto")
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=0.0007,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        foreach=False,
    )
    x, valid = batch(pairs * 8, m.context, device)
    scored = valid & x.ne(PAD)
    assert scored.sum() == 48 and torch.all(scored[x == EOS])
    info = hardware()
    log = []
    start = time.perf_counter()
    for step in range(1, steps + 1):
        seed_all(10000 + step)
        model.train()
        opt.zero_grad(set_to_none=True)
        with amp(device, mode):
            per, _ = objective(
                model, x, valid, (step - 1) % 4 + 1, 0.9, ignore_pad=True
            )
            loss = per.sum() / scored.sum()
        if step == 1:
            assert not per[~scored].count_nonzero() and per[x == EOS].sum() > 0
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 25 == 0 or step == 1:
            checks = []
            for seed in [91, 92, 93]:
                for r in rows:
                    seed_all(seed)
                    ids, _ = decode(
                        model, prompt(tok, r, m.block, False), 8, 4, mode, commit=1
                    )
                    checks.append(
                        dict(
                            seed=seed,
                            question=r["question"],
                            answer=r["answer"],
                            **grade(tok, ids, r["answer"], False),
                        )
                    )
            passed = all(
                item["correct"]
                and item["output"] == "<final>" + item["answer"] + "<eos>"
                for item in checks
            )
            log.append(
                dict(
                    step=step,
                    loss=float(loss.detach()),
                    checks=checks,
                    elapsed=time.perf_counter() - start,
                )
            )
            print(
                step,
                log[-1]["loss"],
                [ascii(r["output"]) for r in checks],
                log[-1]["elapsed"],
                flush=True,
            )
            save_json(
                out / "overfit.json", dict(passed=passed, hardware=info, history=log)
            )
            if passed:
                return
    raise RuntimeError("overfit criterion not met")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/verified"))
    p.add_argument("--out", type=Path, default=Path("runs/pilot-check"))
    p.add_argument("--steps", type=int, default=500)
    args = p.parse_args()
    torch.set_num_threads(2)
    audit(args.root, "cuda", args.out)
    overfit(args.root, "cuda", args.out, args.steps)
