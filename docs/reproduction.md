# Reproduction guide · training and evaluation

[Project overview](../README.md) · [Installation](../README.md#install-and-verify) · [Final study](duo_final.md) · [Research manuscript](manuscript.md)

These are the original **opt-in** experiment recipes, not a sequence required to run the exported model. Run commands from the repository root. The study is closed. Training examples below perform optimizer updates; use new output paths and never reuse archived roots for new fits. For **inference without training**, follow the [release guide](../README.md#load-the-final-model). The arithmetic and story BPEs are not interchangeable.

## Reconstructing the TinyStories lineage

The final release is not the arithmetic checkpoint. For historical replay the drivers require the preceding saved protocols, tokenizers, data and checkpoint hashes, not just the final weights. Preserve canonical paths in an isolated replica. Follow each report's command section, specifying fresh replica paths where supported.

1. [Initial comparison and dataset](stories.md) → [learning-rate sweep](story_sweep.md) → [stratification checks and 1M pilots](story_pilot.md).
2. [Order and oracle diagnostics](story_decoding.md) → [1.5M continuations](story_continuation.md) → [frozen conditioning and deterministic completion panels](story_noise.md).
3. [CE alignment](story_alignment.md) → [5M CE data and scoring](story_scale.md). These supply matched training windows and validation panels, **not** DUO weights.
4. [Bounded DUO run](duo_final.md#reproduction). Requires the archived 1.5M checkpoint and verified input hashes. New hardware, library versions or regenerated archives may not be byte-identical. Verification failing on a different artifact is not an invitation to bypass the identity checks.
5. [Export and parity](release.md). The safe release omits optimizer state; only the original trusted checkpoint can resume training.

## Reading the archived numbers without training

The [tracked aggregate snapshot](results.json) contains no story text or prompt IDs. Rates are fractions, NLL is in nats and the timing fields use seconds unless explicitly suffixed. The DUO keys are cumulative input slots; each training interval excludes earlier work. Inspect a row with only Python's standard library:

```python
import json
from pathlib import Path

data = json.loads(Path("docs/results.json").read_text(encoding="utf8"))
last = data["duo"]["20000000"]
for depth, row in last["depths"].items():
    print(depth, f'{row["metrics"]["final"]:.2%}', row["timing"]["flops"] / 704 / 1e9)
print(last["eligibility"])
```

With the completed run archive present, `python -m scripts.research_snapshot` regenerates the aggregate JSON and copies three existing vector plots into the documentation. [The snapshot script](../scripts/research_snapshot.py) hashes its JSON inputs and does not evaluate a model or change a checkpoint. The CE alignment timing panel is batch one; the fixed DUO measurements are batched. Do not pool their latencies. For the original protocol and historical commands see the reports above.

## Short reproducible runs

Use fresh output paths. The first command generates data, trains debug pretrain → reasoning SFT → verified short traces, calibrates on validation, evaluates all depths and creates figures. The next two check the full-size model without launching a research-scale job. The profile's `--estimate` **does not** change its 4,096-token training budget.

```powershell
python -m scripts.smoke --out runs/example
python -m scripts.profile --device cuda --out runs/check --estimate 100000000
python -m scripts.validate_checkpoint --checkpoint runs/check/fit/last.pt --data runs/check/data --out runs/check/validation
```

### Measurements on this laptop

The numbers below are the **original smoke run**, not the [1M pilot](pilot_results.md). The pilot uses larger batches and short sequences without checkpoint recomputation; do not project its runtime from this profile.

Final deterministic full-size profile, seed 42, BF16, two rows × four accumulation steps with activation checkpointing, 512 training questions. The 4,096-token target ended at 4,400 aligned tokens (13 optimizer steps); training-region wall time 22.05 s, 199.5 tokens/s overall, **218.9 tokens/s** excluding two warm-up updates. Peak allocated GPU tensor memory was 335.1 MiB, **482.0 MiB** on a separate max-context, four-loop stress update. These are not total board usage. At the warm rate, 1M tokens would take ~1.27 h and 100M ~127 h **per model/seed**, excluding evaluation, checkpoint I/O and thermal drift.

| Three validation prompts, direct mode | Loops/pass | Layers/question | Est. GFLOP/question | ms/question | Output tok/s | Exact |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 1 | 1 | 48 | 5.532 | 333.8 | 47.9 | 0/3 |
| Fixed 2 | 2 | 64 | 7.348 | 392.4 | 40.8 | 0/3 |
| Fixed 3 | 3 | 80 | 9.163 | 493.6 | 32.4 | 0/3 |
| Fixed 4 | 4 | 96 | 10.978 | 640.2 | 25.0 | 0/3 |
| Adaptive | 1 | 48 | 5.534 | 326.8 | 49.0 | 0/3 |

Smoke settings: 16 generated tokens, two commits per pass, batch one. Validation was reused for the smoke comparison; this is **not an independent test**. Entropy confidence ≥0.01 always exited immediately. The apparent 49.6% work reduction is a degenerate fixed-one policy with zero completed answers. Timing differences at this size are noisy. [Detailed log](experiment_log.md).

## Reproducing the 1M-token pilot

Follow the [diagnostic and overfit procedure](pilot_results.md#reproduction) first. In a fresh output directory, the [pilot driver](../experiments/pilot.py) trains from random initialization for exactly 600K aligned pretraining tokens and 400K reply-only SFT tokens, saves a checkpoint and nine validation predictions every 100K, calibrates on 18 validation questions, then evaluates the five modes on 45 common test questions.

```powershell
python -m experiments.pilot --out runs/pilot-1m
python -m scripts.pilot_summary --root runs/pilot-1m
```

Use the summary command with `--progress` while training. The completed run scored 668,585 non-PAD targets over 1,435 updates, averaging 3,124 aligned tokens/s and peaking at 1,415 MiB allocated. See [the results](pilot_results.md#held-out-comparison) before considering larger runs.

## Data and training

```powershell
python -m minibasil data --data artifacts/data --train 2000 --held 180 --seed 17
python -m minibasil train --out runs/pre --tokens 1024
python -m minibasil train --out runs/pre --tokens 2048 --resume
python -m minibasil train --stage sft --init runs/pre/last.pt --out runs/sft --tokens 1024 --auxiliary 0.2
python -m minibasil train --stage short --init runs/sft/last.pt --out runs/short --tokens 1024 --lr 0.0001
```

- [Generator](../data/synthetic.py): exact integers, rational fractions, one-variable equations, arithmetic sequences, multi-operation expressions and word problems. Python answers are cross-checked with SymPy. Dedupe uses prompt text and canonical task/operand IDs, including commutative pairs. Independent deterministic split streams produce train, validation, test, OOD operands (1,000–4,999 vs 1–999), held-out wording and longer compositions. This prevents exact duplicates, not all algebraically equivalent subexpressions.
- [Tokenizer](../data/tokenize.py): train-only byte-level BPE with a deterministic alphabet/trigram coverage corpus to reach exactly 4,096 entries even on smoke data. Individual digits and operators cannot merge into adjacent text. Special tokens specify direct or trace response, reply boundary, final answer and EOS. One aligned document per row. Split and tokenizer hashes bind checkpoints to data.
- [Trainer](../training/train.py): default [debug config](../configs/debug.toml); pass `--config configs/mini.toml` for 15M. Set `--batch`, `--accum`, `--seed`, `--precision`, `--validate-every` or `--lr`; `--fixed 1` through `--fixed 4` for fixed training, `--self-cond 0` for the no-feedback training ablation. `--auxiliary` weights the mean earlier-depth objective. AdamW replaces Basil's matrix Muon/AdamW mixture. No EMA or schedule by default.
- Budgets count aligned document tokens including prompts, not extra batch padding. By default finish the optimizer step that crosses the target. The pilot instead samples whole documents to meet exact 100K boundaries. Resume with the original settings and a larger **total** budget. Checkpoints contain optimizer, scaler, step, cumulative work, config and dataset fingerprint; random streams are reconstructed per step. `--init` starts a new optimizer stage. Validation loss uses a fixed small subset (up to four batches). Calibration can reuse validation prompts but never test prompts.

## Calibration and evaluation

```powershell
python -m minibasil calibrate --checkpoint runs/short/last.pt --out runs/cal --limit 9 --budget 48 --fast
python -m minibasil evaluate --checkpoint runs/short/last.pt --policy runs/cal/policy.json --split validation --out runs/val --limit 9 --budget 48
python -m minibasil report runs/val --out runs/plots
```

Remove `--fast` for the full threshold/probe grid. Use the same `--budget` (multiple of eight), `--commit` (default one), and optional `--direct` at calibration and evaluation. An adaptive comparison requires a validation policy bound to the checkpoint, tokenizer/data, precision and generation settings. Evaluation without it runs fixed depths only. Use distinct directories for each split. `--split gsm8k` optionally downloads only the [official test file](https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/test.jsonl), checks count and training overlap and records its hash. Context overflow counts as failure and is reported, never silently truncated. No benchmark training importer exists.

Outputs under `runs/` include configuration, JSONL training history, atomic `last.pt`, summarized and per-question JSON, policy candidates, paired intervals and PNG/vector PDF plots. The primary measurements are exact match, completion, actual loops/layers/readouts, estimated operations including early exits, synchronized elapsed time, generated tokens/s, correct answers/minute, peak allocated GPU memory and training GPU-hours. Full prefixes are reprocessed deliberately; results are not representative of an optimized cached engine.

## Controlled experiments — opt in only

[Study driver](../experiments/study.py) uses independent training seeds 42/43/44 by default. For a small exercise, use `--config configs/debug.toml --seeds 42`. The following is a **protocol example, not a completed run**. Fit once, freeze policies, then evaluate. Scale data and budgets only after profiling. With 180 held-out prompts the full calibration grid alone can be expensive.

```powershell
python -m experiments.study fit --root runs/matched --families mini ar loop-ar diffusion --tokens 4096 2048 1024
python -m experiments.study calibrate --root runs/matched --budget 64
foreach ($split in "test","ood_range","ood_template","ood_composition") {
    python -m experiments.study evaluate --root runs/matched --families mini ar loop-ar diffusion --budget 64 --split $split
}
```

Parameter matching adjusts only FFN width: AR 1,778 (14,895,660 parameters), looped AR 1,746 (14,896,236), nonrecurrent diffusion 1,568 (14,896,192). For **compute matching**, replace `--tokens` with three stage budgets, e.g. `--flops 2e12 1e12 5e11`, under a different root. This retains width 1,536 and stops on estimated training work, not equal wall time. Check actual overshoot; small budgets are coarse. Single-stage equivalent: `python -m minibasil train --config configs/mini.toml --family ar --match compute --flops 2e12 --out runs/ar-work`. Inference is compared on measured cost/accuracy curves, not forced equal by hiding overhead.

Separate experimental implementations: `python -m experiments.posttrain rl --checkpoint runs/short/last.pt --out runs/rl` or substitute `tsd` and use a new output directory. These train only on verified synthetic training prompts. No checkpoint is emitted if every reward group is uninformative or no correct trajectory exists. The tests exercise update paths with scripted rewards, **not** learned performance.

## Interpretation and attribution

Success was specified before test evaluation: at least 20% less estimated inference work on actual trajectories and ≤2 percentage points loss in ID accuracy relative to fixed-four, with latency reported separately. Report paired uncertainty, OOD and failure modes even for negative results. Tiny or zero-accuracy baselines cannot establish preservation. See [protocol](research_plan.md).

Based on Miele et al., [Basil 1B](https://arxiv.org/abs/2612.37545v1), and [Rhine AI Lab's implementation](https://github.com/Rhine-AI-Lab/basil/tree/4df164f4ad5c331e0c702e3b9184942864496357). See [reference audit](reference.md) for exact source paths, parameter derivation and deviations. This project does not reproduce the original training scale, accelerator kernels, teacher data, expert merging or published benchmark scores.
