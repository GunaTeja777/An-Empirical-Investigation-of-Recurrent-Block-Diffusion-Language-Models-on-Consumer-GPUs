# MiniBasil

**Adaptive recurrent depth in small diffusion language models** · PyTorch · single GPU · 14,896,768 trainable parameters

**[Final DUO study: closed at 20M tokens](docs/duo_final.md).** Changed-token recovery rose from 14.83% to 29.43%, but native token accuracy reached only 9.72% (9.14% on confirmation). No fixed depth answered both variants of a fact pair correctly. Fixed two was competitive with four at one-third less estimated work. The generation prerequisite failed, so no adaptive policy was fitted or tested on this series. [Learning curves](runs/duo-final/curves.svg) · [Fixed-depth comparison](runs/duo-final/pareto.svg) · [20M checkpoint](runs/duo-final/duo/tokens-20000000.pt) (local artifacts).

Can a block denoiser decide how many times to reuse its transformer core without sacrificing mathematical accuracy? MiniBasil is a from-scratch, instrumented reduction of [Basil 1B](https://arxiv.org/abs/2612.37545v1). Fixed and adaptive inference use **one checkpoint**, not separately trained classifiers. The experiment charges every intermediate prediction for the coda, output head and stopping rule it actually ran.

**[Bounded CE scaling to 5M](docs/story_scale.md).** Both branches reached the cap. Original and generated-commitment CE recovered 27.11% and 25.70% of changed tokens, but native accuracy was only 9.996% and 10.18%. Generated CE improved calibration and predictive NLL, not reliably final accuracy. Neither passed the context and coherence screen for new adaptive testing. [Learning curves](runs/story-scale/curves.svg) · [Accuracy vs inference work](runs/story-scale/pareto.svg). Large run artifacts are local, not tracked.

**[CE training–inference alignment at 2M](docs/story_alignment.md).** Three matched 500K continuations from 1.5M. Generated commitments improved final validation token accuracy (8.17% vs 7.40% original CE) but increased repetition and failed paired fact retrieval. Adaptive inference used 22.6% fewer estimated FLOPs than fixed four on a small development panel, but fixed two was cheaper and faster. No reliable story generation or adaptive reasoning result yet.

**1M-token arithmetic pilot on the RTX 3050 Laptop GPU.** The model stopped returning padding but scored **0/45** on held-out arithmetic and reasoning questions at every depth. The validation-selected policy exited after one loop on every pass. It used 49.7% less estimated work and 11.7% less measured time than fixed-four, but established neither adaptive behavior nor preserved reasoning accuracy. [Pilot report: diagnosis, ten milestones, five inference modes and limitations](docs/pilot_results.md).

[Reference audit and math](docs/reference.md) · [Protocol](docs/research_plan.md) · [Experiment log](docs/experiment_log.md)

**[Frozen 1.5M conditioning and depth study](docs/story_noise.md).** Full-noise conditioning improved token agreement and calibration but reduced diversity. Neither model completed both sides of any paired fact test. The second recurrent loop improved initial predictions; final gains from the fourth were uncertain. No further training or adaptive policy was run.

**[TinyStories continuation to 1.5M per model](docs/story_continuation.md).** CE and DUO improved changed-token recovery to 19.09% and 14.83%. Final two-write accuracy reached 6.98% and 6.32%, with neither paired gain clearly above zero. DUO's iterative accuracy loss widened. No 5M extension or adaptive run was launched.

**[Why iterative decoding loses accuracy](docs/story_decoding.md).** Across the same 704 validation blocks, feeding earlier predictions back hurt both frozen 1M models. Lower noise conditioning also hurt CE. One-pass decoding increased reference-token agreement and reduced computation, but made the text more repetitive. No training or adaptive-depth tuning was performed in this study.

**[TinyStories sampler comparison and 1M-token runs](docs/story_pilot.md).** Basil's stratified sampler lowered DUO gradient variance on a fixed batch but did not improve short-run recovery. After 1M input tokens each, CE and DUO recovered 14.53% and 10.49% of changed validation tokens versus 6.78% for the mode. Starting from uniform noise, final decoded token accuracy was only 6.37% and 5.58%. Neither model produced coherent stories or qualified for adaptive testing. The final eight-question DUO memorization check reached 24/24 native generations at 300 updates.

**[Earlier TinyStories LR sweep and DUO pipeline audit](docs/story_sweep.md).** With independent sampling at 98,304 input tokens, always predicting a period recovered 6.78% of changed validation tokens. The best CE rate recovered 6.55%; all DUO rates tied the baseline. Both previous controls reproduced exactly.

**[Paired CE vs DUO and TinyStories](docs/stories.md).** On eight memorized questions CE got 24/24 and 22/24 generations across two seeds; original DUO got 0/24 in both. After 98,304 TinyStories input tokens per model, CE recovered 85.9% of retained but only 3.0% of changed tokens under half corruption. DUO continued every sampled prompt with periods. AR used context but repeated phrases. Neither diffusion run qualified for adaptive testing.

**Fixed-depth baseline:** [Denoising traces, memorization, LR sweep and learning curves](docs/baseline.md). The unchanged 15M model generated the correct answer on eight memorized questions across three decoding streams (24/24). After one pass over 4,096 diverse training questions, validation-selected AR, denoising CE and original DUO each solved only 1/256 new ID questions and none on either OOD panel. This is not yet a useful baseline for adaptive depth.

**[Repetition versus diversity](docs/baseline.md#7-repetition-versus-diversity):** Matching target tokens and update counts, using 512 rather than 64 no-carry questions did not improve validation exact match in either seed. Fixed-four DUO got at most 3/64 on the common training panel. Longer training and adaptive testing remain on hold.

**Single-digit diagnostic:** [Results and commands](docs/arithmetic.md). Five short, data-matched controls all scored 0/10 on unseen combinations, despite up to 31/35 correct on training pairs. A separate numerical regression readout reached 10/10 even on frozen random features. That is a positive control, not MiniBasil generation.

**Numerical supervision:** [Paired 76,800-token experiment](docs/numerical.md). Two optimization seeds reduced scalar prediction error, but joint generation only solved 5+5 in each ten-pair test. Always answering 10 did just as well. The CE diagnostic uses an isolated prompt-only readout and leaves native decoding and DUO unchanged.

## Design

| | Basil 1B | MiniBasil | Debug |
|---|---:|---:|---:|
| Trainable parameters | 1,000,251,648 | 14,896,768 | 822,432 |
| Vocabulary / context | 65,536 / 4K→16K | 4,096 / 256 | 4,096 / 128 |
| Width / heads / head width | 2,048 / 32 / 64 | 384 / 6 / 64 | 64 / 4 / 16 |
| FFN / time width | 8,192 / 128 | 1,536 / 64 | 192 / 16 |
| Prelude / shared core / coda | 2 / 5 / 7 | 1 / 2 / 3 | 1 / 2 / 3 |
| Denoising block | 32 | 8 | 8 |
| Layers at four loops, one readout | 29 | 12 | 12 |

The network has untied embeddings and head, full multi-head attention, RoPE, gated adaptive LayerNorm, GELU and a noise-initialized core with diagonal gated reinjection. Training draws one depth uniformly from 1–4 per microbatch and backpropagates through all visits. Latent self-conditioning adds detached pre-final-norm states to the noisy embeddings; these states never cross block boundaries at generation.

For each block, draw $t\sim U[.001,1]$ and keep each token with probability $\alpha=.001+.999(1-t)$, otherwise replace uniformly. The denoiser sees its own noisy block and strictly earlier clean blocks. With true and model noisy probabilities divided by their respective masses at the observed token ($r_j,s_j$), the exact tokenwise negative DUO ELBO is
$$-\frac{\dot\alpha}{V\alpha}\sum_j (s_j-r_j+r_j\log(r_j/s_j)).$$
We average scored tokens, excluding extra batch-tail padding. The reference-style default scores alignment PAD. The [1M pilot](configs/pilot.toml) instead excludes all PAD from the numerator and denominator while retaining alignment corruption and EOS supervision. SFT scores replies only. AR controls use shifted next-token cross-entropy. See [the derivation and parameter accounting](docs/reference.md) and [oracle test](tests/test_model.py).

The exit score is mean normalized entropy confidence, mean maximum probability, or consecutive argmax agreement on open positions. A probe runs the **real shared coda** on a branch; recurrence continues from the original core state. No extra trainable parameters. With $S$ loops and $R$ readouts the cost is $1+2S+3R$ transformer layers per denoising pass: 6/8/10/12 at fixed depths, **21** when probing all depths and never exiting. High confidence can mean confidently wrong answers. Validation selects among policies by measured accuracy and estimated work, not confidence alone.

## Install and verify

Run from the repository root. Tested on Windows 11, CPython 3.12.10, PyTorch 2.9.1+cu128, NVIDIA driver 595.79, RTX 3050 Laptop GPU (4,096 MiB reported). Use an appropriate [PyTorch wheel](https://pytorch.org/get-started/locally/) for your driver. CUDA is optional for tests. No CUDA toolkit build, distributed services, external weights or FP8 support required.

```powershell
uv venv --python 3.12 .venv
. .\.venv\Scripts\Activate.ps1
uv pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r configs/windows-cu128.txt
uv pip install --no-deps -e .
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
python -m minibasil doctor
python -m pytest -q
```

On Linux use `source .venv/bin/activate`, `export CUBLAS_WORKSPACE_CONFIG=:4096:8` and install `uv pip install -e ".[dev]"` after the platform-specific torch wheel instead of the Windows snapshot. For CPU-only use the PyTorch CPU index and the same editable dev install. Without shell activation, use `.venv\Scripts\python.exe` directly. If Windows denies access to a shared pytest cache, add `-p no:cacheprovider --basetemp=tmp/pytest-local` with a **new, disposable** directory. The doctor records actual VRAM, driver, runtime, compute capability and a CUDA matmul check. Automatic precision is BF16 when supported, otherwise scaled FP16 on CUDA or FP32 on CPU.

To enable the optional upstream parity test, check out the pinned revision under an ignored path, or point `BASIL_ROOT` at an equivalent trusted checkout. The test imports the original Python fallback directly.

```powershell
git clone https://github.com/Rhine-AI-Lab/basil.git tmp/basil
git -C tmp/basil checkout --detach 4df164f4ad5c331e0c702e3b9184942864496357
python -m pytest -q tests/test_model.py -k official
```

## Short reproducible runs

Use fresh output paths. The first command generates data, trains debug pretrain → reasoning SFT → verified short traces, calibrates on validation, evaluates all depths and creates figures. The next two check the full-size model without launching a research-scale job. The profile's `--estimate` **does not** change its 4,096-token training budget.

```powershell
python -m scripts.smoke --out runs/example
python -m scripts.profile --device cuda --out runs/check --estimate 100000000
python -m scripts.validate_checkpoint --checkpoint runs/check/fit/last.pt --data runs/check/data --out runs/check/validation
```

### Measurements on this laptop

The numbers below are the **original smoke run**, not the [1M pilot](docs/pilot_results.md). The pilot uses larger batches and short sequences without checkpoint recomputation; do not project its runtime from this profile.

Final deterministic full-size profile, seed 42, BF16, two rows × four accumulation steps with activation checkpointing, 512 training questions. The 4,096-token target ended at 4,400 aligned tokens (13 optimizer steps); training-region wall time 22.05 s, 199.5 tokens/s overall, **218.9 tokens/s** excluding two warm-up updates. Peak allocated GPU tensor memory was 335.1 MiB, **482.0 MiB** on a separate max-context, four-loop stress update. These are not total board usage. At the warm rate, 1M tokens would take ~1.27 h and 100M ~127 h **per model/seed**, excluding evaluation, checkpoint I/O and thermal drift.

| Three validation prompts, direct mode | Loops/pass | Layers/question | Est. GFLOP/question | ms/question | Output tok/s | Exact |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 1 | 1 | 48 | 5.532 | 333.8 | 47.9 | 0/3 |
| Fixed 2 | 2 | 64 | 7.348 | 392.4 | 40.8 | 0/3 |
| Fixed 3 | 3 | 80 | 9.163 | 493.6 | 32.4 | 0/3 |
| Fixed 4 | 4 | 96 | 10.978 | 640.2 | 25.0 | 0/3 |
| Adaptive | 1 | 48 | 5.534 | 326.8 | 49.0 | 0/3 |

Smoke settings: 16 generated tokens, two commits per pass, batch one. Validation was reused for the smoke comparison; this is **not an independent test**. Entropy confidence ≥0.01 always exited immediately. The apparent 49.6% work reduction is a degenerate fixed-one policy with zero completed answers. Timing differences at this size are noisy. [Detailed log](docs/experiment_log.md).

## Reproducing the 1M-token pilot

Follow the [diagnostic and overfit procedure](docs/pilot_results.md#reproduction) first. In a fresh output directory, the [pilot driver](experiments/pilot.py) trains from random initialization for exactly 600K aligned pretraining tokens and 400K reply-only SFT tokens, saves a checkpoint and nine validation predictions every 100K, calibrates on 18 validation questions, then evaluates the five modes on 45 common test questions.

```powershell
python -m experiments.pilot --out runs/pilot-1m
python -m scripts.pilot_summary --root runs/pilot-1m
```

Use the summary command with `--progress` while training. The completed run scored 668,585 non-PAD targets over 1,435 updates, averaging 3,124 aligned tokens/s and peaking at 1,415 MiB allocated. See [the results](docs/pilot_results.md#held-out-comparison) before considering larger runs.

## Data and training

```powershell
python -m minibasil data --data artifacts/data --train 2000 --held 180 --seed 17
python -m minibasil train --out runs/pre --tokens 1024
python -m minibasil train --out runs/pre --tokens 2048 --resume
python -m minibasil train --stage sft --init runs/pre/last.pt --out runs/sft --tokens 1024 --auxiliary 0.2
python -m minibasil train --stage short --init runs/sft/last.pt --out runs/short --tokens 1024 --lr 0.0001
```

- [Generator](data/synthetic.py): exact integers, rational fractions, one-variable equations, arithmetic sequences, multi-operation expressions and word problems. Python answers are cross-checked with SymPy. Dedupe uses prompt text and canonical task/operand IDs, including commutative pairs. Independent deterministic split streams produce train, validation, test, OOD operands (1,000–4,999 vs 1–999), held-out wording and longer compositions. This prevents exact duplicates, not all algebraically equivalent subexpressions.
- [Tokenizer](data/tokenize.py): train-only byte-level BPE with a deterministic alphabet/trigram coverage corpus to reach exactly 4,096 entries even on smoke data. Individual digits and operators cannot merge into adjacent text. Special tokens specify direct or trace response, reply boundary, final answer and EOS. One aligned document per row. Split and tokenizer hashes bind checkpoints to data.
- [Trainer](training/train.py): default [debug config](configs/debug.toml); pass `--config configs/mini.toml` for 15M. Set `--batch`, `--accum`, `--seed`, `--precision`, `--validate-every` or `--lr`; `--fixed 1` through `--fixed 4` for fixed training, `--self-cond 0` for the no-feedback training ablation. `--auxiliary` weights the mean earlier-depth objective. AdamW replaces Basil's matrix Muon/AdamW mixture. No EMA or schedule by default.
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

[Study driver](experiments/study.py) uses independent training seeds 42/43/44 by default. For a small exercise, use `--config configs/debug.toml --seeds 42`. The following is a **protocol example, not a completed run**. Fit once, freeze policies, then evaluate. Scale data and budgets only after profiling. With 180 held-out prompts the full calibration grid alone can be expensive.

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

Success was specified before test evaluation: at least 20% less estimated inference work on actual trajectories and ≤2 percentage points loss in ID accuracy relative to fixed-four, with latency reported separately. Report paired uncertainty, OOD and failure modes even for negative results. Tiny or zero-accuracy baselines cannot establish preservation. See [protocol](docs/research_plan.md).

Based on Miele et al., [Basil 1B](https://arxiv.org/abs/2612.37545v1), and [Rhine AI Lab's implementation](https://github.com/Rhine-AI-Lab/basil/tree/4df164f4ad5c331e0c702e3b9184942864496357). See [reference audit](docs/reference.md) for exact source paths, parameter derivation and deviations. This project does not reproduce the original training scale, accelerator kernels, teacher data, expert merging or published benchmark scores.
