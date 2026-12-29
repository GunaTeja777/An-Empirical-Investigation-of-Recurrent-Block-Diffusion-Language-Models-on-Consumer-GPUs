# MiniBasil · 1M-token pilot · 29 December 2026

## Why the smoke model returned padding

The [audit](../scripts/pilot_check.py) replayed the original 13-update checkpoint. PAD was the argmax in **120/120** open-position observations across three questions (including repeated observations before commitment). All 48 returned IDs were PAD. On the first denoising pass for the first question, the mean probabilities were only 0.290% PAD, 0.190% EOS and 0.147% FINAL. Greedy decoding turned a small ranking advantage into uniform output; the decoder was not inserting PAD.

The original objective excluded extra batch-tail padding but scored block alignment. In the 512-row corpus PAD was the most common target: 3,122/22,232 (14.04%) in pretraining or 1,438/9,824 (14.64%) under reply-only scoring. Every row had one FINAL and one EOS. On the new 20,000-row corpus the analogous fractions would be 13.91% and 14.28%. Frequent alignment targets and very little training are plausible contributors, not a causal attribution. The pilot changed data, duration, batching and masking together.

**Intervention:** exclude PAD from both the DUO sum and denominator; keep EOS and FINAL scored. Still corrupt eligible alignment slots at the same noise level as the rest of the block, avoiding an explicit clean answer-length signal. Keep SFT prompts and extra batch tails out of the target region. No inference-time PAD ban or forced EOS. [Regression tests](../tests/test_pilot.py) cover the loss mask, noise region and EOS committed before earlier positions: finish the block, truncate at the first EOS in sequence order, charge the whole block.

**Learning check:** a separate fresh 14,896,768-parameter model memorized two direct-answer examples. With eight copies each per batch, cycling depths 1–4, AdamW at 0.0007, seed 321, the first successful 25-step check was step 125 (batch loss 0.11265). Four-loop free generation, one commit/pass, returned exactly `<final>5<eos>` for 2+3 and `<final>7<eos>` for 3+4 for each of seeds 91–93. This demonstrates memorization and termination, not generalization. No weights or optimizer state were reused for the pilot.

## Reproduction

Use the [isolated CUDA environment](../README.md#install-and-verify) and fresh output directories. The first command reconstructs the old smoke checkpoint if absent. The second exits nonzero if memorization fails. Run the pilot only after it passes.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
python -m scripts.profile --device cuda --out runs/verified
python -m scripts.pilot_check --root runs/verified --out runs/pilot-check
python -m experiments.pilot --out runs/pilot-1m
python -m scripts.pilot_summary --root runs/pilot-1m
```

Use `--progress` on the summary command to monitor completed milestones without loading weights. The [pilot driver](../experiments/pilot.py) uses [this configuration](../configs/pilot.toml), not the generic trainer's single-stage defaults. It automatically calibrates and evaluates. Use `--resume` on the pilot command only for an interrupted run. Both stages retain a rolling checkpoint and immutable-by-convention, hard-linked snapshots on NTFS. Keep generated data, checkpoints and reports under the ignored run root. The [summary verifier](../scripts/pilot_summary.py) checks all snapshot digests, dataset hashes, milestone intervals, pairing and execution totals before writing `pilot.json`.

## Measurements

Windows 11, CPython 3.12.10, PyTorch 2.9.1+cu128, BF16 on an RTX 3050 Laptop GPU (4,096 MiB). [Predeclared protocol](research_plan.md): training seed 42, random initialization, batch 16, no accumulation or activation recomputation, depths sampled uniformly from 1–4. Data seed 29, 20,000 training questions with replacement and 180 per held-out split. Manifest SHA-256: `31939f15f467d7cd093eba06ef2f2ae79a0277128ca54b49df1c5f661d39f7d5`.

### Training and validation

1,000,000 aligned tokens include prompts and alignment but exclude extra batch tails. **668,585 supervised non-PAD targets**: 516,428 in pretraining (863 updates, AdamW 0.0003) and 152,157 in SFT (572 updates, new AdamW at 0.00015). The 1,435 steps took 320.06 timed seconds (0.0889 GPU-hours; **3,124 aligned tokens/s**), with 1,415.02 MiB peak allocated tensors. The two-stage training invocation including validation, checkpointing and samples took 377.82 s after data preparation, before calibration. Estimated training work: 558.43 TFLOP. Final snapshot SHA-256: `455af2d2c9eacd16ca7b9b075c633a471c165710db3b820d76a07118451f2325`.

Training losses are weighted by supervised targets over the preceding 100K interval. Validation uses four loops, the same first 64 validation examples and fixed noise draws. **Do not compare losses across the 600K boundary:** SFT scores replies only. Throughput excludes evaluation and I/O; memory is stage peak to date, not total GPU occupancy. Generation uses the same nine validation questions at every checkpoint. Exact match was **0/9 at every checkpoint**, with **zero returned PAD tokens** throughout. Examples below show the raw response to `Compute 362+615.` (gold 977).

| Tokens | Stage | Train | Val | Complete / 9 | EOS / 9 | tok/s | Peak MiB | Example |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 100K | Pretrain | 3.664 | 2.682 | 0 | 0 | 3,022 | 1,414 | `2222222222222222` |
| 200K | Pretrain | 2.585 | 2.115 | 0 | 3 | 3,360 | 1,414 | `<final>888226=28222<final>8=` |
| 300K | Pretrain | 2.044 | 1.809 | 7 | 8 | 3,034 | 1,414 | `<final>1111<eos>` |
| 400K | Pretrain | 1.782 | 1.660 | 7 | 8 | 2,952 | 1,414 | `<final>-224<eos>` |
| 500K | Pretrain | 1.666 | 1.596 | 9 | 9 | 3,179 | 1,414 | `<final>115885<eos>` |
| 600K | Pretrain | 1.637 | 1.572 | 8 | 9 | 3,389 | 1,414 | `<final>44+600<eos>` |
| 700K | SFT | 1.879 | 1.820 | 8 | 9 | 2,992 | 1,415 | `<final>110000<eos>` |
| 800K | SFT | 1.857 | 1.812 | 9 | 9 | 3,133 | 1,415 | `<final>111507<eos>` |
| 900K | SFT | 1.856 | 1.799 | 9 | 9 | 2,851 | 1,415 | `<final>11160<eos>` |
| 1M | SFT | 1.833 | 1.789 | 9 | 9 | 3,448 | 1,415 | `<final>111400<eos>` |

### Validation selection

All seven modes scored **0/18** on validation. The accuracy guard therefore excluded nothing. With no correctness signal to discriminate thresholds, selection reduced to minimizing estimated work. Each probe uses the actual three-layer coda and untied output projection. The sparse entropy probe was the cheapest; on these data it never needed a second loop.

| Policy | Probe depths | Loops/pass | Estimated GFLOP/question |
|:---|:---|---:|---:|
| Fixed four | — | 4.00 | 7.229 |
| **Entropy confidence ≥0.4** | **1** | **1.00** | **3.633** |
| Entropy confidence ≥0.8 | 1, 2, 3 | 3.44 | 11.178 |
| Max probability ≥0.3 | 2 | 3.35 | 7.710 |
| Max probability ≥0.7 | 1, 2, 3 | 4.00 | 12.777 |
| Stability ≥0.875 | 1, 2 | 2.88 | 8.598 |
| Stability ≥1.0 | 1, 2, 3 | 3.08 | 10.091 |

### Held-out comparison

One frozen checkpoint, batch one, same 45 separate ID questions (five of each kind), matched question seeds, direct answers, greedy confidence commits of two tokens per pass, 16-token cap. No context overflows. PAD rate counts returned PAD IDs through first EOS divided by returned length, including EOS. No output contained PAD, and all 225 outputs ended with EOS. Completion requires a parseable number, not a correct calculation.

| Mode | Correct | Complete | Loops/pass | Layers total | Est. GFLOP total | Wall s total | ms/question | Output tok/s | PAD / IDs |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed 1 | 0/45 | 45/45 | 1.00 | 1,200 | 162.291 | 11.134 | 247.4 | 31.44 | 0/350 |
| Fixed 2 | 0/45 | 45/45 | 2.00 | 1,600 | 215.851 | 16.979 | 377.3 | 20.73 | 0/352 |
| Fixed 3 | 0/45 | 44/45 | 3.00 | 2,000 | 269.411 | 12.581 | 279.6 | 28.14 | 0/354 |
| Fixed 4 | 0/45 | 44/45 | 4.00 | 2,400 | 322.971 | 14.614 | 324.7 | 24.22 | 0/354 |
| Adaptive | 0/45 | 45/45 | 1.00 | 1,200 | 162.344 | 12.902 | 286.7 | 27.13 | 0/350 |

All five modes ran 200 denoising passes and 200 readouts each. Peak allocated GPU memory during evaluation was 126.28 MiB per mode; correct answers/minute was zero throughout. The locked rule checks mean normalized entropy confidence ≥0.4 after loop 1, otherwise continues to 4. It exited on **200/200** passes. All 45 outputs matched fixed-one exactly; 14 matched fixed-four. The successful first probe doubles as the final readout. There were no additional coda executions, but the 200 confidence checks cost an estimated 52,435,200 extra operations relative to fixed-one. The [operation model](../minibasil/modeling/cost.py) is not a hardware counter.

**Not evidence of preserved accuracy.** Against fixed-four, adaptive used 49.73% less estimated work and 11.71% less elapsed time. Paired question bootstrap 95% intervals (2,000 draws) were [49.67%, 49.79%] and [3.73%, 18.86%]. No correct answers were gained or lost. The 0 pp accuracy difference and degenerate [0, 0] interval follow mechanically from all-wrong pairs. A single question changes accuracy by 2.22 pp, already larger than the tolerance. The point criterion is uninformative here: neither the baseline nor the selected rule demonstrated generalization or input-dependent depth.

**Failure analysis.** Fixed-four predicted `111400` for both `705+491` (1196) and `426*601` (256026). The digit 1 accounted for 66.1% of fixed-four predicted digits versus 12.3% of gold digits. Fixed-three and fixed-four returned `11*440` rather than a number for `348*268`. Training removed the observed padding-only behavior, but repetitive digits and weak dependence on operands remained. The validation grid also shows that more probes can cost more than fixed-four even with fewer loops. There is no basis here for concluding that a confident answer is likely to be correct.

**Timing caveat.** Times include encoding, synchronized decoding, scoring and host decisions, excluding checkpoint load and warm-up. Modes ran sequentially, once. Fixed-two was slower than fixed-four; fixed-one averaged 168.8, 156.0 and 417.5 ms/question in successive groups of 15. These variations preclude a reliable speed ranking. Resampling questions cannot capture run-order effects, power changes or training-seed uncertainty.

Outputs relative to `runs/pilot-1m/`: `samples/*.json` (90 validation generations), `calibration/policy.json`, `heldout/*.json` (225 test generations and summaries), `figures/comparison.json`, `figures/tradeoff.{pdf,png}` and `pilot.json`. No additional training, threshold search on test, OOD or external benchmark evaluation was performed. Future confirmatory work needs new test questions and a nonzero reasoning baseline.
