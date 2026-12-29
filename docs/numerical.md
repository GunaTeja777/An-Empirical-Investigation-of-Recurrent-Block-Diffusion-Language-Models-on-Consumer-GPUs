# Does numerical supervision transfer to diffusion generation?

This is a diagnostic CE variant, **not** the original Basil objective. [Recorded protocol](research_plan.md) · [Arithmetic split](arithmetic.md) · [Configuration](../configs/numerical.toml)

## What changed

The [driver](../experiments/numerical.py) compares CE-only gradients for the backbone against CE plus a scalar regression gradient. MiniBasil has 14,896,768 parameters. Each arm gets the same 769-parameter linear probe (2 × 384 weights plus bias), so 14,897,537 parameters are optimized per fit. Neither inference nor the original DUO implementation changes.

- **Prompt isolation.** [NumericalHead](../training/numerical.py) uses a separate 16-token forward ending at REPLY. Only the question string is used to build the prefix. The noise level is zero, the attention mask is block causal, and no latent feedback crosses from denoising. Gather the two operand positions from the four-loop coda output, apply non-affine per-slot LayerNorm, concatenate, and predict one scalar. No clean or noisy answer positions exist in this pass.
- **Training.** Normalize sums by training-only population mean 8.628571 and SD 4.459889. Let R be MSE on these z-scores. For the joint arm, backpropagate CE + 0.25 R. The control trains the same concurrent probe with 0.25 R on detached states, so its backbone gets only CE. Clip the probe and backbone separately at norm 1 to avoid indirect gradient coupling. This allows measuring a control regression score without changing the control generator. The prompt forward is additional work in both arms; only the joint arm backpropagates through that forward.
- **Pairing.** Each fit starts from the same 1M checkpoint and a new AdamW optimizer (0.0004, betas 0.9/0.95, decay 0.1). Paired seeds 211 and 431 govern probe initialization, data order, orientation, uniform-state corruption and recurrent noise. The driver checks matching head and schedule hashes, first-batch CE and MSE, and presence/absence of auxiliary gradients. BF16, fixed four, 90% self-conditioning, reply-only CE excluding PAD. No tuning or checkpoint selection on holdouts.
- **Budget.** Two seeds × 100 updates × eight examples × 24 aligned tokens = 38,400 tokens per arm. Total 76,800, counting each aligned example once, not internal repeated passes. This retains 100 updates per fit by halving the original proposed batch, not doubling the authorized budget. Two extra forward streams (self-conditioning and the numerical readout) do not introduce new examples.
- **Native evaluation.** [Scoring code](../evaluation/numerical.py) runs the unmodified batch-one decoder before computing the probe. Uniform start, greedy two-token commitments, one eight-token block, four passes, no output restrictions or corrections. Final train (35), validation (10) and test (10) exact match require a numeric answer, FINAL and EOS. Positional digit accuracy divides matched positions by summed maximum answer lengths. The scalar is separately unnormalized, rounded to the nearest integer for regression accuracy, and scored **unrounded** for MAE. It never supplies generation tokens. Monitoring uses a vectorized validation decode with a different fixed noise stream; final numbers use only the stock decoder.
- **Sensitivity.** Change one operand by ±1, alternating direction and reversing at boundaries. Test both operand slots, using identical generation noise for base and variant. Record any output change, exact signed numerical change (invalid answers fail), continuous probe direction and absolute change error. These 20 perturbations per fit can overlap training examples; they are interventions, not extra held-out questions.

## Reproduction

Use the [isolated CUDA installation](../README.md#install-and-verify), the existing 1M checkpoint and [controlled corpus](arithmetic.md#reproduction). The checkpoint and manifest digests are pinned in the configuration. From the repository root, choose a fresh destination for each reproduction:

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
python -m pytest -q
python -m experiments.numerical --out runs/numerical
python -m scripts.numerical_report --root runs/numerical
```

The training command refuses an existing destination. After all four models have been saved, use `--evaluate-only` with the same arguments to complete interrupted scoring without refitting. Outputs include the protocol, per-fit weights and head state, full stepwise losses, gradient interaction, validation checks, native outputs, interventions and a combined summary. [Tests](../tests/test_numerical.py) check control equality to plain CE, gradient routing, answer-label invariance, paired draws, budget and interval calculations.

## Results · 29 December 2026

**The numerical readout became more accurate in absolute error, but there was no convincing transfer to native addition.** Each joint fit solved only 5+5, the only test question with answer 10. A constant 10 predictor matches both joint runs on test and validation (1/10 and 0/10) and gets 4/35 on training. One joint run literally returned 10 for all ten test questions. Do not count the two seeds as independent replications of the same correct question.

### Stock generation versus the prompt probe

| Seed / gradient to backbone | Train EM | Val EM | Test EM | Test digit | Probe train | Probe val | Probe test | Test MAE |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 211 CE | 4/35 | 1/10 | 0/10 | 26.3% | 4/35 | 0/10 | 0/10 | 3.968 |
| 211 joint | 4/35 | 0/10 | 1/10 | 30.0% | 17/35 | 2/10 | 4/10 | 0.841 |
| 431 CE | 3/35 | 0/10 | 0/10 | 21.1% | 9/35 | 1/10 | 1/10 | 2.603 |
| 431 joint | 5/35 | 0/10 | 1/10 | 30.0% | 9/35 | 3/10 | 1/10 | 1.089 |

Every base prediction was numeric and EOS-terminated. The joint model gave a two-digit answer on **all ten** test questions in each seed, although five answers had one digit. For 211, 4+9 received a scalar estimate of 13.054 yet generated 14, and 9+7 received 15.771 yet generated 11. On 5+5 the two joint probes estimated 7.692 and 11.190; neither rounded correctly. In both seeds **no correctly rounded test estimate coincided with a correct native answer**.

### Sensitivity to one-operand changes

| Seed / arm | Output changed | Correct signed ±1 | Probe moved in correct direction | Probe change MAE |
|:---|---:|---:|---:|---:|
| 211 CE | 2/20 | 0/20 | 12/20 | 1.988 |
| 211 joint | 5/20 | 1/20 | 17/20 | 0.535 |
| 431 CE | 3/20 | 0/20 | 10/20 | 1.589 |
| 431 joint | 0/20 | 0/20 | 19/20 | 0.346 |

The numerical estimate became locally responsive, but generation did not consistently track operand changes. Arbitrary changes are not evidence of correctness. One seed-211 intervention changed the generated number by 90 instead of a single unit.

### Loss magnitudes and costs

Means over updates 1–25 → 76–100. The control's weighted probe term is logged for comparison but contributes **zero** backbone gradient. MiB is peak PyTorch allocation, not total device usage. Seconds cover the fitting loop with monitoring, not final scoring.

| Seed / arm | CE | Normalized MSE | 0.25 × MSE | Peak MiB | Seconds |
|:---|---:|---:|---:|---:|---:|
| 211 CE | 0.959 → 0.640 | 1.030 → 0.515 | 0.257 → 0.129 | 480.2 | 52.6 |
| 211 joint | 0.956 → 0.642 | 1.205 → 0.052 | 0.301 → 0.013 | 565.7 | 69.4 |
| 431 CE | 0.991 → 0.591 | 1.201 → 0.295 | 0.300 → 0.074 | 480.2 | 40.9 |
| 431 joint | 0.996 → 0.663 | 0.993 → 0.023 | 0.248 → 0.006 | 565.7 | 47.6 |

### Uncertainty and limitations

Only ten previously inspected test pairs (one item = 10 percentage points). As a scale reference, two-sided 95% Clopper–Pearson intervals per seed are 0–30.85% for 0/10 and 0.25–44.50% for 1/10. The independent Bernoulli model is imperfect for a deliberately stratified finite set. For joint minus control the observed native difference was +10 pp; a descriptive paired bootstrap interval is **[0, +30] pp**. Rounded regression difference +20 pp [0, +40]; MAE difference −2.320 [−2.880, −1.759] sum units. [Analysis](../scripts/numerical_report.py) averages each question's effect over the two seeds before resampling within the one- and two-digit strata (4,000 draws, seed 97). These intervals condition on the observed training seeds and cannot quantify uncertainty over training runs, alternate partitions or earlier exposure to the split. No population-level improvement claim.

### Failure investigation and next decision

- **Diversity:** each fit made 800 draws, covering 35 unordered pairs and all 64 distinct orientations, but only one template. Median reuse was 23 and 22 times per pair (ranges 15–31 and 10–33). All 19 sums were observed, yet 11 sums had only one unordered training example; six test questions used those sparsely supported sums. Sampling longer would largely repeat existing examples.
- **Composition:** neither reversal nor the held-out combination leaked across splits. The readout could approximate magnitude while the generator defaulted to common strings; 10 was tied for the most frequent training sum. The joint models produced 10 on 7/10 and 10/10 test prompts. Even training EM was low, so this is not just overfitting. High local scalar sensitivity does not imply that answer-token logits encode the arithmetic relationship.
- **Optimization:** all 400 backbone updates exceeded the norm-1 clipping threshold (median pre-clip norms 6.0–6.4). Mean cosine between CE and weighted regression gradients on the shared token embedding was −0.0018 and +0.0037, with negative signs on 55/100 and 50/100 steps. This is little consistent alignment, not proof of systematic interference. The scalar's weighted loss shrank while denoising CE did not outperform the control in the final window. The detached control had zero numerical embedding gradient throughout. The direction check covers the token embedding only.
- **Decision:** neither seed met the 90% validation/test gate. Do not expand to two digits, increase model size, or begin adaptive evaluation. A future same-budget study should first isolate the connection to the answer logits: compare ordinary CE with a training-only numerical loss derived from native answer-token distributions at full corruption. Keep unrestricted decoding and a CE control. Use balanced exposure by sum and answer length in a separate paired ablation, and new held-pair folds before generalizing. No follow-up training was run.
