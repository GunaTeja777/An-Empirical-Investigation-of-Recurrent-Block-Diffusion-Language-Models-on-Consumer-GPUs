# Numerical supervision on native answer logits

**Diagnostic modification, not a reproduction of Basil's objective.** The stock DUO loss and all earlier models, training code and decoding paths remain unchanged. The new experiment is isolated in [a training module](../training/token_value.py), [driver](../experiments/token_value.py), [evaluation module](../evaluation/token_value.py) and [sampler](../data/token_value.py).

## Protocol fixed before scoring

The preceding [scalar-head experiment](numerical.md) often estimated the sum without generating it. Here both conditions optimize the ordinary all-eligible-token denoising cross-entropy (CE), including EOS but excluding prompt and PAD. One adds an ordered score on the native output logits. No new trainable parameters. Start from the same immutable 1M model (14,896,768 parameters), fixed four loops, mixed BF16, AdamW (0.0004, betas 0.9/0.95, decay 0.1), eight-token diffusion block and 90% latent feedback for CE. The extra first-pass forward is measured in both arms; only the treatment incurs its backward pass.

### Native probability model

Construct a second, **independent** input from the question string, the aligned direct-answer prompt and eight fresh uniform token IDs. Use the stock first-pass attention mask and noise conditioning, without a teacher or latent from the CE pass. No answer IDs, target-length mask, gold EOS position or gold-dependent candidate set enters that prediction. Separate random streams are reset per step. Only the final scoring rule uses the integer label. A parity test checks the logits against the stock decoder's first call.

Given position probabilities pᵢ from a full 4,096-way softmax, assign each nonnegative integer n with canonical decimal digits d₁…dₗ the unnormalized mass

    w(n) = p₀(FINAL) × ∏ᵢ₌₁…ₗ pᵢ(dᵢ) × pₗ₊₁(EOS).
    Z = Σₙ w(n),     q(n) = w(n)/Z.

The score enumerates 0–99 for **every** single-digit problem, including incorrect and impossible sums. No leading zero except 0 itself. For 7 the next position must be EOS; for 70 it must be 0 and the following position EOS. Positions after EOS integrate to one. Paths are disjoint under the one-pass product approximation, not normalized likelihoods of the iterative decoder. Log-softmax and log-sum-exp in FP32 prevent underflow. The implementation also supports up to three decimal digits (0–999), not arbitrary signed or fractional strings.

For integer label y and upper endpoint M=99, use a discrete continuous ranked probability score (CRPS) plus a validity cost:

    F(k) = Σₙ≤ₖ q(n)
    L_order = (1/M) Σₖ₌₀…M−1 [F(k) − 1{y ≤ k}]²
    L_num = L_order − 0.05 log Z
    L_train = CE + λ L_num

A point forecast incurs |n−y|/M: an error of one ten costs ten times an error of one unit. Unlike squaring an expected number, an equal mixture of two distant answers cannot earn zero loss by averaging to the right value. The log-mass term penalizes assigning nearly all probability to malformed strings, missing EOS or non-digits. It includes a format-learning signal; this two-arm study cannot separate its effect from CRPS. No scoring code is used for generation.

### Pairing, splits and inference

- Two new partitions, 120 and 355, chosen by disjointness of test IDs from each other and the preceding partition 73, not by accuracy. Each uses all 55 unordered pairs of digits: 35 training, 10 validation, 10 test. Training contains all 19 sums. Held sets have five one-digit and five two-digit answers each. Reversals stay within a partition. Models start afresh from the pilot for each fit; a test pair can be a training example for a **different** fit. No previous single-digit fit supplies weights.
- Two paired optimization seeds (211, 431) per partition. Each training schedule cycles through all 19 sums 20 times, shuffling combinations without replacement within each sum and randomly swapping operand order. Same initialization, optimizer settings, schedules, recurrent noise, corruption, tokenizer and token counts across arms. 76 updates × 5 examples × 24 aligned tokens = 9,120 tokens per fit, 36,480 per arm, 72,960 total. Additional forward passes are not new training examples. No test-based selection.
- Before updating, measure full-parameter CE and numerical gradient norms on ten training-only minibatches per partition. Freeze λ at 0.25 × median(||gCE||/||gnum||) and use the 90th percentile of initial CE norms as a common clip threshold for both arms. This is a gradient-scale heuristic, not threshold search by accuracy. Compare actual clipping to the counterfactual count of these same preclip norms above 1; this is not a re-run at threshold 1.
- Final test scoring uses the unchanged batch-one decoder with two confidence commits per pass. Training/validation use its previously parity-tested batched equivalent. No constrained tokens, regression head, numeric reranking, forced EOS, adaptive stopping or oracle lengths. An intervention changes one operand by ±1 with fixed noise; score any change separately from the exact signed response. Each question has two edits; edits are not additional independent test questions.
- Prompt-blind controls are constant 10 (from the prior diagnostic), training-mode sum, modal-length position-wise digit modes, and the overall most frequent digit repeated to the modal length. Estimate frequencies from the unique training rows, not their balanced repetitions. Break ties toward smaller values. Controls never see test labels or answer lengths.

## Reproduction and uncertainty

Use the existing [isolated environment](../README.md#install-and-verify), [1M pilot](pilot_results.md) checkpoint, and [arithmetic](arithmetic.md) tokenizer. The [configuration](../configs/token_value.toml) pins both artifact digests. Choose an unused output directory.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
python -m pytest -q
python -m experiments.token_value --out runs/token-value
python -m scripts.token_value_report --root runs/token-value
```

The driver refuses to overwrite a run. To finish interrupted evaluation after all fits exist, add `--evaluate-only`. Relative to the run root, each partition has `data.json`, `calibration.json`, `baselines.json` and four seed/arm directories containing `model.pt`, `steps.jsonl`, `fit.json` and `metrics.json`. The [report generator](../scripts/token_value_report.py) verifies schedule and budget equality, frequency counts, pairing, non-overlap and metric aggregates before writing `summary.json`.

Exact match requires the correct number, FINAL marker and EOS. Digit accuracy is position-wise matches divided by summed maximum predicted/gold lengths, so extra and missing positions matter. Pool raw counts, not percentages. For 95% descriptive intervals, resample the 20 distinct held-out IDs with replacement within partition × answer-length strata (five per stratum), always retaining both seeds, both edits and both arms of a selected question. Recompute ratios and paired differences on 4,000 draws (seed 8043). This conditions on the observed folds and training seeds; it does not capture alternate training sets or new seeds. Repeated outputs are not independent questions. The folds share training examples, and each unique test item represents five percentage points of per-seed pooled exact match. Treat the results as exploratory.

## Measurements · RTX 3050 Laptop, 29 December 2026

37 tests passed, including the new probability, leading-zero, EOS, place-value, gradient, schedule and first-pass parity checks. Two partitions × two training seeds × two conditions finished. The numerical score has **zero** additional trainable parameters.

### Optimization

| Fold | Frozen λ | Common clip threshold |
|:---|---:|---:|
| 120 | 0.63258 | 18.6355 |
| 355 | 0.69015 | 18.8707 |

Averaged over the four fits per condition, comparing the first and last 19 updates. CE also measures the numerical score without gradients so it can be compared directly.

| Arm | Denoising CE | Numerical score | CRPS | Weighted numerical term | Steps clipped | Peak MiB | Total fit s |
|:---|:---|:---|:---|:---|---:|---:|---:|
| CE | 1.058 → 0.797 | 0.0964 → 0.0509 | 0.0820 → 0.0484 | 0 | 11/304 | 371.3 | 107.3 |
| CE + token value | 1.054 → 0.793 | 0.0752 → 0.0360 | 0.0634 → 0.0327 | 0.0498 → 0.0238 | 10/304 | 396.6 | 159.7 |

**Clipping:** all 608 observed preclip norms exceeded 1. The calibrated rule clipped 21/608 (3.45%) rather than clipping every update. Median global norms were 7.22 and 7.71, respectively, so saturation was not unique to the auxiliary term. This comparison does not identify whether a looser threshold improves accuracy. The initial 25% gradient-ratio target did not persist: the treatment's median weighted auxiliary/CE gradient norm ratio was 7.29%, and its mean fell from 12.87% to 7.47% across the two windows. No mid-run retuning. Fit times include loss monitoring and exclude calibration, saving and final scoring; peak memory is allocated GPU tensor memory, not total board usage. Equal data budgets are not equal compute budgets.

### Held-out generation

**No evidence of improved arithmetic.** Every correct neural generation was 10. There are only **20 distinct questions**, not 40 independent trials. The 40 generations per condition are 10 questions × two folds × two training seeds. The 80 interventions per condition are two edits of each such generation. Prompt-blind baselines are evaluated once per question. Parentheses are the conditional 95% paired question-bootstrap intervals defined above.

| Condition | Exact match | Digit accuracy | Any output change | Correct signed ±1 |
|:---|---:|---:|---:|---:|
| CE | 2/40 = 5.0% (0–12.5) | 26.44% (22.47–31.71) | 12/80 = 15.0% | 0/80 |
| CE + token value | 1/40 = 2.5% (0–7.5) | 26.74% (23.08–30.95) | 17/80 = 21.25% | 0/80 |
| Constant 10 | 3/20 = 15.0% (5–30) | 32.50% | 0% | 0% |
| Train-mode sum | 0/20 | 0% | 0% | 0% |
| Position-wise digit modes | 0/20 | 0% | 0% | 0% |
| Marginal digit frequency | 0/20 | 33.33% | 0% | 0% |

The **paired treatment minus CE** exact-match difference was −2.5 percentage points (95% interval −7.5 to 0); digit difference +0.31 pp (−4.69 to +5.23); any-change difference +6.25 pp (−3.75 to +16.25). No signed successes means the empirical bootstrap for that metric is degenerate, not proof of a zero population rate. The two mode baselines coincided, predicting 8 on fold 120 and 9 on fold 355. The most frequent digit baseline produced 1 on both. This matched every two-digit sum's leading digit without solving a single problem. The constant 10 was specified from the earlier failure mode, not selected on these questions.

| Fold | Seed | Train correct /35 CE → token | Validation /10 | Test /10 | Test digit accuracy | Changes /20 |
|:---|:---|---:|---:|---:|---:|---:|
| 120 | 211 | 2 → 1 | 2 → 2 | 0 → 1 | 24.0% → 27.3% | 5 → 2 |
| 120 | 431 | 1 → 2 | 0 → 0 | 1 → 0 | 33.3% → 25.0% | 2 → 9 |
| 355 | 211 | 1 → 1 | 1 → 1 | 1 → 0 | 31.6% → 27.3% | 5 → 3 |
| 355 | 431 | 0 → 2 | 1 → 0 | 0 → 0 | 20.0% → 27.8% | 0 → 3 |

The only treatment success was 7+3 on fold 120, seed 211, where the model gave 10 on seven of ten questions. The other seed on that fold changed its output nine times in 20 interventions but never tracked the arithmetic change. All native test generations emitted EOS, but one treatment answer failed the numeric format check. Neither model solved a one-digit-answer question. CE generated 11 three-digit strings; the token variant generated 12. Both can do so because the loss's candidate domain is **not** an inference constraint.

### Interpretation and next decision

1. **Loss vs generation.** The ordered one-pass score improved during training. That does not establish transfer to a greedy multi-pass decoder. A conditional distribution can become numerically closer without changing its most likely digit. Later passes additionally see earlier greedy commitments and latent feedback absent from the auxiliary pass. The experiment did not separately identify these effects.
2. **Diversity.** Both folds have only 35 training combinations (63 distinct orientations). Ten of 19 sums on fold 120 and eight on fold 355 have a single training pair. Equalizing sum frequency repeatedly presents those same examples; it cannot create new decompositions. Validation and test are disjoint within a fit, but the two partitions are not independent datasets. Poor training EM as well as poor held-out EM argues against treating data diversity as the only issue.
3. **Larger data considered, not launched.** The existing no-carry and carry sets each have 640 distinct training pairs and 80 validation/80 test rows. The training sets cover 76 and 142 sums, respectively; in each 80-question test, two answers are absent from training. A future larger comparison should separate seen-sum transfer from unseen-sum extrapolation and stratify by carry and length. It is premature to train on those sets: first check whether a small, balanced set can be fit from uniform noise, and measure numerical mass and argmax accuracy after each native commit. Compare direct full-corruption CE against the ordered score to separate first-pass exposure from the scoring rule. Do not infer a need for more parameters or a larger budget from this screen.

No larger, two-digit or adaptive study was run. The original repository implementation and previous outputs remain intact.
