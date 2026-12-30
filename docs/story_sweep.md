# TinyStories: optimization and DUO pipeline audit

**30 December 2026 — no longer run.** Always predicting a period equaled or beat every fit on held-out changed tokens. Neither objective beat the train unigram on fully noisy blocks. CE showed some sensitivity to time and context, but the lowest native loss did not select the best recovery. DUO repeated punctuation. No further training, assessment scoring or adaptive evaluation was triggered.

## Frozen design

The [predeclared protocol](research_plan.md) extends the [one-pass TinyStories experiment](stories.md) without changing the 14,896,768-parameter model, native decoder, objectives, optimizer or data. Independent training and validation stories; the calibration and assessment panels are not used. AR remains the original causal reference, not another denoiser.

- [Six fits](../experiments/story_sweep.py): denoising CE and original DUO, each at 0.0001, 0.0004 and 0.0008. Seed 42, same parameter bytes, same token order, fixed four loops, same per-step RNG streams (62000 + update), 90% latent self-conditioning, BF16, AdamW with betas (0.9, 0.95), weight decay 0.1 and global norm clip 10. No auxiliary training. Each fit sees all 1,024 windows once, 128 updates × 8 × 96 slots, with 90,112 scored targets. The two 0.0004 replays reproduce their earlier final weights exactly.
- A temporary observation hook captures the actual graded noisy input and sigma, not a second draw. Record per-step pre-clip global and time-MLP gradient norms, raw sums and counts on positions whose sampled token changed versus matched the target. The two sums divided by 704 must recover each update loss. The changed group excludes random replacements that happen to equal the target. Earlier held-out curves and outputs are not overwritten.
- [Validation](../evaluation/story_recovery.py): 64 stories × 11 clean-prefix block starts × 8 positions = 5,632 targets at each time. The same uniform draws and recurrent random state are used across arms. One denoising pass with no previous latent; time 1 starts from pure uniform tokens like native decoding. Other times use the schedule. Compare the true context to rolling the prefix by one story and the correct noise level to setting the live sigma to zero without changing its noisy input. The latter is a stress test, not a training regime. Positive gain means the correct setting lowers NLL.
- [Selection](../scripts/story_selection.py): maximize the unweighted mean across five times of pooled changed-token accuracy, then minimize uniform-start NLL, then LR. Primary null: always predict the most frequent training target. The distributional null is its full training unigram with 0.1 additive smoothing. For each time both baselines are evaluated at exactly the same positions as the model. Conditional 95% intervals for recovery minus mode use 10,000 paired story-level resamples (seed 293); recompute denominators within time and average over times. These are descriptive, not adjusted for choosing among LRs, and do not quantify training-seed variation.
- For longer paired training, check for a positive lower recovery bound, informative prefixes and uniform-start NLL below unigram for both selected models. For adaptive evaluation retain the stricter [generation-quality requirements](stories.md#depth-decision-work-and-timing). No stopping-policy calibration on the development set.

## What was checked against Basil

[Executable audit](../scripts/story_audit.py) uses `git show` at [4df164f](https://github.com/Rhine-AI-Lab/basil/tree/4df164f4ad5c331e0c702e3b9184942864496357) and extracts named PyTorch functions, not a moving checkout. It runs on CPU FP32 with the saved story weights. This is **not** a full TorchTitan, fused-kernel, cache or mixed-precision parity claim.

1. **Sampler.** Compare the upstream independent block draw and expansion, schedule, derivative and `_q_xt` directly. On 262,144 positions per time, draws were identical under the same RNG. Observed changed rates at times 0.001/0.1/0.25/0.5/0.75/1 were 0.099/9.87/24.94/49.80/74.84/99.87%. Expected change probability is `(1−α)(1−1/4096)` with `α=0.001+0.999(1−t)`. The training schedule's time 1 and the decoder's all-uniform *initial input* are therefore slightly different.
2. **Important sampler difference.** Basil's [configuration defaults](https://github.com/Rhine-AI-Lab/basil/blob/4df164f4ad5c331e0c702e3b9184942864496357/src/basil_train/titan/models/duodit/args.py) enable antithetic sampling. The upstream stratified branch populated each of 1,536 strata exactly once in the check. The original MiniBasil runs and this LR sweep instead use independent uniform draws per row/block. Same marginal time law and coefficient, different joint distribution and potentially different gradient variance. This was not silently changed or blamed for the result.
3. **Conditioning and visibility.** Exhaustively compare all 192 × 192 permissions with the official unshifted block mask on a doubled 96-slot row. Verify position reset, clean prefixes, `σ=−log α`, a detached first pass and full or zero latent feedback on the same corruption at the same depth. The experiment scores only the last 88 positions per story. The unused noisy context block has sigma zero rather than the upstream sampled block sigma; no scored position can read it.
4. **Weighting and reduction.** Compare actual graded logits on 352 valid positions to the official PyTorch ELBO and token weights. The time coefficient `−α′/(Vα)` is inside the DUO expression, not another multiplier on the returned loss. Uniform time above the sampling floor, token mean over valid positions only, no changed-only renormalization. Native loss 5.02736712 vs reference 5.02736759. Maximum absolute per-token discrepancy 2.29e−5, normalized logit-gradient discrepancy 6.52e−9; invalid positions have zero gradient.
5. **Decoding.** On both saved 0.0004 controls replay two consecutive blocks through the stock decoder. Each of eight passes per model matched upstream top-1 greedy confidence selection on identical FP32 logits. Check sigma sequence 6.9078, 1.3833, 0.6921, 0.2873, two commits per pass, preservation of open inputs and locked tokens, latent propagation inside a block and reset at the next. CE provided a nonconstant trace; DUO wrote period tokens throughout. This verifies the tested decisions, not equivalence to arbitrary samplers.

## Held-out recovery

Percent correct among **actually changed** positions, not among all tokens. Each column has the same denominator for all arms. At time 1 exactly one uniform draw coincided with the target; it is excluded from changed accuracy, but included in the all-slot NLL. The unconditional mode is the period token (ID 20). Macro means weight the five times equally, not the pooled number of changed positions.

| Model / LR | 0.10 | 0.25 | 0.50 | 0.75 | 1.00 | Mean | Difference vs mode, pp (95% interval) |
|:---|---:|---:|---:|---:|---:|---:|:---|
| Changed positions | 539 | 1,362 | 2,799 | 4,226 | 5,631 | — | — |
| Always period | 7.05 | 7.05 | 6.65 | 6.67 | 6.50 | 6.78 | — |
| CE **0.0001** | 6.68 | 6.53 | 6.47 | 6.60 | 6.45 | 6.55 | −0.24 [−0.53, +0.005] |
| CE 0.0004 | 1.67 | 2.57 | 3.00 | 3.95 | 4.32 | 3.10 | −3.68 [−4.58, −2.80] |
| CE 0.0008 | 2.97 | 3.89 | 5.57 | 6.44 | 6.06 | 4.99 | −1.80 [−2.48, −1.17] |
| DUO 0.0001 | 7.05 | 7.05 | 6.65 | 6.67 | 6.50 | 6.78 | 0 [0, 0] |
| DUO 0.0004 | 7.05 | 7.05 | 6.65 | 6.67 | 6.50 | 6.78 | 0 [0, 0] |
| DUO **0.0008** | 7.05 | 7.05 | 6.65 | 6.67 | 6.50 | 6.78 | 0 [0, 0] |

Bold rates are **provisional selections**, not evidence that either should be scaled. DUO tied across rates and won its tie-break at 0.0008 on full-noise NLL. Zero-width intervals reflect identical observed paired hit differences, not certain population-level equivalence. The panel contains 64 independent story windows, not thousands of independent trials. A rate selected by native CE loss alone would have been 0.0008, not 0.0001.

## Prompt, time and generation

All-slot NLL at a uniform start (nats/token), with paired changes after rolling the clean context or supplying sigma zero. Flip rates count changed-position argmax changes, not correct recoveries. A negative zero-time gain means that the wrong conditioning scored slightly better for this probe. Full-noise NLL uses an independent recurrent-state stream from the earlier all-block report; noise is paired across the present arms and interventions.

| Model / LR | Full NLL | Context gain | Prompt flips | Time gain | Time flips | Half-noise retained accuracy | Generated repeated trigrams |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Train unigram | 6.0818 | 0 | 0% | 0 | 0% | 6.35% (mode) | 95.5% (greedy) |
| CE 0.0001 | 6.2573 | +0.00172 | 1.37% | −0.034 | 1.88% | 26.33% | 79.5% |
| CE 0.0004 | 6.3620 | +0.01432 | 10.89% | +0.475 | 46.97% | 85.92% | 0% |
| CE 0.0008 | 6.1996 | +0.02884 | 16.36% | +1.336 | 66.17% | 87.15% | 0% |
| DUO 0.0001 | 6.1817 | −0.00004 | 0% | −0.061 | 0% | 6.35% | 95.5% |
| DUO 0.0004 | 6.1667 | +0.00013 | 0% | −0.019 | 0% | 6.35% | 95.5% |
| DUO 0.0008 | 6.1571 | +0.00001 | 0% | −0.004 | 0% | 6.35% | 95.5% |

- CE at 0.0008 is sensitive to conditioning. At time 0.5, correct sigma raises changed accuracy from 2.07% to 5.57%, still below 6.65% for the mode. Its held-out loss improvements accompany much greater recovery on retained tokens. Zero repetition is not fluency: only 34.8% of its generated bigrams occurred in the training windows, versus 79.3% of reference bigrams. One generated excerpt: “what start the haveAt felt.. and and slowly and liked paper”.
- All DUO fits returned 24 periods on each of eight prompts at the end. Training bigram support was 100% precisely because the one repeated pair exists in training. The time MLP receives nonzero gradients, but changing sigma or context did not change the full-noise argmaxes. These data do not implicate a broken conditioning connection.
- The unchanged [AR reference](stories.md#post-hoc-check-on-all-held-out-blocks) achieved 4.952 teacher-forced validation NLL, 19.46% accuracy, 0.379 nats/token context gain and 35.2% repeated trigrams. AR sees earlier clean tokens within each block. It is **not** ranked as though it had to reconstruct missing tokens in parallel.

## Optimization and loss contributions

Raw gradient norms are measured before clipping. The time column is the median L2 norm on the noise MLP only. Train changed share sums loss over the 45,004 changed positions divided by total loss across all 90,112 targets in each run. Retained share is its complement. The two parts use the actual objective, not a surrogate CE for DUO.

| Model / LR | Validation loss at 32 → 64 → 128 updates | Grad median / p95 / max | Time | Clips /128 | Train changed share |
|:---|:---|:---|---:|---:|---:|
| CE 0.0001 | 7.156 → 6.137 → 5.306 | 2.57 / 3.74 / 4.93 | 0.310 | 0 | 51.4% |
| CE 0.0004 | 5.794 → 4.604 → 3.769 | 3.59 / 5.22 / 7.09 | 0.313 | 0 | 64.3% |
| CE 0.0008 | 5.487 → 4.315 → 3.704 | 2.34 / 3.43 / 4.56 | 0.375 | 0 | 66.8% |
| DUO 0.0001 | 7.694 → 6.557 → 6.343 | 3.33 / 6.13 / 14.71 | 0.226 | 3 | 90.9% |
| DUO 0.0004 | 6.444 → 6.386 → 6.380 | 2.89 / 6.34 / 11.13 | 0.213 | 1 | 90.7% |
| DUO 0.0008 | 6.449 → 6.387 → 6.388 | 2.43 / 5.33 / 9.02 | 0.199 | 0 | 90.6% |

Replay on the final native validation draw (2,925 retained and 2,707 changed) reproduces each recorded scalar within 0.0001. This draw uses sampled times and latent feedback, unlike the fixed-time single-pass probes above.

| Model / LR | Mean loss retained / changed | Retained / changed loss share | Changed contribution to total by timestep quarter, low → high |
|:---|:---|:---|:---|
| CE 0.0001 | 4.534 / 6.140 | 44.4 / 55.6% | 3.4 / 13.4 / 15.4 / 23.4% |
| CE 0.0004 | 1.172 / 6.576 | 16.1 / 83.9% | 5.4 / 20.5 / 23.6 / 34.4% |
| CE 0.0008 | 1.059 / 6.562 | 14.9 / 85.1% | 5.9 / 21.6 / 23.8 / 33.8% |
| DUO 0.0001 | 0.978 / 12.139 | 8.0 / 92.0% | 29.2 / 28.0 / 18.5 / 16.3% |
| DUO 0.0004 | 1.009 / 12.184 | 8.2 / 91.8% | 29.1 / 28.1 / 18.5 / 16.2% |
| DUO 0.0008 | 1.038 / 12.170 | 8.4 / 91.6% | 28.9 / 28.0 / 18.5 / 16.2% |

The loss split does **not** imply the same gradient split. DUO did not neglect changed tokens in the loss, and this sweep shows no persistent gradient clipping. At the selected DUO rate, changed positions below t=0.5 contributed 56.9% of total validation loss versus 34.7% from the upper half. A useful next diagnostic is to compare independent versus upstream stratified timestep draws at fixed weights and measure gradient variability across draws. This is a proposed variance check, not a claim that stratification will improve generation.

## Decision and reproducibility

The six fits used 589,824 aligned input slots and 277.6 seconds of timed steps on the RTX 3050 Laptop (4,096 MiB). Across trials throughput was 1,777–2,660 slots/s and peak PyTorch allocation 902–1,335 MiB including evaluation. At the selected rates, a million input slots would take about **7.4 minutes CE + 6.3 minutes DUO**, plus validation, samples and I/O. This is an extrapolation for the same 96-slot windows, not a recommendation. Neither arm qualified; no 1M run or adaptive test was launched.

Use the [existing environment and story artifacts](stories.md#reproduction), including the prior three final checkpoints. For the reference audit, use a local Basil checkout containing the pinned commit; the script reads it without switching branches. Run from the repository root. The second command trains the six short fits; the others are evaluation/reporting only.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
python -m scripts.story_audit --repo tmp/basil --out runs/sweep-replica/audit.json
python -m experiments.story_sweep --root runs/sweep-replica
python -m scripts.story_selection --root runs/sweep-replica
python -m scripts.story_sweep_report --root runs/sweep-replica
```

Recorded results are under `runs/story-sweep/`. For a new fit use a fresh destination. Each trial contains `updates.json`, `curve-{32,64,128}.json` including generated samples, `step64.pt` and `step128.pt` with weights and optimizer, `finished.json` including checkpoint digest, and `diagnostics.json`. The common files are `protocol.json`, `audit.json`, `selection.json` and `recovery.svg`. Run the last two commands without `--root` to analyze the saved fits. Old arithmetic and story checkpoints were read only.
