# Final DUO scaling study · MiniBasil

**Verdict: close the study at 20M.** DUO learned to denoise, but it did not establish reliable generation. At four loops, 29.43% changed-token recovery translated into only 9.72% native token accuracy and 0/384 both-correct fact-pair draws. No fixed depth solved the paired task. The prerequisite for testing adaptive inference failed; this is **not** a finding that adaptive inference itself failed. No more training, threshold fitting or reserved-test scoring.

[Learning curves](../runs/duo-final/curves.svg) · [Fixed-depth trade-offs](../runs/duo-final/pareto.svg) · [Detailed measurements and paired intervals](../runs/duo-final/summary.json) · [Cost and eligibility audit](../runs/duo-final/audit.json) · [Final checkpoint](../runs/duo-final/duo/tokens-20000000.pt)

[Decision rules](research_plan.md#final-duo-scaling-protocol--frozen-before-any-update) · [Training and scoring](../experiments/duo_final.py) · [Analysis](../scripts/duo_final_report.py) · [Local protocol](../runs/duo-final/protocol.json)

## Question and prior evidence

Does more training of the **original DUO objective** establish a sufficiently reliable generator for testing adaptive recurrence? Denoising, free generation, and the ability to use a particular fact are different outcomes. A reduction in work relative to four loops alone is not success.

- The [arithmetic pilot](pilot_results.md) eliminated padding collapse but got 0/45 at every depth. A cheap always-exit policy on an unsuccessful model could not demonstrate preserved reasoning.
- The [arithmetic curriculum](arithmetic.md), [scalar](numerical.md) and [token-value](token_value.md) diagnostics remain separate from DUO. The [fixed-set controls](baseline.md) and [initial story comparison](stories.md) distinguished memorization from held-out generation. The [optimization sweep](story_sweep.md) preceded the longer runs; the [frozen decoder study](story_decoding.md) identified early commitment errors that random ordering or revisable predictions did not resolve.
- The [sampler audit](story_pilot.md) found a 60.71% reduction in conditional DUO gradient variance on one frozen batch, not a short-budget recovery improvement. The [continuation](story_continuation.md) and [conditioning study](story_noise.md) separated denoising gains from iterative commitment errors. Using full noise at inference could improve token matches while reducing diversity and context sensitivity. We did not substitute that setting.
- The [alignment comparison](story_alignment.md) and [5M CE series](story_scale.md) are **closed**. Generated-commitment CE improved second-pass predictions, NLL and calibration. At 5M its native advantage over plain CE was +0.18 pp (paired 95% interval −0.36 to +0.73); confirmation −0.14 pp. Recovery was 25.70% vs 27.11%, native accuracy 10.18% vs 9.996%, both sides correct 3 vs 0 of 384 pair draws. No coherent example passed the earlier 72-excerpt review. The exploratory adaptive policy at 2M was more expensive and slower than fixed two. Neither CE branch was trained further or used to generate DUO inputs.

## Controls and reproducibility

**Lineage.** The [1.5M parent](../runs/story-continue/duo/tokens-1500000.pt) SHA-256 is `b602634cff779f62ff4a1aebae7eaa5105c05fcc3ad5a46f0e2233f61bbd917a`. Strict load of 14,896,768 parameters and all 73 AdamW moment states at update 1,957. Checkpoint cursor, protocol and parent hashes checked on restore. Offset zero at four loops must reproduce archived native accuracy and match selection NLL within 1e−5 before training.

**Fidelity.** [Reference audit](reference.md) and [sampler tests](../tests/test_timestep_sampler.py), Basil revision `4df164f4ad5c331e0c702e3b9184942864496357`. The [unmodified ELBO](../minibasil/diffusion/duo.py) uses the original derivative weighting and per-scored-token normalization. Draw one time per block by permuting jittered uniform strata across each microbatch, then scaling to [0.001, 1). Uniform replacement, clean-prefix block mask, 90% detached latent feedback, four training loops, one prelude, two shared core layers and three coda layers. BF16, AdamW LR 0.0008, betas (0.9, 0.95), decay 0.1, global norm clip 10. One training trajectory; seed 62000 + cumulative update. This is a reduced model with its own tokenizer, data, optimizer and single-GPU implementation, **not** a reproduction of Basil-1B performance.

**Exposure.** Through 5M use the exact 3.5M new-to-DUO input slots of the previous CE series, in order. Then use the [pinned extension](../data/duo_final.py) (304 MiB, SHA-256 `cc7134e92af92624e8d67923b7012756d7397e079adfaa0a2d4e8aaad4aa9f89`, seed 7735). It matches the previous 80 MiB prefix byte-for-byte. One window per normalized training document; exclude previous training, tokenizer and cached validation documents, 16-token overlap with held-out panels and 32-token overlap with accepted training windows. Exact checks, not semantic filtering. Each 250K interval: 2,605 windows of up to 96 slots, first eight unscored, 229,160 targets and 326 updates. Save weights and optimizer every interval. Prepared windows beyond a stop do not count as training.

**Stopping.** Compare each four-loop milestone to its predecessor, starting with 1.5M. Progress means +0.5 pp native accuracy or −0.05 nats write NLL with the same direction on confirmation, +1 pp both-correct, or +2 pp free facts with nonzero both-correct. Stop without progress if changed-token recovery gains less than 1 pp, or after two such consecutive weak milestones regardless of recovery. Hard cap 20M. Halt on nonfinite training or evaluation, or three consecutive updates above loss 20 or gradient norm 1,000. No retry on instability.

**Adaptive gate.** At the endpoint require ≥10% native on both story panels, ≥10% free facts, ≥5% both correct, ≥55% two-choice, ≤5% repeated trigrams and ≥6/12 coherent excerpts. Only a passing model qualifies for validation-only stopping calibration and comparison with every fixed depth. Require a non-dominated point saving ≥20% estimated work vs the cheapest competitive fixed alternative within 2 pp accuracy and without material quality loss. No test-set selection.

## What was measured

- **Recovery**: macro-average over changed positions at five fixed noise levels (0.1, 0.25, 0.5, 0.75, full); accidental matches excluded. Training-mode frequency baseline 6.78%. This is not the model's accuracy starting from a random block.
- **Native generation**: 64 validation stories × 11 clean prefixes × eight live positions × three matched RNG streams (offsets 0/100000/200000). Uniform initialization, native decreasing conditioning 1/0.75/0.5/0.25 and two confidence commitments per pass. Score the first proposal and actual final writes, with misses after EOS. Predictive NLL (nats) and 20-bin top-1 calibration error (ECE) use the distribution at commitment, **not** joint sequence likelihood. A separate counterfactual corrects only previous writes to estimate repair benefit; oracle tokens never enter actual generation. Rotate prefixes without changing noise to measure context sensitivity. Confirmation uses 64 disjoint validation stories, one draw at offset 300000; used for stopping, not a sealed test.
- **Deterministic tasks**: 32 minimal pairs each for color recall, entity–place binding, state updates and word copying. Each [pair](../runs/story-noise/sentence-pairs.json) changes the required single-token answer, holding noise fixed. Score unconstrained first-token hits and both variants correct. Also compare true and foil logits, half credit for ties. Fixed preferences score 50% in expectation on this balanced comparison. A prediction change alone does not imply a correct change.
- **Free text**: 24 new tokens after a 32-token prefix, truncated at EOS; average within-response repeated trigram and unique bigram fractions over 192 continuations. Shuffle the same first four prompts × three draws per milestone with labels hidden. Require two connected grammatical clauses relevant to the prompt. This is an assistant assessment, not independent human annotation.
- **Uncertainty**: 10,000 paired bootstrap replicates over stories (average draws within story, recompute ECE from signed bin sums) or pairs within task. Intervals reflect limited validation panels, not training-seed variance. Repeated checkpoints and comparisons are descriptive, without multiplicity correction. Reserved assessment remains closed.

## Results: a better denoiser, not a reliable generator

### Four-loop development trajectory

| Cumulative | Recovery | First proposal | Native final | Confirmation | Write NLL | Confirm NLL | ECE | Repair gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5M | 14.83% | 8.66% | 6.04% | 5.89% | 6.715 | 6.747 | 4.95% | 4.76 pp |
| 5M | 22.63% | 10.25% | 7.44% | 7.21% | 6.713 | 6.756 | 13.15% | 7.42 pp |
| 10M | 26.52% | 11.46% | 8.55% | 8.15% | 6.694 | 6.798 | 16.96% | 8.52 pp |
| 15M | 26.78% | 11.79% | 8.95% | 8.29% | 6.595 | 6.694 | 16.42% | 8.62 pp |
| 20M | 29.43% | 12.31% | 9.72% | 9.14% | 6.586 | 6.715 | 15.21% | 8.49 pp |

**Why the run continued.** At 5M and 10M, native accuracy rose by +1.40 pp [0.79, 2.02] and +1.11 pp [0.48, 1.72], also improving on confirmation. At 15M, accuracy (+0.40 pp) and recovery (+0.26 pp) missed the continuation thresholds, but write NLL fell by 0.099 nats [0.032, 0.164] and by 0.104 on confirmation. That qualified under the predeclared rule. At 20M, native accuracy rose +0.77 pp [0.08, 1.41]; confirmation +0.85 pp [−0.11, 1.86]. The change in write NLL was inconclusive (−0.009 nats [−0.077, +0.058]), and confirmation NLL rose. **The hard cap ended the run**, not a failure of the stability checks. No interval qualified on the fact criteria.

**Noise matters.** At 20M the model beat the training mode by 22.65 pp [21.01, 24.36] in average recovery, but performance depended strongly on available information. The full-noise column uses changed positions on one draw; the first proposal above uses all positions on three draws.

| Cumulative | t=.10 | .25 | .50 | .75 | Full noise |
|---|---:|---:|---:|---:|---:|
| 1.5M | 20.22% | 17.99% | 15.33% | 11.86% | 8.77% |
| 5M | 32.47% | 29.37% | 24.29% | 16.97% | 10.05% |
| 10M | 37.85% | 35.46% | 28.01% | 19.66% | 11.61% |
| 15M | 38.03% | 35.54% | 28.87% | 19.71% | 11.74% |
| 20M | 42.86% | 39.65% | 31.01% | 21.46% | 12.18% |

**Commitment remained a bottleneck.** First-pass NLL improved from 5.845 to 5.311, but the penalty between first proposal and commitment increased from 0.870 to 1.276 nats. At 20M, accuracy on the two newly chosen positions on each successive pass was 24.55%, 9.45%, 3.36%, 1.96%. These are different positions ordered by confidence, not repeated estimates on the same tokens. The separate repair counterfactual still added 8.49 pp across positions. That supports error propagation, not a claim that correcting early writes is feasible at inference. The model's 25.04% average confidence exceeded 9.83% raw write accuracy; ECE improved from 10M but was far worse than at 1.5M. No complete eight-token reference block matched at four loops in any milestone's 2,112 draws. Open-ended stories admit alternative valid continuations, so this alone would not prove failure.

### Does the model use the right fact?

| Cumulative | Free / 768 | Both / 384 | Two-choice | True-prefix NLL gain | Repeat-3 | Distinct-2 | Coherent / 12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.5M | 41 | 0 | 50.33% | 0.693 | 4.12% | 84.54% | 0 |
| 5M | 43 | 0 | 50.20% | 1.121 | 3.84% | 89.33% | 0 |
| 10M | 5 | 0 | 50.65% | 1.490 | 2.65% | 91.73% | 0 |
| 15M | 37 | 0 | 52.93% | 1.527 | 3.15% | 91.19% | 0 |
| 20M | 50 | 0 | 53.06% | 1.588 | 1.96% | 93.66% | 0 |

The correct story prefix increasingly helped compared with a rotated one. At 20M it improved native accuracy by 8.13 pp. Yet the model changed its answer on only 8.59% of fact-pair draws and never got both answers right. All 50 hits were **park** (32), **red** (13) or **beach** (5). At 1.5M and 5M every hit was **park**. The collapse to five hits at 10M reflects the fragility of single-answer scores. Zero paired hits is an observed count, not a population probability; a naive bootstrap on all zeros cannot give an informative upper bound. There are 128 distinct pairs, not 384 independent ones.

| 20M task | Free hits / 192 | Both / 96 | Two-choice |
|---|---:|---:|---:|
| Color recall | 7 | 0 | 47.92% |
| Entity–place binding | 37 | 0 | 50.00% |
| State update | 6 | 0 | 50.00% |
| Word copying | 0 | 0 | 64.32% |

Copying shows why candidate preference is insufficient: the correct word often outranked the foil but never won unconstrained decoding. Lower repetition also did not imply coherence. In [shuffled review](../runs/duo-final/review.json) no excerpt sustained two connected, grammatical clauses grounded in the prompt. [Ratings and borderline calls](../runs/duo-final/coherent.json) were recorded before inspecting the [key](../runs/duo-final/key.json). Labels were hidden, but earlier outputs had been available and some fragments may be recognizable. Four shared prompts are a small qualitative check, not a population estimate.

- After Freddy is invited to help paint, 20M sample 46: “. She was excited and angry. She protected the stick and the park. Then, she started to pick the ball”. The emotional cue survives; the activity does not.
- After the box with a kitchen faucet and the prefix ending “Mia's”, 20M sample 37: “ mom was excited to see a big job. She smiled. She was so excited to see the plate.” Local syntax improves without maintaining the object.

## Fixed-depth inference and the adaptive decision

Same checkpoint at each row, identical story blocks and draws; no retraining for shorter depths. Entries are native accuracy, then commitment NLL in nats.

| Cumulative | 1 loop | 2 loops | 3 loops | 4 loops |
|---|---:|---:|---:|---:|
| 1.5M | 5.40% / 6.737 | 5.71% / 6.755 | 5.99% / 6.730 | 6.04% / 6.715 |
| 5M | 7.40% / 6.597 | 7.45% / 6.664 | 7.50% / 6.685 | 7.44% / 6.713 |
| 10M | 8.33% / 6.580 | 8.71% / 6.638 | 8.60% / 6.674 | 8.55% / 6.694 |
| 15M | 9.07% / 6.487 | 9.23% / 6.528 | 9.05% / 6.568 | 8.95% / 6.595 |
| 20M | 9.21% / 6.530 | 9.80% / 6.550 | 9.81% / 6.569 | 9.72% / 6.586 |

| 20M depth | Difference vs four, pp [95%] | Free facts | ECE | Layer executions | Estimated GFLOPs/block | 704 blocks | Output slots/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | −0.51 [−0.97, −0.04] | 5.73% | 14.64% | 16,896 | 5.51 | 1.263 s | 4,461 |
| 2 | +0.08 [−0.27, +0.43] | 6.90% | 14.95% | 22,528 | 7.35 | 1.703 s | 3,308 |
| 3 | +0.09 [−0.13, +0.30] | 6.38% | 15.16% | 28,160 | 9.19 | 2.075 s | 2,715 |
| 4 | Reference | 6.51% | 15.21% | 33,792 | 11.04 | 2.515 s | 2,239 |

The [cost model](../minibasil/modeling/cost.py) charges 4 × (1 + 2 × depth + 3) layer executions per sequence per block, including recomputed prefix, recurrent injection, noise conditioning, latent feedback, coda and vocabulary readout per pass plus confidence selection. Total estimated work per 704-block panel: 3.88, 5.18, 6.47 and 7.77 TFLOPs. [Synchronized timings](../experiments/story_mismatch.py) cover the native block calls on one stream, 11 batches of 64; not batch-one latency, preprocessing, oracle repair or evaluation instrumentation. Timing is a single sweep, sensitive to laptop load. Counts are sequence-layer executions, not kernel launches. [All depths and timings](../runs/duo-final/summary.json) · [Accuracy and NLL vs work](../runs/duo-final/pareto.svg).

**Two loops were competitive.** They needed 33.4% less estimated work and 32.3% less measured panel time than four at 20M. Three loops produced just one more matching position than two across 16,896 scored slots. The paired intervals do not establish a real advantage for either over four. One loop had the lowest NLL at every milestone from 5M onward, at some cost in final accuracy at 20M. Four was not a defensible sole comparator.

**Adaptive inference was not run.** Only repetition passed the seven-part screen. Both story panels, free facts, both-correct, candidate preference and coherence failed. No fixed depth got a single fact pair entirely right at any milestone. There are no new adaptive measurements or savings to report. A fixed-depth cost reduction cannot be called an adaptive result.

## Training cost, integrity and limits

Windows 11, Python 3.12.10, PyTorch 2.9.1+cu128, CUDA 12.8, NVIDIA GeForce RTX 3050 Laptop GPU, 4,096 MiB detected. Values below apply to the added interval only; loss is the target-weighted training DUO loss, not validation NLL.

| Interval | Updates | Loss | Clipped | Peak allocated MiB | Slots/s | Timed minutes | Est. PFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.5→5M | 4,564 | 4.646 | 79 | 989.2 | 2,283 | 25.55 | 1.467 |
| 5→10M | 6,520 | 4.247 | 218 | 985.7 | 3,275 | 25.45 | 2.095 |
| 10→15M | 6,520 | 4.049 | 259 | 985.7 | 3,568 | 23.35 | 2.095 |
| 15→20M | 6,520 | 3.924 | 302 | 985.7 | 3,194 | 26.09 | 2.095 |

The continuation used 18.5M nonpadding input slots, 16,957,840 supervised targets and 24,124 updates. **6,026.6 synchronized training seconds (1.674 GPU-hours)**, 3,070 slots/s, estimated 7.752 PFLOPs. Including the parent: 6,530.9 training seconds (1.814 GPU-hours). Timing includes batching, forward/backward, optimizer and safety checks; excludes data preparation, checkpoint I/O, evaluations and general wall-clock overhead. Peak denotes PyTorch allocated memory, not reserved memory or total device use. Estimated compute counts a detached latent forward plus approximately three times a feedback forward for forward/backward; not hardware counters, optimizer, scalar loss arithmetic, or a monetary/energy estimate. Clipping occurred on 858 updates (3.56%); maximum pre-clip norm 120.33, maximum update loss 17.75. No instability stop.

The [audit](../runs/duo-final/audit.json) verified the parent, 74 descendant checkpoint hashes and cursors, 60 extension files, milestone decisions, matched draws and both previous CE endpoints. The [20M snapshot](../runs/duo-final/duo/tokens-20000000.pt) at step 26,081 has SHA-256 `fc25322c0eb00bd745fa26c567baa1d1f66dd4ed586b1eede900481a08354194`. Its weights and all 73 optimizer states passed a strict reload. All **123 tests passed** including the original 116 and [seven new checks](../tests/test_duo_final.py).

**Interpretation.** The contrast between partial corruption, pure noise and later writes is consistent with reliance on visible tokens and sensitivity to earlier errors. It does not identify a single cause. The study cannot separate model capacity, optimization, limited pretraining and decoding effects; neither can it establish that another budget would solve them. The 5M CE and DUO endpoints share exposure after 1.5M but not optimizer history or learning rate; no causal ranking of objectives follows. One small model trajectory, synthetic templates, short samples and repeatedly consulted development panels limit generality. There is no evidence here of reliable arithmetic reasoning, robust story generation or quality-preserving adaptive savings.

**Recommended action: archive this result and stop.** Keep the 20M reference and the fixed-depth cost frontier as the outcome. Do not extend the budget or tune an exit policy on these failures. A future study would need an independently established generation baseline and would have to beat competitive cheap fixed policies after paying every extra readout and stopping cost.

## Reproduction

Local outputs under [the final run](../runs/duo-final/) are Git-ignored. Use the project environment and the existing [DUO parent](story_continuation.md), [noise controls](story_noise.md) and [CE data and protocols](story_scale.md#reproduction). To verify the existing run **without training**:

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
python -m scripts.duo_final_report
python -m pytest -p no:cacheprovider -q
```

For an independent replay only, with the prerequisites above, a new root prepares a 304 MiB pinned prefix and up to 74 optimizer snapshots (allow roughly 14 GB free). Do not substitute a CE parent. The trainer resumes verified intervals and enforces the same stops.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
$run="runs/duo-final-replica"
python -m data.duo_final --root $run
python -u -m experiments.duo_final --root $run
python -m scripts.duo_final_report --root $run
```

Score `review.json` before reading `key.json`. Save `coherent.json` with the SHA-256 of the review bytes as `review_sha256` and a list of qualifying one-based indices as `passed_one_based`, then rerun only the report command. A missing rating is not treated as a negative rating. Keep the assessment split sealed.
