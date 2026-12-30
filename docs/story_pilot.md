# TinyStories: Basil sampling and one million input tokens per objective

**30 December 2026 · fixed four loops · one training seed · validation only**

Both models learned to use context after the short screen. Neither yet provides a reliable generation baseline for adaptive depth. At 1M, denoising CE recovered **14.53%** of changed validation tokens and original DUO **10.49%**, versus **6.78%** for the training mode. Neither reconstructed any complete eight-token reference block in one pass. Native continuations contain broken phrases (CE) or a very small vocabulary (DUO). No calibration, reserved test evaluation, adaptive policy or additional training beyond 1M was run.

[Predeclared protocol](research_plan.md#official-timestep-sampling-and-tinystories-pilot--2026-12-30) · [Earlier independent sweep](story_sweep.md) · [Reference audit](reference.md) · [Local learning curves](../runs/story-pilot/learning.svg) · [Local results](../runs/story-pilot/report.json)

## Isolating the timestep sampler

In [sample_block_times](../minibasil/diffusion/duo.py) set `timestep_sampler = "stratified"` in a training configuration's `[train]` table; `"independent"` remains the backward-compatible default. The [pilot](../configs/story_pilot.toml) selects stratification with its own `sampler` field. No changes to the model, ELBO, denoising CE, or native decoder.

For each **microbatch** of B rows and L blocks per row, draw N = BL independent uniforms. Independent sampling uses them directly. Basil assigns draw i to stratum (i + uᵢ)/N for i = 0,…,N−1 and applies a random permutation before reshaping. Both use t = 0.001 + 0.999u. Draw before masking, including prompt and padding blocks. One time per block, not per token; neither accumulate strata across forwards nor reuse a grid across updates. Each position is marginally uniform; the draws are dependent. There is no new importance weight. Preserve the DUO derivative and normalize sums by total scored tokens across accumulated microbatches.

[Tests](../tests/test_timestep_sampler.py) compare sequential 8×12, 8×12, 3×2 and 1×1 draws bit for bit with both modes of pinned Basil on CPU and CUDA. Uneven accumulated microbatches use separate 9- and 6-stratum draws: accumulated output gradients agree with the joint sum divided by 80 scored tokens. A separate stratified test checks the two passes, corruption, sigma, masked loss and gradient against the PyTorch reference. The pilot uses one microbatch per update.

**Matched screen:** 128 updates, 98,304 input slots, seed 42. Same initial parameter digest, frozen BPE, first 1,024 stories and order, AdamW, learning rate within objective, BF16, latent feedback and update seeds as the archived [selection](../runs/story-sweep/selection.json). Stratification's permutation consumes RNG, so subsequent training noise is not identical across samplers. Evaluation draws are identical. This is the matched sampler comparison; there is **no independent 1M arm**. LR selection was performed with independent draws, not reoptimized for stratification.

| Objective / LR | Gradient variance: independent → stratified | Reduction | Recovery: independent → stratified | Paired Δ, percentage points (95% CI) |
|---|---:|---:|---:|---:|
| CE 0.0001 | 2.565 → 2.548 | 0.66% | 6.55 → 6.25% | −0.30 [−0.66, +0.04] |
| DUO 0.0008 | 8.889 → 3.492 | 60.71% | 6.78 → 4.21% | −2.58 [−3.78, −1.39] |

[Variance measurement](../experiments/timestep_check.py): freeze each independent winner and the first eight training windows. For 32 stochastic backward passes per sampler, accumulate Σᵢ‖gᵢ−mean(g)‖²/31 with Welford updates, before clipping. This estimates the trace of the gradient covariance **conditional on one batch and checkpoint**, including corruption, latent dropout and random recurrent state. It is not the variance of gradient norms (CE 0.00220 → 0.00346; DUO 3.535 → 0.448), nor evidence of consistently faster convergence. DUO switched from one constant token at 98K to periods at 100K; such a change can move top-1 sharply without improving language understanding. We continued both stratified arms for fidelity to Basil, not because they won the screen.

## Positive control and remaining differences from Basil

The final small-set DUO check used fresh seed 321, the earlier arithmetic tokenizer and eight fixed direct-answer questions, twice each per update, LR 0.0004, clip 10, stratified times, three native batch-one generation streams and no answer constraints. At 75/150/225/300 updates the preceding 75-step mean losses were 2.719 / 0.834 / 0.091 / 0.032 and correct native generations **0 / 16 / 21 / 24 out of 24**. At 115,200 aligned slots it passed the 23/24 criterion. These are repeated decodes of eight memorized items, not 24 independent examples or held-out reasoning. The earlier 75-step miss is compatible with slow fitting. This does not isolate a sampler benefit at 300 updates.

Pinned [Rhine AI Lab Basil](https://github.com/Rhine-AI-Lab/basil/tree/4df164f4ad5c331e0c702e3b9184942864496357), especially `src/basil_train/titan/models/duodit/model.py`, `src/basil_train/configs/duodit_1b_w2048.toml` and `src/basil_train/configs/stages/pretrain.toml`. [Executable audit](../scripts/story_audit.py) checked the sampling floor, log-linear schedule and derivative, replacement including accidental matches, mask, detached latent, paired positions, token weighting and confidence commits. Native independent DUO loss 5.02736712 vs oracle 5.02736759 over 352 scored targets; maximum absolute logit-gradient error 6.52×10⁻⁹. Eight confidence passes per archived model matched the upstream commit rule, time progression, latent reuse and reset. No identified numerical or implementation blocker. This is not full-system parity.

| Component | Official pretraining | This diagnostic |
|---|---|---|
| Model | 1B, width 2,048, 14 layers, 5 shared, vocabulary 65,536, block 32 | Unmodified 14,896,768, width 384, 1+2+3 unique layers, vocabulary 4,096, block 8 |
| Loop schedule | One depth sampled from 1–4 per training microbatch | Fixed 4 (12 executed layers per forward); same depth for detached and graded passes |
| Data | Packed 8,192-token rows, 1,048,576 tokens/update | One window per story, ≤96 slots, first block clean, ≤768 input slots/update |
| Optimization | Matrix Muon with split QKV plus AdamW, selective decay, clip 1, 2,000-step warmup and final 18.6091% linear decay, EMA 0.999 | AdamW on all parameters, β=(0.9,0.95), decay 0.1, clip 10, constant selected LR, no EMA |
| Conditioning | 90% training latent retention, full retention in eval | Same training rate; historical TinyStories validation loss keeps 90% at fixed seed 480 and independent times for comparability. Initial recovery probes have no feedback. Unscored noisy prompt copy uses zero sigma, inaccessible to scored queries. |
| Systems | Distributed packed execution and optimized kernels | Single GPU, dense attention, FP32 objective math, no KV cache; decoding recomputes prefixes. No fused-kernel or bitwise end-to-end training equivalence claimed. |

## Controlled training and evaluation

The [data extension](../data/story_pilot.py) verifies the original 4 MiB train prefix within a 24 MiB prefix of TinyStories revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`. It adds 9,395 windows from new stories, excluding all earlier story IDs and 32-token prefixes. The tokenizer is unchanged. One pass over 10,419 stories, 1,305 updates per arm, **1,000,000 input slots / 916,648 scored targets**. Partial rows end on block boundaries without synthetic EOS. Each arm resumed its own weights and AdamW moments from 98,304. The same data order, shape, seed schedule and noise sampler apply across objectives. LRs differ by design: a comparison of selected configurations, not an isolated loss effect.

Same 64 validation stories × 11 block starts = 704 blocks / 5,632 positions. Average changed-only accuracy equally over t = 0.1, 0.25, 0.5, 0.75 and a uniform start. Exclude accidental matches from changed-only accuracy; uniform token accuracy includes them. Uniform input is drawn independently of the target, not the near-uniform training endpoint. Context gain is rotated-prefix minus correct-prefix NLL at uniform start, in nats/token, with identical noise and initial states. Higher is better. The [report](../scripts/story_pilot_report.py) checks paired per-story changed counts and mode hits, generation IDs, hashes and finite updates. Intervals use 10,000 paired story bootstraps across all noise levels, conditional on one training seed and these draws. They exclude between-fit variance and selection uncertainty.

| Arm | Slots | Train / val loss | Changed | Uniform token | Uniform NLL | Context gain | Repeat-3 | Distinct-2 | Peak MiB | Slots/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CE | 100K | 5.444 / 5.271 | 5.94% | 6.18% | 6.392 | +0.0022 | 51.70% | 31.52% | 752 | 1,665 |
| CE | 250K | 4.328 / 3.655 | 4.71% | 5.27% | 6.287 | +0.0345 | 0.57% | 88.04% | 1,073 | 2,348 |
| CE | 500K | 3.516 / 3.137 | 8.61% | 7.16% | 5.975 | +0.3264 | 0% | 96.20% | 1,073 | 2,662 |
| CE | 1M | 3.089 / 2.795 | 14.53% | 9.32% | 5.754 | +0.7181 | 0.57% | 97.28% | 1,073 | 3,093 |
| DUO | 100K | 6.225 / 6.399 | 6.78% | 6.50% | 6.155 | −0.00008 | 95.45% | 4.35% | 815 | 2,094 |
| DUO | 250K | 6.143 / 6.301 | 6.78% | 6.50% | 6.081 | +0.0013 | 95.45% | 4.35% | 1,334 | 2,548 |
| DUO | 500K | 6.109 / 6.215 | 7.20% | 6.45% | 6.033 | +0.0959 | 92.05% | 6.52% | 1,330 | 2,723 |
| DUO | 1M | 5.861 / 5.690 | 10.49% | 6.59% | 5.939 | +0.3009 | 14.20% | 60.33% | 1,330 | 3,072 |

Train loss is target-weighted over the last interval (only three updates from 98,304 to 100K). Validation is the fixed sampled objective, not uniform NLL. CE and DUO loss scales are **not** comparable. Peak PyTorch allocation covers each training interval, not device-wide utilization. Cumulative throughput excludes evaluation and checkpoint I/O. Windows 11, Python 3.12.10, PyTorch 2.9.1+cu128, RTX 3050 Laptop 4,096 MiB. Timed steps: 323.30 s CE + 325.49 s DUO, 0.180 GPU-hours combined. Finite pre-clip norms throughout; 62/1,305 CE and 9/1,305 DUO updates clipped. DUO had an isolated norm of 128.15 at step 75 (median 1.64); no sustained explosion. Neither arm triggered the two-interval plateau stop.

At 1M the paired advantage over the mode was **+7.75 pp** [6.33, 9.28] for CE and **+3.71 pp** [2.80, 4.63] for DUO. CE minus DUO was +4.04 pp [2.71, 5.41]. The uniform mode scored 6.50%. Smoothed unigram NLL was 6.082 frozen at 98,304 and 6.021 when refit on all training targets. Both models beat both marginal baselines in NLL, although DUO barely beat the uniform top-1 mode. For reference only, [earlier AR](stories.md) scored 19.46% teacher-forced top-1 at 98,304 slots; it sees true preceding tokens inside each block and is not an exposure-matched 1M competitor.
