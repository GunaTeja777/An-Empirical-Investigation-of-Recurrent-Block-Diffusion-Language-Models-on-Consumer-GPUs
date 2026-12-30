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

## What happened between prediction and generation?

[Fixed-depth block replay](../scripts/story_block_replay.py) starts each of the 704 blocks from the same uniform tokens and recurrent seeds used for the first-pass probe. It vectorizes the stock one-block decoder: propose an answer for each open token, commit the two most confident, carry the latent, never revise committed tokens. No target enters decoding. Report the entire proposal after each forward (previous commits plus current predictions); the fourth column of predictions is the fully committed result. Positions after early EOS count as misses. First-pass raw hit counts matched the saved uniform probes at all eight checkpoints. A batch-one test compares the replay with native decoding. These are **denoising passes**, not comparisons of recurrent depth.

| Model | Slots | Pass 1 | Pass 2 | Pass 3 | Pass 4 | Final exact blocks |
|---|---:|---:|---:|---:|---:|---:|
| CE | 100K | 6.18% | 6.20% | 6.07% | 5.93% | 0/704 |
| CE | 250K | 5.27% | 4.56% | 3.89% | 3.55% | 0/704 |
| CE | 500K | 7.16% | 4.49% | 4.12% | 3.89% | 0/704 |
| CE | 1M | 9.32% | 7.00% | 6.46% | 6.37% | 0/704 |
| DUO | 100K | 6.50% | 6.50% | 6.50% | 6.50% | 0/704 |
| DUO | 250K | 6.50% | 6.50% | 6.50% | 6.50% | 0/704 |
| DUO | 500K | 6.45% | 6.55% | 6.55% | 6.55% | 0/704 |
| DUO | 1M | 6.59% | 5.68% | 5.54% | 5.58% | 0/704 |

At 1M CE lost 166 net matches (525 → 359 of 5,632); ignoring truncation would restore only five. DUO lost 57 (371 → 314) with no early EOS. These scores measure agreement with **one** valid continuation, not the full set of plausible stories. The observed deterioration is not proof of a decoder defect. The model sees true retained words in training, but its own selected words in later generation passes. At half corruption CE recognized 95.34% of retained tokens versus 15.33% of changed ones; DUO scored 11.12% versus 10.83%. At t = 0.1 / 0.25 / 0.5 / 0.75 / uniform, changed-only recovery was 18.00 / 17.47 / 15.33 / 12.57 / 9.31% for CE and 14.10 / 12.48 / 10.83 / 8.45 / 6.59% for DUO. The benefit from known context does not directly translate to recovering a new block.

**Native free generation.** Eight fixed 32-token validation prompts, 24 new tokens each, four recurrent loops per forward, two confidence commits per pass. Repetition is one minus unique/total trigrams within each continuation, averaged over prompts. CE at 250K already showed low repetition despite mostly disconnected words. DUO produced 192/192 periods at 100K and 250K, 188/192 at 500K, then 40/192 at 1M. At 1M CE used 97 distinct token IDs and DUO only 15. Generation throughput was 38.25 and 39.20 tokens/s respectively, including synchronized batch-one decoder wall time; spot measurements, not a speed comparison.

Same prompt ending: **“…faucet for the kitchen sink. Mia's”**. Unedited generated text at 1M:

- CE: “ naughty on the theAt. The was very happy and he it paper. purple, he got up and blanket thended”
- DUO: “ mom the the big mom and the and the. They the the big. She was very the big and the the the”

The [existing gate](../evaluation/stories.py) uses the 32-token prefix probe and a frozen bigram set from the original 1,024 training windows. CE failed training-bigram support (52.72% vs 59.51% required); DUO failed distinct bigrams (60.33% vs 65%). Both had ordinary output length 24. Neither generated a convincing story. The number of prompts is small and the gate is not a human preference evaluation.

**Decision:** Stop at 1M. The curves were not flat, but the main finding is a gap between improved denoising and weak native generation. The best candidate for further investigation is the CE checkpoint, while retaining DUO as the fidelity reference. Before more training or adaptive inference, measure per-commit accuracy versus confidence and compare self-generated versus reference earlier commitments as a labeled diagnostic only, with matched open-position masks and noise. Do not feed reference words into any reported generation score. This tests whether errors propagate without changing the model or loss. No evidence here establishes an adaptive-depth benefit.

## Reproduction and files

Use the [isolated environment](../README.md), the [earlier story and paired-fit data](stories.md#reproduction), [independent controls](story_sweep.md#decision-and-reproducibility) and pinned Basil checkout under `tmp/basil`. From the repository root, for a **fresh** destination:

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
$run="runs/story-pilot-replica"
python -m scripts.story_audit --repo tmp/basil --out "$run/audit.json"
python -m experiments.timestep_check --out "$run/checks"
python -m data.story_pilot --out "$run/data"
python -m experiments.story_pilot --root $run
# After reviewing checks, stability, and expected time:
python -m experiments.story_pilot --root $run --extend
python -m scripts.story_pilot_report --root $run
python -m scripts.story_block_replay --root $run
```

Only the last two commands are needed to reanalyze existing pilot checkpoints; omit `--root` for the recorded run. The extension resumes saved model and optimizer state after checking the protocol and checkpoint digests. Repeating the short screen over an extended summary is rejected. The pilot is separate from the historical runs. All bulky artifacts are local and Git-ignored.

- [Protocol, data identity and device](../runs/story-pilot/protocol.json), [audit](../runs/story-pilot/audit.json), [memorization generations](../runs/story-pilot/checks/overfit.json), [CE variance](../runs/story-pilot/checks/ce-variance.json), [DUO variance](../runs/story-pilot/checks/duo-variance.json).
- [CE checkpoints and curves](../runs/story-pilot/ce/) and [DUO checkpoints and curves](../runs/story-pilot/duo/): `tokens-{slots}.pt`, `updates-{slots}.json`, `curve-{slots}.json` including generations, raw probes and per-story counts. Slots: 98304, 100000, 250000, 500000, 1000000.
- [Training summary](../runs/story-pilot/summary.json), [paired estimates and diagnostics](../runs/story-pilot/report.json), [learning curves](../runs/story-pilot/learning.svg), [full-block replay](../runs/story-pilot/block-replay.json).
