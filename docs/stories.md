# MiniBasil: objective controls and TinyStories

**30 December 2026 · Decision: do not scale the diffusion runs or evaluate adaptive depth yet.** The unchanged model can memorize the fixed questions with CE under one setting. On stories the CE loss improvement is mainly a retained-token effect, not reliable reconstruction from noise. DUO produces punctuation, and AR learns some context but still repeats phrases. These are short development runs, not conclusions about the objectives at scale.

## Matched arithmetic check

The [paired runner](../experiments/paired_fit.py) reproduces the [original eight-question check](baseline.md#2-memorization-gate). Each of the four fits starts from scratch with 14,896,768 parameters, fixed four loops, an untied 4,096-token head, original arithmetic BPE, 90% latent self-conditioning, AdamW (0.0004, betas 0.9/0.95, decay 0.1), gradient norm limit 10 and BF16. The only change within each seed is the existing per-token training objective. No new loss, readout or decoding rule.

* Within seed, compare SHA-256 of the initial parameter bytes, present the same eight rows twice in the same order every update, and reset per-step randomness identically for corruption, self-conditioning and recurrent state. Both arms score the direct answer and EOS excluding PAD. No early stopping.
* Each fit uses 75 updates × 16 × 24 = 28,800 aligned tokens, 150 exposures per problem. Batched free generation at 25/50/75; final verification with the stock single-prompt decoder on three matched random streams. Repeated draws are **not** independent questions.

| Seed | Objective | Batched hits /24 at 25 → 50 → 75 | Stock final /24 | Clipped steps /75 |
|---:|:---|:---|---:|---:|
| 321 | CE | 0 → 11 → 24 | 24 | 0 |
| 321 | DUO | 0 → 0 → 0 | 0 | 23 |
| 322 | CE | 0 → 10 → 22 | 22 | 10 |
| 322 | DUO | 0 → 0 → 0 | 0 | 29 |

Only CE seed 321 cleared the predefined 23/24 memorization criterion. Its weights match the archived checkpoint tensor-for-tensor. DUO returned **1** in all 48 stock generations; none of the eight answers was 1. The exposure and learning-rate controls remove two earlier confounds. Different clipping rates are observed consequences of the objectives; this does not prove clipping caused the failure. Neither a universal ranking nor held-out arithmetic generalization follows. The four fits took 83.4 s of timed steps.

## Language-modeling screen

### Data and controls

Source: [Ronen Eldan and Yuanzhi Li, TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64), original train/valid text, not the V2 variant. [Dataset card](https://huggingface.co/datasets/roneneldan/TinyStories) lists CDLA-Sharing-1.0. The [loader](../data/stories.py) reads only the first 4 MiB of train and 1 MiB of valid at that revision. SHA-256:

- Train prefix: `f79d6c944c1416bf98e68e772c2ad42a23e36c27580a8d98600f4841a4e7f5be`
- Validation prefix: `ae55d9eb37d0e99c6e1051dbeb212f51b6c1d2d98858fccd81f5676bee92a4e7`
- Train-only tokenizer: `5c74236bdb5c2c52e4713251b76315be8b883ae453dd15ae24304056af555a43`

Drop trailing partial stories, normalized duplicates, reserved strings and short documents (<400 normalized characters). Fit a fresh byte BPE on 1,600 qualifying **training** documents only; retain MiniBasil's vocabulary size and special IDs. Shuffle deterministically (773), choose one 96-token window per eligible story with some end-aligned windows, discard duplicate 32-token prefixes. No cross-story packing, right padding or fabricated EOS at truncation. The training panel has 1,024 windows including 156 actual endings. Official validation supplies 64 development windows (10 endings), 16 reserved calibration and 32 reserved assessment windows. The latter are **not** an official test split; neither was scored. Exact duplicate checks do not rule out similar plots. Prefix sampling, the length cutoff and a single fit seed limit scope.

[Training configuration](../configs/stories.toml) · [runner](../experiments/stories.py) · [metrics](../evaluation/stories.py). Seed 42, fresh weights, same data order, vocabulary and optimizer settings as above. CE and DUO initial parameter hashes matched. The standard six-layer causal control uses the existing parameter-matched configuration (14,895,660 parameters); the two fixed-four diffusion arms retain 14,896,768. First eight tokens provide clean context; all remaining eleven blocks are scored. AR predicts shifted tokens causally; diffusion uses the original clean/noisy block mask and uniform-state schedule. The native DUO implementation is unchanged.

128 updates × 8 examples × 96 tokens = **98,304 input slots and 90,112 scored targets per model**. Equal exposure, not equal FLOPs. Each checkpoint uses the same validation windows and noise. Only final weights are retained for TinyStories; the earlier milestones contain metrics and predictions. No auxiliary training or threshold fitting.

### Learning curves

| Objective | Training loss at 24,576 → 49,152 → 98,304 | Validation loss, same budgets | Next-block accuracy | Repeated trigrams |
|:---|:---|:---|:---|:---|
| AR | 6.635 → 5.874 → 5.290 | 6.088 → 5.650 → 4.952 | 8.8 → 13.3 → 21.7% | 80.1 → 83.5 → 35.2% |
| Denoising CE | 6.781 → 5.249 → 4.190 | 5.794 → 4.604 → 3.769 | 3.9 → 2.7 → 4.1% | 67.6 → 8.0 → 0.0% |
| DUO | 6.941 → 6.321 → 6.251 | 6.444 → 6.386 → 6.380 | 7.0 → 7.0 → 7.0% | 95.5 → 95.5 → 95.5% |

Training means cover the preceding 32, 32, 64 updates respectively. Compare native loss **within** a row: AR next-token CE, CE under random corruption, and negative DUO ELBO are different quantities. Validation objective loss uses 5,632 scored slots; next-block probes use 64 × 8 slots after a 32-token prefix. AR is teacher forced, whereas diffusion starts with an independently uniform block and no previous latent. Do not interpret these accuracies as equivalent tasks. Final AR validation perplexity is about 141.5; no diffusion perplexity is inferred.

**Diagnostic:** At 50% nominal corruption, CE's retained hits on this block rose from 68 to 164 to 214 of 253, while changed hits fell from 10 to 4 to 3 of 259. Its fully noisy NLL barely moved (6.402 → 6.375 → 6.359). DUO moved from 6.214 to 6.169 to 6.150. Neither beat a training unigram with additive 0.1 smoothing (6.069) on this panel.

### Post-hoc check on all held-out blocks

The [validation replay](../scripts/story_probes.py) starts each of the 11 blocks independently with all earlier clean context. It replays the recorded prefix-32 NLL to within 1e-5, then aggregates all 5,632 positions. Time 0.5 uses the original schedule; classify positions by observed equality to the target, not the random draw flag. Fully noisy inputs are independent of targets. No clean target stream or initial latent enters the diffusion probes. AR gets earlier gold tokens inside its block, so the first-slot column is the cleaner same-information comparison (704 starts).

| Model | First-slot accuracy | Next-block accuracy | Half-noise retained | Half-noise changed | Predictive NLL | Gain from correct prefix, nats/token |
|:---|---:|---:|---:|---:|---:|---:|
| AR | 19.03% | 19.46% | — | — | 4.952 | 0.3790 |
| CE | 4.26% | 4.35% | 2,434/2,833 (85.92%) | 84/2,799 (3.00%) | 6.362 | 0.0143 |
| DUO | 6.68% | 6.50% | 180/2,833 (6.35%) | 186/2,799 (6.65%) | 6.167 | 0.0002 |

Gain = NLL with prefixes rolled by one story − NLL with correct prefixes, holding noise and targets constant. Descriptive 95% paired bootstrap intervals resampling the 64 story-level differences (10,000 resamples): AR [0.349, 0.410], CE [0.008, 0.020], DUO [0.00002, 0.00045]. Conditional on this one split, fixed rotation, noise and initialization, not across training runs. Smoothed unigram NLL here is 6.082. A constant period gets 366/5,632 (6.50%), matching DUO's token hit count. The probe does not measure multi-block free generation.

### Greedy continuation quality

Eight identical 32-token validation prompts, 24 generated tokens each, native decoder, two diffusion commits per pass. Fractions averaged per continuation: distinct adjacent token pairs, fraction of trigram occurrences beyond their first appearance, and fraction of adjacent pairs observed anywhere in the training windows. Text below is model output, not reference text.

| Model | Distinct bigrams | Repeated trigrams | Training bigram support | Example continuation excerpt |
|:---|---:|---:|---:|:---|
| AR | 59.2% | 35.2% | 87.5% | “mom was so happy. The big day, he was a big day.” |
| CE | 99.5% | 0.0% | 26.6% | “are start cat haveAt..es and who slowly was the paperxture.” |
| DUO | 4.3% | 95.5% | 100% | 24 periods on every prompt |
| Reference | 97.3% | 0.6% | 79.3% | — |

CE's diversity is not coherence; DUO's high pair support comes from repeating one observed pair. AR has some grammatical fragments and prompt dependence but still loops. No human preference scores, fluency claim, or sampling-based conclusions.

### Depth decision, work and timing

Neither diffusion checkpoint passed the [pre-specified development screen](research_plan.md). At prefix 32, correct-context NLL gains were 0.0124 and 0.00065, below 0.05. CE fails support and DUO fails both diversity and repetition. The [conditional depth runner](../experiments/story_depth.py) refuses to open calibration or assessment on those results. No fixed 1–3 or adaptive **story** results are reported.

For a qualifying, manually reviewed model the runner uses 16 calibration prompts, six candidate entropy/probability/stability policies and a fixed-four reference. Minimize observed estimated work under simultaneous margins of at most 0.02 worse repeated-trigram, distinct-bigram and support fractions and at most one fewer ordinary token on average. Freeze before any comparison on 32 untouched prompts; if no candidate qualifies, retain fixed-four. Fixed 1/2/3/4 and adaptive use identical prompt seeds, preserving all native coda reads, recurrent steps, head projections, policy checks, prefix recomputation and commits. Report actual layers, operation estimates including probe overhead, wall latency including sync, throughput and process peak allocation. The lexical margins are exploratory; comparable lexical statistics alone cannot establish equivalent quality.

Measured on RTX 3050 Laptop 4,096 MiB, Windows 11, Python 3.12.10, torch 2.9.1+cu128, BF16. Generation numbers cover the eight validation continuations at the last milestone, not a warmed, randomized latency benchmark. All produced 192 tokens. AR used 192 causal passes, diffusion 96 four-loop passes per arm.

| Model | Training s | Input tokens/s | Peak allocated MiB | Generation ms/prompt | Total executed layers | Total estimated GFLOPs | Projected min / 1M inputs |
|:---|---:|---:|---:|---:|---:|---:|---:|
| AR | 19.6 | 5,007 | 448 | 975 | 1,152 | 201.3 | 3.33 |
| CE | 50.5 | 1,948 | 1,080 | 1,116 | 1,152 | 225.8 | 8.56 |
| DUO | 40.3 | 2,436 | 984 | 979 | 1,152 | 225.8 | 6.84 |

Training projections extrapolate timed synchronized optimizer steps only, excluding evaluation, checkpoint I/O and startup. Peak PyTorch allocation includes checkpoint evaluation. Rates vary with system load and apply only to this configuration. A further million tokens per arm would be about 18.7 minutes total before evaluation; **not launched**.

**Next decision:** Only AR shows a clear learning curve for predicting new text. Extending AR alone would not establish a recurrent baseline. Rather than launch a million-token diffusion run, first try a short, matched optimization screen for the existing objectives, using changed-token recovery, full-noise predictive NLL and prompt dependence together. If pursuing this, keep 128 updates per fit; two additional LRs for CE and DUO would cost approximately 182 seconds of training plus validation. Keep the current architecture and inference unchanged.

## Reproduction

Use the isolated environment in the [README](../README.md). Commands assume a fresh output destination for training and the original arithmetic tokenizer. The seed-321 replay check additionally reads the earlier memorization checkpoint if present. Do not rerun fits over existing runs.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
python -m experiments.paired_fit --root runs/paired-replica
python -m data.stories --root runs/stories-replica/data
python -m experiments.stories --root runs/stories-replica
python -m scripts.stories_report --root runs/stories-replica
python -m scripts.story_probes --root runs/stories-replica
```

To analyze the saved fits, use just the last two commands without `--root`. Outputs: `runs/paired-fit/summary.json`, `runs/stories/{ar,ce,duo}/curve-{32,64,128}.json`, `step128.pt` per story arm, `runs/stories/summary.json`, `probes.json` and `learning.svg`. Data, model weights and logs remain local and Git-ignored. The depth runner is separate (`python -m experiments.story_depth --family ce` or `duo`); neither current fit qualifies.
