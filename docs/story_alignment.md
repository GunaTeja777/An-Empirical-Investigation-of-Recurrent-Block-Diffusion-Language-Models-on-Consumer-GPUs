# Can training on prior model commitments reduce decoding errors?

**Yes for the next denoising pass, not for reliable generation.** After 500K additional input tokens, generated commitments improved native final token accuracy by 0.77 percentage points versus original CE and by 0.51 points versus correct observations. But the gains were concentrated on the trained second pass. Repetition rose, and every correct fact completion was the same word: “park”. This is an experimental CE input variant, not original Basil training.

[Study plan](research_plan.md) · [Parent checkpoints](story_continuation.md) · [Preceding noise investigation](story_noise.md) · [Learning curves](../runs/story-alignment/alignment.svg) · [Paired results](../runs/story-alignment/summary.json) · [Compute](../runs/story-alignment/compute.json)

## What was controlled

30 December 2026, RTX 3050 Laptop (4,096 MiB), PyTorch 2.9.1+cu128, BF16. All three branches start at the **same 1,500,000-token CE checkpoint**, AdamW moments and step 1,957. The [runner](../experiments/story_alignment.py) verifies the parent hash, configuration, state counters and source data. All branches use 14,896,768 trainable parameters, four loops, the same frozen 4,096-entry BPE, LR 0.0001, AdamW betas (0.9, 0.95), decay 0.1, norm limit 10, 90% detached latent feedback and the same seed per cumulative update. Six new checkpoints, including AdamW state, at steps 2,283 and 2,609; no updates to DUO, reference decoder or previous checkpoints.

**Exposure.** Each branch consumes exactly 500,000 non-padding input slots, 652 updates, in the same order. [5,210 fresh windows](../runs/story-alignment/windows.json) from the cached pinned training prefix, one per document. Reuse the [continuation sampler](../experiments/story_continue.py): exclude previously used documents, tokenizer documents and complete validation documents; reject exact 32-token training overlaps and 16-token overlaps with held-out windows including the earlier noise tuning bank. Exact checks cannot exclude paraphrases. Eight initial prefix tokens per window are unscored. The reserved assessment and adaptive-calibration panels were not scored.

1. **Original:** unchanged stratified denoising CE on every update. As in the parent, stochastic corruption can retain clean tokens. This reference cannot simultaneously be ordinary denoising and fully hidden-target generation.
2. **Observed:** replace every fourth update (163/652) with a second-pass task. A frozen, no-gradient copy of the parent runs at full noise on uniform random tokens and chooses the two most confident positions in each eight-token block. After selection, those positions become observed context taken from the document. They are **not prediction targets**.
3. **Generated:** same masks and uniform draws, but supply the frozen model's two predictions, never checking them for correctness. The two aligned arms' proposal hashes match in each interval.

**Leakage boundary.** In both interventions, each proposal can attend only to earlier clean blocks and its own independent noisy block. Packed attention masks exclude current and future clean tokens, including via intermediate layers. No clean token is used to generate, rank, accept or reject commitments. The correct-context control necessarily needs access to the two observations; it is not an oracle-free decoder. All six remaining targets stay hidden until ordinary CE scoring. [Perturbation tests](../tests/test_story_alignment.py) change current and future clean words without changing proposals and change hidden answers without changing corresponding student logits. For both arms the student receives the same six noise slots, time 0.75, and its own detached self-conditioning pass. This is a frozen one-step proposal, not an online multi-pass rollout or reuse of the teacher's latent.

Matching the original input budget does **not** match label count: 458,320 original vs 429,654 in each intervention. Observed versus generated isolates the content change; either versus original also changes corruption, position selection and supervision density. No new loss, loss weighting, numerical head or decoder modification.

## Validation and uncertainty

The [evaluation](../experiments/story_alignment_eval.py) replays each saved checkpoint on the same 64 development stories × 11 clean prefixes × 8 positions. The native decreasing schedule commits two tokens per pass. Starting noise, recurrent draws, prompts and ordering are paired, using [prior streams](story_noise.md) plus offsets 0, 100000 and 200000. Offset zero reproduced the parent's archived final accuracy, continuations and sentence-control predictions. There are 16,896 token comparisons per snapshot, **not** 16,896 independent examples. Whole-story paired bootstrap (10,000 draws) after averaging seeds within story; pool signed 20-bin calibration totals before taking absolute values. Fact comparisons resample pairs within task. Descriptive 95% intervals condition on one training trajectory and reused validation stories, without multiplicity adjustment.

First = greedy accuracy of all eight initial proposals; final = committed accuracy with positions after EOS counted wrong. Gap = first minus final. Predictive NLL in nats and expected calibration error (ECE) use first-selection logits; NLL is not a joint sequence score. Repair = gain in new-position accuracy across the panel if the **preceding** write group alone is corrected on a separate diagnostic forward with the same latent, selected positions and RNG. Ground truth is never inserted into actual decoding. A smaller repair gain suggests less error propagation but could also mean weaker use of previous words.

| Cumulative | Branch | First | Final | Gap, pp | Repair, pp | NLL | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| 1.50M | Parent | 10.43% | 6.75% | 3.69 | 6.32 | 6.871 | 15.43% |
| 1.75M | Original | 10.11% | 7.04% | 3.07 | 7.28 | 6.898 | 16.13% |
| 1.75M | Observed | 10.53% | 7.38% | 3.15 | 7.13 | 6.880 | 16.25% |
| 1.75M | Generated | 10.62% | 7.90% | 2.72 | 5.97 | 6.307 | 11.02% |
| 2.00M | Original | 10.53% | 7.40% | 3.13 | 7.81 | 6.858 | 17.75% |
| 2.00M | Observed | 10.54% | 7.66% | 2.88 | 7.63 | 6.913 | 17.32% |
| 2.00M | Generated | 10.87% | **8.17%** | **2.70** | **6.05** | **6.320** | **12.62%** |

At 2M, generated vs original: final **+0.77 pp [0.39, 1.15]**; gap −0.43 pp [−0.82, −0.02]; repair −1.76 pp [−2.25, −1.25]; NLL −0.538 [−0.577, −0.496]; ECE −5.13 pp [−5.64, −4.61]. Final accuracy improved on all three draws. Generated vs observed: final +0.51 pp [0.20, 0.83], repair −1.59 pp [−1.97, −1.21]. Observed vs original alone: +0.25 pp [−0.07, 0.59]. No exact eight-token block in any arm.

| Newly written positions, 2M | Pass 1 | Pass 2 | Pass 3 | Pass 4 |
|---|---:|---:|---:|---:|
| Original | 20.67% | 5.23% | 2.79% | 1.59% |
| Observed | 21.09% | 6.11% | 2.53% | 1.49% |
| Generated | 21.09% | **8.33%** | 2.58% | 1.09% |

The second-pass gain alone is about 3.10/4 = 0.78 pp of raw block accuracy. Later passes did not improve. Selection sets can differ; these are not comparisons of identical positions. From 1.75M to 2M generated NLL and ECE worsened slightly despite rising accuracy.

## Context and coherence

Free next-token scoring on 128 matched pairs (color, binding, changed facts and word copying), both sides with identical noise, using the [complete-sentence prompts](../runs/story-noise/sentence-pairs.json). Context advantage = selection NLL with rotated minus correct prefix. Free text uses 64 matched 32-token prompts, up to 24 generated tokens per draw. Distinct-2 and Repeat-3 are per-response unique bigram and duplicate trigram fractions.

| 2M branch | Context advantage | Free hits / 768 | Both sides / 384 | Two-choice | Distinct-2 | Repeat-3 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 1.260 | 27 | 0 | 52.86% | 94.45% | 1.04% |
| Observed | 1.288 | 41 | 0 | 52.15% | 93.66% | 1.23% |
| Generated | 1.220 | 43 | 0 | 51.95% | 91.40% | 1.81% |

Always saying “park” gets 45/768. **Every free hit was “park”**, including at earlier checkpoints. The generated arm changed its answer on fact swaps less often than original (−3.65 pp). It lost 3.05 pp [1.78, 4.33] in distinct bigrams and added 0.77 pp [0.12, 1.43] in repeated trigrams. Context advantage fell 0.039 nats [−0.092, +0.012 signed change]. Aggregate prefix sensitivity is not fact tracking.

I inspected a [shuffled, arm-masked set](../runs/story-alignment/review.json) of the first four prompts × three draws per final arm before reading the [key](../runs/story-alignment/key.json). I found no continuation in any arm (0/12 each) sustaining two connected grammatical clauses relevant to the prompt. This is a subjective assistant review, not independent human ratings. For the first prompt ending “faucet for the kitchen sink. Mia's”, offset zero:

- Original: “ mom both able to tiny, and sing. Lily. They started to the happily and button fox fairy in the again.”
- Observed: “ eas both the sing and the new sing. They. They was so much happily and the fox in the water..”
- Generated: “ mom both the sing and the new sing. the.. They lit the happily and the fox fairys.” (trailing newline and period omitted)

## Training cost

| Branch | Extra proposal forwards | Total estimated TFLOPs | Timed steps | Input tok/s | Peak allocated MiB | Clipped updates |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0 | 209.52 | 197.06 s | 2,537 | 1,075 | 9/652 |
| Observed | 163 | 222.73 | 167.83 s | 2,979 | 1,305 | 133/652 |
| Generated | 163 | 222.73 | 161.45 s | 3,097 | 1,302 | 114/652 |

[Dense estimates](../minibasil/modeling/cost.py) count a detached forward plus three graded-forward equivalents (forward and estimated backward), padded shapes, recurrent layers, coda and head. Each extra batched teacher pass includes prediction and approximate confidence selection: +13.20 TFLOPs (+6.3%) per aligned arm. Optimizer and data movement are excluded from FLOPs but included in synchronized update times. Timings exclude evaluation and checkpoint I/O; 526.34 s or 0.146 GPU-hours combined. Sequential runs had different throughput; the apparent wall-time advantage is not evidence that more forwards are faster.

On aligned batches alone 129/163 observed and 112/163 generated updates clipped, versus 4/489 and 2/489 on their ordinary batches. Median pre-clip norms 10.72 and 10.64 on aligned batches. Mean target-weighted CE 5.303 and 5.962 on these harder six-position tasks vs 2.761 and 2.802 on ordinary batches (original 2.748). Do not rank these runs by mixed training loss. Clipping changes effective gradient magnitudes; this comparison does not identify its causal effect.

## Exploratory fixed versus adaptive depth

The generated branch improved final agreement across all draws, so I checked whether [native adaptive decoding](../experiments/story_alignment_depth.py) could preserve that limited signal cheaply. This is **not** a final adaptive benchmark. The [calibration](../runs/story-alignment/exit-calibration.json) uses 48 separate validation windows, never the 64 scoring stories. Set the confidence threshold to the lower tertile (0.116025) of 192 fixed-one mean top-1 probabilities over still-open positions. This targets a useful range of exit rates, not an accuracy-optimized threshold. At each pass read the complete coda at loop one; if below threshold, run through loop four and pay for a second coda and head. A shallow exit executes six layers; a failed exit executes fifteen, versus twelve at fixed four.

[Batch-one results](../runs/story-alignment/depth.json) use the first 24 scoring prompts × three seeds, randomizing configuration order within each pair. Same 32-token prefix and uniform starts, two writes per pass, up to 24 new tokens, greedy EOS termination. Accuracy and predictive NLL cover **only the first eight tokens**; repetition, latency and compute cover the full free continuation. These figures are not the 704-block scores above. Native synchronized latency includes all stopping checks, confidence selection, feedback, host transfers and a common lightweight observer; scoring is outside the timer. Paired intervals resample 24 stories, not 72 independent prompts.

| Depth | Avg loops/pass | Layers total | GFLOPs/prompt | ms/prompt | Tokens/s | First-block accuracy | NLL | Repeat-3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed 1 | 1 | 5,184 | 14.11 | 449 | 53.4 | 5.73% | 6.614 | 2.21% |
| Fixed 2 | 2 | 6,912 | 18.82 | 557 | 43.0 | 7.81% | 6.625 | 1.34% |
| Fixed 3 | 3 | 8,640 | 23.52 | 658 | 36.5 | 8.33% | 6.510 | 1.96% |
| Fixed 4 | 4 | 10,368 | 28.22 | 774 | 31.0 | 7.81% | 6.516 | 1.89% |
| Adaptive 1 or 4 | 2.12 | 8,040 | 21.86 | 634 | 37.6 | 7.47% | 6.551 | 2.02% |

Adaptive exited at one on 540/860 passes. It paid for 860 checks, 1,180 coda/head reads and 188.88 extra GFLOPs of probe work in 1.574 TFLOPs total. Compared with fixed four: 22.5% fewer executed layers, 22.6% fewer estimated FLOPs, 18.1% lower latency (−140 ms [−184, −100]); slightly earlier EOS accounts for part of this (1,714 vs 1,728 tokens). Per output token: 21.9% lower estimated work and 17.4% less time. This excludes offline threshold fitting, which used 192 additional one-loop calibration passes.

First-block accuracy difference vs fixed four: −0.35 pp [−1.91, +1.04]; NLL +0.034 [−0.080, +0.156]. The nominal computation and accuracy point targets look favorable, but this is neither meaningful mathematical performance nor a demonstration of preserved story quality. **Fixed two was cheaper, faster and had a higher accuracy point estimate than adaptive**, though its NLL was worse. Fixed three had the highest token accuracy. No evidence here that routing by confidence is preferable to choosing a fixed depth. The intentionally small development comparison does not establish equivalence or a speed guarantee.

## Research decision

- [Math pilot](pilot_results.md), [curriculum](arithmetic.md), [regression](numerical.md) and [token-value](token_value.md): padding collapse was resolved, but the mixed pilot scored 0/45. Frequency preference and poor transfer persisted; better numerical scores did not become reliable native answers.
- [Fixed data, LR and diversity](baseline.md) and [matched objectives](stories.md): small memorization was possible. AR, CE and DUO each solved only 1/256 in-distribution arithmetic questions after the diverse short comparison, and none on the harder panels. AR on stories showed some context use but repetition.
- [Audit](story_sweep.md) and [pilot](story_pilot.md): no blocking DUO parity defect was identified. Stratification lowered a gradient-variance estimate without short-run recovery gains. Both models eventually beat the frequency baseline on changed tokens. [1.5M continuation](story_continuation.md) improved recovery more clearly than free decoding.
- [Decoding](story_decoding.md) and [conditioning](story_noise.md): early errors propagate, changing order did not fix them, and full-noise conditioning traded some context and diversity for token agreement. The present intervention reduces but does not remove propagation. A better second pass is not a coherent story.

**Recommended ceiling, not launched:** one paired scaling experiment, no new objective or architecture. Continue original and generated CE from their own 2M snapshots to at most 5M cumulative each, on the same new deduplicated training stream. Keep the frozen 1.5M proposal source, 1-in-4 schedule, optimizer state and reference decoder. This is at most 6M additional input slots combined. At measured 2,537 and 3,097 slots/s, allow about 20 + 16 = 36 minutes of training, excluding data preparation, evaluation and checkpoint I/O. The existing cached prefix is not assumed sufficient; extend the pinned train source and recheck overlap first.

Evaluate at 3M, 4M and 5M with the same paired seeds and an independent development bank for confirmation. Stop at 4M if neither branch improves both native final accuracy and selection NLL over 3M, or if both still fail every paired fact and show no improvement in masked coherence review. Hard stop at 5M regardless. Require context-sensitive completions beyond the constant baseline and credible free text before any confirmatory depth experiment. Include fixed two and three, not just fixed four, and repeat training seeds before generalizing. No other runs authorized here.

## Reproduction

From the repository root in the isolated environment with [prior local artifacts](story_noise.md#reproduction) available. Choose a fresh output root. The first command trains; the others operate only on saved weights or results.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
$run="runs/story-alignment-replica"
python -m experiments.story_alignment --root $run
python -m experiments.story_alignment_eval --root $run
python -m scripts.story_alignment_report --root $run
python -m experiments.story_alignment_depth --root $run
python -m pytest -p no:cacheprovider -q
```

The last inference command is the conditional depth diagnostic for the observed gain. [Original](../runs/story-alignment/original/), [observed](../runs/story-alignment/observed/), and [generated](../runs/story-alignment/generated/) folders hold separate optimizer checkpoints, update logs, samples and draw-level outcomes. The [protocol](../runs/story-alignment/protocol.json) records hashes, data IDs, seeds and hardware. The [report script](../scripts/story_alignment_report.py) rebuilds the figure, compute totals and masked review order, not qualitative judgments. All large outputs remain local and Git-ignored.
