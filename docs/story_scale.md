# TinyStories: bounded CE scaling from 2M

[Pre-training decision rules](research_plan.md#bounded-ce-scaling--thresholds-recorded-before-training) · [Parent experiment](story_alignment.md) · [Pilot and DUO fidelity audit](story_pilot.md) · [Study driver](../experiments/story_scale.py) · [Local protocol](../runs/story-scale/protocol.json)

## What this tests

Can additional data and optimization turn a better second denoising pass into usable native generation, and is adaptive recurrence then competitive? **Neither branch is the original Basil objective.** Original CE here means MiniBasil denoising cross-entropy, not original DUO. Generated CE is an experimental change to training inputs, not a change to decoding or a new loss. The existing DUO model and implementation remain the separate reference for reproducing Basil's mathematical objective. The small architecture and optimizer are not a full-system reproduction of Basil-1B.

Both branches retain the 14,896,768-parameter architecture, four loops, original 4,096-entry BPE, eight-token blocks and native two-write confidence decoder. Each resumes **its own** 2M weights and all 73 AdamW parameter states at step 2,609. Branches had already diverged at 1.5M; changes since 2M are continuations, not independent initializations. Same training windows and order, update RNG (62000 + cumulative step), BF16, LR 0.0001, betas (0.9, 0.95), decay 0.1, clip 10, 90% detached self-conditioning. Ordinary CE uses stratified times and uniform replacement. On every fourth generated-CE update, the frozen **1.5M CE** teacher proposes two words from uniform noise per live block with access only to preceding clean blocks. The student sees these at time 0.75 and scores only the six open slots. See the [leakage checks](../tests/test_story_alignment.py).

The [80 MiB training prefix](../runs/story-scale/data/train.part) at the [pinned revision](stories.md#data-and-controls) matched the old 24 MiB byte for byte. SHA-256: `db3a69a434ba6495b5b6ca9fa6aa3402eafa8c145805ae4f6873899ff76749dc`. The [new stream](../runs/story-scale/data/windows.json) contains 31,260 unique documents at maximum exposure, seed 7734. Exclude tokenizer and prior training documents, complete cached validation documents, any matching 32-token span against old or newly accepted training windows, and 16-token spans against held-out windows, including calibration and confirmation. These are exact checks, not semantic deduplication. Inputs are 96-slot windows except one 16-slot window per 250K, with eight unscored prefix tokens. Each million non-padding input slots means 1,304 updates per arm. Checkpoints include AdamW state every 250K; score every million. Reserved assessment and adaptive-calibration partitions are not scored.

## Decision rules and measurements

- **Stop at 4M** when neither branch improves on a context measure **and** neither improves either native metric from 3M. Improvement = at least +1 percentage point (pp) on both-sides-correct fact pairs, +2 pp on two-choice preference, +0.5 pp final token accuracy, or −0.05 nats predictive NLL. Any one such improvement allows the last interval; recovery alone cannot. Hard cap 5M. No checkpoint selection on the reserved test split.
- **Recovery:** fixed corruption and recurrent draws; independently pool changed positions at each of 0.10, 0.25, 0.50, 0.75 and uniform noise, then macro-average. Accidental unchanged draws do not count. Same training-frequency mode control as before. This is distinct from free generation.
- **Native:** 64 matched development stories × 11 prefix lengths × eight positions × three paired RNG streams. Clean prefix and uniform initial live block. Selection NLL in nats and 20-bin top-1 expected calibration error (ECE) use each position just before its first write. Not joint sequence likelihood. Final uses committed tokens, with misses after EOS. Gap = first-pass accuracy minus final accuracy. Repair is the gain on new positions from correcting only the preceding writes on a separate, one-step probe; no oracle labels enter actual decoding. Higher repair suggests greater dependence on erroneous early commitments.
- **Confirmation:** 64 additional validation stories sampled with seed 91013, excluding earlier panels, prior training and tokenizer documents, with exact 16-token overlap checks. One separate stream (offset 300000); not used to make the 4M stop decision. The 48 tuning stories in the [earlier calibration](../runs/story-noise/calibration.json) were excluded. The old full-noise inference setting was **not** substituted for native decreasing conditioning.
- **Context:** 128 [sentence pairs](../runs/story-noise/sentence-pairs.json), each with two different facts requiring different answers and identical noise, over three streams. Free exact next-token hits, both sides correct, and two-choice preference from the unconstrained logits. Fixed preferences can attain 50% on two-choice. Context advantage on natural stories is rotated-prefix minus true-prefix selection NLL.
- **Coherence:** generate up to 24 new tokens on each of 64 prefixes × three draws. Repeat-3 is the per-response duplicate trigram fraction; distinct-2 the unique bigram fraction. Inspect the same first four prompts × three draws in shuffled order per branch and milestone with branch labels hidden. Require two connected grammatical clauses relevant to the prompt. This small assistant review is not an independent human evaluation.
- **Reliability screen** before adaptive testing: at least 10% native accuracy on both panels, 10% free fact hits, 5% both-correct pairs, 55% two-choice, no more than 5% repeated trigrams, and at least six of twelve coherent continuations. These are development safeguards, not a definition of general reasoning.
- **Uncertainty:** 10,000 paired bootstrap draws over whole stories, averaging seeds within story and recomputing absolute calibration errors from signed bin totals; paired fact contrasts resample within task. The intervals reflect a finite development panel with shared training history, not multiple independent training seeds. No multiplicity correction.

## Results on the RTX 3050 Laptop

**Verdict: stop scaling this recipe.** The models improved at recovering corrupted tokens. The final million did not produce a clear native gain, reliable fact use or coherent text. Generated CE retained a calibration and conditional likelihood advantage, not a demonstrated accuracy advantage at 5M. No new adaptive model was evaluated.

[Learning curves](../runs/story-scale/curves.svg) · [Scored checkpoints, per-story data and intervals](../runs/story-scale/summary.json) · [Audit and confirmation contrasts](../runs/story-scale/audit.json)

| Tokens | CE branch | Recovery | Initial | Native final | Confirmation final | NLL | ECE | Gap, pp | Repair, pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3M | Original | 23.02% | 11.93% | 8.19% | 8.20% | 6.816 | 16.93% | 3.75 | 7.71 |
| 3M | Generated | 22.49% | 11.99% | 9.33% | 8.52% | 6.340 | 13.14% | 2.66 | 6.46 |
| 4M | Original | 24.97% | 12.69% | 9.64% | 8.65% | 6.664 | 17.29% | 3.05 | 8.27 |
| 4M | Generated | 24.24% | 12.81% | **10.38%** | **9.96%** | **6.310** | 13.75% | 2.44 | 6.51 |
| 5M | Original | **27.11%** | 13.36% | 9.996% | 9.55% | 6.704 | 20.65% | 3.37 | 8.65 |
| 5M | Generated | 25.70% | 12.42% | 10.18% | 9.41% | 6.320 | 16.16% | 2.24 | 7.24 |

[4M decision](../runs/story-scale/decision.json): both context thresholds failed, but original improved native accuracy by 1.45 pp and NLL by 0.153 nats. Generated improved native accuracy by 1.05 pp. The rule allowed both final intervals. Neither branch exceeded 5M. From 4M to 5M, final changes were +0.36 pp [−0.16, +0.89] original and −0.20 pp [−0.82, +0.44] generated. Neither NLL improved. ECE rose 3.36 and 2.40 pp respectively. The best observed native point estimate was at 4M, not evidence that 4M is optimal.

**Generated minus original at 5M** (paired 95% intervals):

- Main native accuracy +0.18 pp [−0.36, +0.73]; confirmation −0.14 pp [−0.83, +0.59]. The main advantage was +1.14 pp at 3M and +0.74 pp at 4M. Changed-token recovery −1.41 pp [−2.09, −0.75] at 5M; both exceed the fixed 6.78% mode baseline.
- NLL −0.384 nats [−0.432, −0.338]; ECE −4.50 pp [−5.23, −3.80]. Calibration remains poor: 26.44% mean top confidence on generated-CE writes versus 10.29% raw write accuracy.
- Repair benefit −1.41 pp [−1.92, −0.90]. The benefit of correcting earlier errors remained substantial and increased from 4M to 5M in generated CE (+0.73 pp [0.18, 1.31]). Newly selected accuracies on passes 1–4: original 27.34/7.69/3.31/1.87%, generated 24.88/10.96/3.67/1.63%. The second pass improved at the expense of first-pass strength. Only one original and zero generated blocks matched the entire reference out of 2,112 block draws.

## Context and text

| Tokens | CE branch | Free hits / 768 | Both sides / 384 | Two-choice | Prefix NLL gain | Repeat-3 | Distinct-2 |
|---|---|---:|---:|---:|---:|---:|---:|
| 3M | Original | 44 | 0 | 53.97% | 1.437 | 0.64% | 95.83% |
| 3M | Generated | 44 | 0 | 53.19% | 1.454 | 2.11% | 91.66% |
| 4M | Original | 46 | 0 | 53.91% | 1.638 | 0.90% | 95.54% |
| 4M | Generated | 48 | 0 | 51.82% | 1.587 | 2.63% | 89.86% |
| 5M | Original | 55 | 0 | 52.73% | 1.753 | 1.04% | 95.00% |
| 5M | Generated | 60 | 3 | 56.32% | 1.697 | 1.52% | 93.18% |

At 5M **all** free hits were “park” or “beach” (45/10 original; 38/22 generated). Always answering “park” gets 45. The three successful paired trials involve just two unique binding pairs, indices 35 and 39, with these same two destinations. The two-choice improvement is largely copying: generated CE preferred the right animal 75.5% of the time on the copy task but was near 50% on the other three tasks. Candidate ranking is not free generation. Higher NLL on rotated prefixes shows sensitivity to context, not dependable use of the requested fact.

In [72 shuffled excerpts](../runs/story-scale/review.json), I found **0/12** meeting the two-clause criterion in each checkpoint/branch cell. I inspected the continuations before opening the [key](../runs/story-scale/key.json); [accepted indices](../runs/story-scale/coherent.json) are empty. Some phrases are locally grammatical. Fragments, unrelated entities and broken words persist despite low trigram repetition. Example after “faucet for the kitchen sink. Mia's” (first prompt, first stream, 5M; newline normalized):

- Original: “ mom both to the tiny with new sing. Lily. The cook lit in the box, but she was too sl.”
- Generated: “ mom said, "I is new sing. There said, Tim, happily. the fox. Tim. Tim pus”

## Training resources

| End | CE branch | Training CE | Seconds | Input slots/s | Peak MiB | Clipped / 1,304 |
|---|---|---:|---:|---:|---:|---:|
| 3M | Original | 2.650 | 400.6 | 2,496 | 1,244 | 7 |
| 3M | Generated | 3.332 | 416.8 | 2,399 | 1,130 | 69 |
| 4M | Original | 2.560 | 393.4 | 2,542 | 1,245 | 1 |
| 4M | Generated | 3.243 | 405.4 | 2,467 | 1,477 | 48 |
| 5M | Original | 2.489 | 392.4 | 2,548 | 1,594 | 3 |
| 5M | Generated | 3.165 | 342.3 | 2,921 | 1,823 | 152 |

Detected 4,096 MiB VRAM; BF16 on PyTorch 2.9.1+cu128. Per-million rows above; synchronized updates totaled 2,351 s (39.2 min, 0.653 GPU-hours), excluding validation and checkpoint I/O. Peak PyTorch allocations are process measurements, not GPU-wide or isolated model footprints. Variation across sequential timings does not imply a speed advantage from extra forwards.

Each branch added 3,912 updates and ended at AdamW step 6,521. Per million slots: 916,640 original vs 859,308 generated scored targets. The harder six-open-token batches make training losses non-comparable. Estimated dense training work after 2M: 1.257 PFLOPs vs 1.336 PFLOPs (+6.3%), including 978 additional teacher forwards costing 79.23 TFLOPs. The [estimator](../minibasil/modeling/cost.py) counts both self-conditioning and graded passes, padded shapes, recurrent layers, projection and approximate backward, not optimizer or data movement.

## Accuracy–computation frontier

[Paired Pareto plot](../runs/story-scale/pareto.svg) · [Plot values and dominated settings](../runs/story-scale/pareto.json) · [Batch-one measurements](../runs/story-scale/depth.json)

Neither 5M arm passed the reliability screen: confirmation below 10%, free hits below 10%, paired success below 5%, and no coherent examples under the stated rubric. **No 5M adaptive policy was calibrated or run.** The right panel is a fixed-depth diagnostic using the endpoint with higher main-panel accuracy (generated CE). The left panel is the historical 2M comparison, not a surrogate adaptive point for the new model.

Native BF16 decoding on the same first 24 validation prompts × three paired seeds as the [2M diagnostic](story_alignment.md#exploratory-fixed-versus-adaptive-depth). Batch one, 32-token prefixes, randomized method order, two commitments per pass, no prefix cache. Accuracy and NLL use only the next eight positions. Computation, synchronized latency and repetition cover the entire continuation up to 24 tokens including EOS. These metrics have a different denominator from the 704-block evaluation above.

| Fixed depth at 5M | First-block accuracy | NLL | Total layers | GFLOPs/prompt | ms/prompt | Tokens/s | Repeat-3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.47% | 6.531 | 5,136 | 13.97 | 388 | 61.2 | 2.08% |
| 2 | 8.33% | 6.572 | 6,912 | 18.82 | 501 | 47.9 | 1.07% |
| 3 | 7.99% | 6.682 | 8,640 | 23.52 | 599 | 40.0 | 1.39% |
| 4 | 8.33% | 6.683 | 10,368 | 28.22 | 717 | 33.5 | 1.58% |

Fixed one and two form the point-estimate Pareto frontier. Fixed two matched four on 48/576 positions correct in aggregate, with 33.3% less estimated work and 30.1% lower latency (−216 ms [−235, −198]). Accuracy difference 0.00 pp [−1.74, +1.56]. A tie on this small, weak baseline does not prove equivalent generation. The plot does not treat latency or NLL as additional frontier axes.

The earlier adaptive result already paid for all 860 confidence checks and 1,180 coda/head reads (188.88 GFLOPs of extra probe overhead in 1.574 TFLOPs total). At 2M, fixed two dominated it: 7.81% vs 7.47%, 18.82 vs 21.86 GFLOPs, 557 vs 634 ms. Fixed depths perform one final coda/head read per pass and no intermediate checks. Timing includes host synchronization, commitment and feedback. Comparisons are within a panel, not speed comparisons across separate sessions. An adaptive method would need to beat the cheapest competitive fixed option, including all extra reads, without sacrificing reliable task performance. That has not been demonstrated.

## Recommended next action

Close this CE scaling series. Keep 4M generated CE as the strongest native development reference, the two 5M snapshots as endpoints, and fixed two as the cost comparator. Do not fund further exit tuning or another unbounded continuation. The most informative next experiment is a **bounded, paired context-retrieval control**: use the existing AR and fixed-depth diffusion implementations on the same balanced stories with changed names and destinations, held-out combinations and a held-out template. Compare free answers with two-choice ranking and shuffled context. Set a common exposure ceiling in advance. If only AR succeeds, prioritize the diffusion training/decoding mismatch; if neither succeeds, revisit task coverage before attributing failures to recurrence. This is a proposal, not a launched experiment.

## Reproduction

Use the isolated environment and the [2M local artifacts](story_alignment.md#reproduction). A fresh root triggers training and a bounded 80 MiB download from the pinned source. No original run is overwritten. For existing results, use the reporting commands only; do not rerun timing over an existing depth file.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
$run="runs/story-scale-replica"
python -m experiments.story_scale --root $run
python -m scripts.story_scale_report audit --root $run
# Review review.json before opening key.json. Save qualifying zero-based indices
# as a JSON array in coherent.json if a branch passes every numerical gate.
python -m scripts.story_scale_report depth --root $run
python -m scripts.story_scale_report plot --root $run
python -m pytest -p no:cacheprovider -q
```

[Original CE checkpoints](../runs/story-scale/original/) · [Generated CE checkpoints](../runs/story-scale/generated/) · [Analysis and plots](../scripts/story_scale_report.py) · [Validation tests](../tests/test_story_scale.py). Outputs are local and Git-ignored. The audit checks parent and descendant hashes, per-interval exposure, the stop decision, matched draws and the 1.5M CE/DUO references. The 24 new checkpoints carry optimizer states; rerunning the trainer in a completed root verifies saved intervals rather than adding more tokens.
