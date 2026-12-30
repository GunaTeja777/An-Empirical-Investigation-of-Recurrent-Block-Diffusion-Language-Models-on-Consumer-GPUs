# Why iterative decoding loses held-out accuracy

30 December 2026 · TinyStories validation · frozen 1M CE and DUO checkpoints · RTX 3050 Laptop

**The model's own earlier words are a major source of error.** In CE the scheduled drop in noise level also hurts: the later pass treats a block containing its own mistakes as partially clean. DUO is much less sensitive to the schedule but starts with weak predictions. The first two high-confidence picks are more accurate than the remaining proposals in both models. Randomizing their order or allowing predictions to be revised did not solve the problem.

No training, model changes, changes to the [original decoder](../minibasil/inference/decode.py), adaptive inference, calibration-set use or test scoring. The [pilot](story_pilot.md) remains intact. [Local comparison figure](../runs/story-decoding/decoding.svg) · [machine-readable results and samples](../runs/story-decoding/).

## Controlled design

- Check both 14,896,768-parameter checkpoints against the pilot digests. Same 64 stories × 11 clean prefixes of 8…88 tokens = 704 blocks and 5,632 labels, fixed four recurrent loops, BF16, greedy selection, no prefix cache. Uniform eight-token noise is independent of truth. Seeds 674 + prefix length for noise, 45000 + length for recurrent draws. All strategies reproduced identical initial predictions. Every reference pass matched the [archived hit counts](../runs/story-pilot/block-replay.json).
- Confidence commits the k most confident open positions, with k = 1, 2 (reference), 4 or 8. Random order draws a separate priority per position (local generator, 9000 + length); left-to-right chooses earliest positions. Both use k = 2. **Revise** chooses two new positions per pass and simultaneously rewrites all previously selected positions with the current predictions. It can change old words, not their place in the selection schedule. All other variants lock each write. No gold labels enter these decoders.
- Accuracy is agreement with a single continuation, not semantic quality. Final accuracy counts slots after early EOS as misses. No strategy reconstructed an entire reference block (0/704 each). Newly selected positions are scored **before** writing, even in the revisable arm. Negative log-likelihood (NLL) is mean −log p(reference token) at first selection of each position. This is a conditional predictive score along the chosen trajectory, **not** a normalized joint sequence likelihood or perplexity. Entropy H is the mean Shannon entropy of the corresponding 4,096-way distributions, in nats. ECE is the count-weighted absolute difference between bin accuracy and mean top-1 confidence using 20 equal-width bins; it is descriptive, not fitted calibration.
- Intervals: 10,000 paired resamples of 64 stories (seed 293), keeping all positions and prefixes together. These reflect validation-panel variation, not new training seeds, noise replicates or model selection. The eight free-generation prompts are a small qualitative check.

## Matched accuracy and predictive scores

All accuracy, confidence and ECE columns are percentages. Δ is final minus confidence-2 in percentage points with 95% paired intervals. Confidence-8 is also the fully corrupted first-pass baseline. The training-frequency mode gets 6.50% on this panel; a unigram fit to all 1M training slots has NLL 6.021.

| Model / order | Final | Δ vs ref [95%] | Selection acc. | Confidence | ECE | H | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| CE confidence-2 | 6.37 | — | 6.46 | 22.97 | 16.59 | 4.817 | 7.004 |
| CE random-2 | 4.74 | −1.63 [−2.34, −0.92] | 4.74 | 23.43 | 18.69 | 4.756 | 7.163 |
| CE left-to-right-2 | 6.16 | −0.21 [−0.76, +0.32] | 6.16 | 23.54 | 17.38 | 4.743 | 6.987 |
| CE confidence-1 | 5.22 | −1.15 [−1.72, −0.62] | 5.22 | 24.50 | 19.28 | 4.746 | 7.125 |
| CE confidence-4 | 7.17 | +0.80 [+0.23, +1.35] | 7.26 | 20.21 | 12.95 | 4.971 | 6.707 |
| CE confidence-8 | 9.32 | +2.95 [+2.36, +3.52] | 9.32 | 11.41 | 2.23 | 5.493 | 5.754 |
| CE revise-2 | 6.43 | +0.05 [0.00, +0.12] | 6.46 | 22.97 | 16.58 | 4.817 | 7.007 |
| DUO confidence-2 | 5.58 | — | 5.58 | 8.08 | 2.53 | 5.707 | 6.473 |
| DUO random-2 | 5.59 | +0.02 [−0.55, +0.60] | 5.59 | 7.21 | 1.86 | 5.830 | 6.463 |
| DUO left-to-right-2 | 4.95 | −0.62 [−1.12, −0.12] | 4.95 | 7.32 | 2.40 | 5.816 | 6.442 |
| DUO confidence-1 | 5.26 | −0.32 [−0.73, +0.09] | 5.26 | 8.80 | 3.60 | 5.621 | 6.542 |
| DUO confidence-4 | 5.89 | +0.32 [−0.12, +0.76] | 5.89 | 7.18 | 1.35 | 5.824 | 6.249 |
| DUO confidence-8 | 6.59 | +1.01 [+0.46, +1.58] | 6.59 | 6.14 | 0.82 | 5.982 | 5.939 |
| DUO revise-2 | 4.67 | −0.91 [−1.44, −0.36] | 5.49 | 8.13 | 2.67 | 5.711 | 6.477 |

The CE reference lost 241 first-pass matches and gained 75. DUO lost 154 and gained 97. Early EOS explains only five of CE's net 166 lost matches, and none for DUO. Revision recovered **three net CE matches** versus reference and lost 51 for DUO. Selection accuracy can differ from final accuracy because of revision or EOS.

## Which predictions fail?

Reference pass: “new” is accuracy of this pass's two commitments; “remaining” scores its proposals for the still-open positions after choosing those two, before another forward. Lower late accuracy alone would be confounded by removing easier positions first. The paired interventions below keep the positions fixed.

| Model | Pass | All open | New | Remaining | New confidence | New ECE | New H | New NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CE | 1 | 9.32% | 16.90% | 6.79% | 20.01% | 3.33% | 4.927 | 5.258 |
| CE | 2 | 3.74% | 4.33% | 3.44% | 30.14% | 25.80% | 4.006 | 7.225 |
| CE | 3 | 2.45% | 2.56% | 2.34% | 28.41% | 25.96% | 4.514 | 7.595 |
| CE | 4 | 2.06% | 2.06% | — | 13.30% | 11.49% | 5.820 | 7.937 |
| DUO | 1 | 6.59% | 8.10% | 6.08% | 9.14% | 1.44% | 5.658 | 5.770 |
| DUO | 2 | 4.88% | 5.26% | 4.69% | 9.51% | 4.62% | 5.393 | 6.643 |
| DUO | 3 | 4.40% | 5.33% | 3.48% | 8.07% | 2.74% | 5.675 | 6.563 |
| DUO | 4 | 3.62% | 3.62% | — | 5.60% | 2.12% | 6.101 | 6.915 |

The sharpest CE failure happens on pass 2: confidence rises and entropy falls while accuracy drops. The initial ranking contains information, but confidence is unreliable once the model conditions on its own selections. Absolute miscalibration alone cannot explain the loss: a monotone recalibration of top-1 scores would preserve their ordering. DUO also degrades despite much smaller ECE. Metrics for every pass of every alternative, including reliability bins, top-1 Brier score, open/new/remaining positions and whole-block proposals, are in the [CE panel](../runs/story-decoding/ce-panel.json) and [DUO panel](../runs/story-decoding/duo-panel.json).

## Error propagation and oracle diagnostic

Keep **exactly the reference positions, random states and noisy open tokens**. Repair-last replaces only the immediately preceding pair for one forward, with the factual latent unchanged. Repair-all replaces all previous selections for that forward. The oracle instead writes true words after every selection and carries its own corrected latent. Score only predictions for currently unseen positions before injecting anything there. The oracle bounds available history information, not achievable accuracy; there is no oracle free text or credit for inserted targets.

| Diagnostic only | CE selection acc. / NLL | DUO selection acc. / NLL |
|---|---:|---:|
| Factual | 6.46% / 7.004 | 5.58% / 6.473 |
| Repair last pair | 11.17% / 5.839 | 8.68% / 5.837 |
| Repair all previous input words | 15.36% / 5.203 | 10.09% / 5.551 |
| Oracle history + corrected latent | 15.34% / 5.203 | 10.42% / 5.546 |
| Restore uniform tokens, factual time and latent | 6.85% / 6.133 | 6.85% / 5.935 |
| Retain writes, set time to full noise | 7.26% / 6.156 | 5.43% / 6.310 |

After **two incorrect first writes**, pass-2 accuracy on the six open positions rose from 2.84% to 10.68% for CE (2,856 positions) and 4.80% to 8.45% for DUO (3,540 positions) when just those two inputs were corrected. With one error, 5.20 → 10.09% and 5.26 → 6.87%. Correcting the last pair improved overall selection accuracy by 4.71 pp [4.07, 5.34] and 3.11 pp [2.57, 3.66]. Some of that benefit is simply being given useful context. Removing the model's earlier writes **without revealing truth** also improved NLL for both models, strengthening the propagation interpretation.

## Separating the causes

[Factorial replay](../scripts/story_attribution.py) takes the factual positions at each pass and switches three inputs on/off in all eight combinations: actual previous token writes vs the original noise, scheduled time vs full noise, and the factual previous latent vs none. Compare each factor's marginal effect averaged over the six possible orders of adding factors (Shapley allocation), splitting interaction effects. Compare the all-off case to first-pass predictions to isolate fresh recurrent state draws. This decomposes the **observed selection score**, not the counterfactual performance of a newly optimized policy. Values sum before rounding. Negative accuracy and positive NLL mean harm.

| Input change | CE Δ accuracy, pp [95%] | CE Δ NLL | DUO Δ accuracy, pp [95%] | DUO Δ NLL |
|---|---:|---:|---:|---:|
| Redraw recurrent state | 0.00 [−0.05, +0.05] | +0.000 | −0.02 [−0.05, 0.00] | −0.000 |
| Earlier predicted tokens | −1.23 [−1.68, −0.76] | +0.636 | −1.28 [−1.72, −0.83] | +0.486 |
| Decreasing noise time | −1.62 [−1.91, −1.34] | +0.615 | +0.18 [−0.06, +0.42] | +0.090 |
| Previous latent | 0.00 [−0.07, +0.06] | −0.001 | +0.10 [−0.05, +0.26] | −0.042 |
| **Total before EOS** | **−2.86** | **+1.250** | **−1.01** | **+0.534** |

**Interpretation.** DUO primarily loses ground from earlier token mistakes. CE suffers both from those mistakes and from lower time conditioning on positions that are still random. Training at lower noise normally includes genuine retained tokens; generated commitments are not such tokens. The inputs also interact: for CE, writes alone add 0.403 nats, time alone adds 0.384, but together they add 1.249 without latent feedback. This is consistent with a training–inference mismatch, not proof of a broken scheduler. The official time and commitment rules are intact. Delaying commitments to one per pass made things worse, and revisiting previous writes did not reliably improve either model. Low first-pass accuracy and incoherent text indicate weak base models, but a frozen-checkpoint experiment cannot establish how much more training would help.

## Computation and generated text

Synchronized GPU wall times. Panel seconds cover all 704 blocks in eleven batches of 64 with equal work per strategy at each prefix; initial tensors are ready, metric logging excluded. Layers count actual transformer executions summed over sequences. TFLOPs estimate dense forward work plus the repository's head/selection convention, not hardware counters. Latent reads, all prefix recomputation and all denoising passes are included. Small differences in order generation, masking and revision overhead are reflected in wall time, not modeled separately in FLOPs. Oracle timing covers corrected replay **given** the reference positions, so producing its order from scratch additionally costs a reference run.

| Strategy | Panel layers | Panel TFLOPs | CE / DUO panel s | CE / DUO mean ms per free continuation | CE / DUO generated tokens/s |
|---|---:|---:|---:|---:|---:|
| Confidence-2 | 33,792 | 7.770 | 2.438 / 2.268 | 641 / 594 | 37.5 / 40.4 |
| Random-2 | 33,792 | 7.770 | 2.514 / 2.274 | 613 / 601 | 39.2 / 39.9 |
| Left-to-right-2 | 33,792 | 7.770 | 2.443 / 2.306 | 603 / 567 | 39.8 / 42.4 |
| Confidence-1 | 67,584 | 15.540 | 4.752 / 4.710 | 1,144 / 1,190 | 21.0 / 20.2 |
| Confidence-4 | 16,896 | 3.885 | 1.229 / 1.138 | 263 / 295 | 80.9 / 81.3 |
| Confidence-8 | 8,448 | 1.942 | 0.611 / 0.622 | 142 / 141 | 168.6 / 169.9 |
| Revise-2 | 33,792 | 7.770 | 2.409 / 2.473 | 615 / 552 | 39.0 / 43.5 |
| Oracle replay only | 33,792 | 7.770 | 2.495 / 2.299 | — | — |

Free generation uses the original eight validation prompts (32 tokens) and up to 24 generated tokens. Batch-one measurements include per-block seed setup, prefix construction, confidence/order logic and EOS handling, excluding text rendering and scoring. One warm-up, shuffled arm order per prompt. Use seeds 4500 + prompt index + 1000 × block index so even arms with different pass counts start later blocks with identical noise and recurrent streams. This differs from the pilot's continuous stream **after** the first block. Confidence-2 calls the native decoder directly for each block. Timing is indicative: eight prompts, one repeat, no claim about small differences. CE confidence-4 emitted 170 tokens (one early stop); every other arm emitted 192. Compare panel cost for equal workloads.

| Strategy | Repeated trigrams CE / DUO | Distinct bigrams CE / DUO | Unique token IDs CE / DUO |
|---|---:|---:|---:|
| Confidence-2 | 1.70 / 14.77% | 95.65 / 63.04% | 94 / 14 |
| Random-2 | 0 / 11.93% | 96.20 / 62.50% | 78 / 11 |
| Left-to-right-2 | 2.27 / 26.14% | 92.39 / 54.89% | 70 / 12 |
| Confidence-1 | 1.70 / 21.02% | 94.02 / 64.13% | 99 / 17 |
| Confidence-4 | 1.14 / 16.48% | 91.20 / 60.33% | 61 / 10 |
| Confidence-8 | 15.34 / 23.86% | 67.93 / 50.00% | 29 / 12 |
| Revise-2 | 1.70 / 12.50% | 95.65 / 70.11% | 94 / 19 |

Repeated trigrams = 1 − unique/total trigrams per output, averaged across prompts. Distinct bigrams analogously use unique/total. See [all CE samples](../runs/story-decoding/ce-generation.json) and [all DUO samples](../runs/story-decoding/duo-generation.json). Prompt ending “faucet for the kitchen sink. Mia's”, excerpts:

- CE reference: “ naughty on the theAt. The was veryos and theside started to make the bal..”
- CE one pass: “ mom to the the. the and. The was was it the the the the little and and and was.. was”
- DUO reference: “ mom the the big mom and the and the. They the the the. She was the big the the big. She”
- DUO one pass: “ mom, the and and and the. and and... the big the the the the the the the the the”

One pass cuts estimated work 75% relative to four denoising passes and maximizes agreement with the reference tokens. It does **not** preserve diversity or yield good prose. CE confidence-4 is a useful secondary comparison, but its gains do not establish better language modeling. No arm supports a claim about adaptive recurrent depth.

## Decision and reproduction

**Recommend at most 500K additional input slots per arm (1.5M cumulative each), not a large scale-up.** Resume the same two optimizer states with matched fresh training stories and locked validation noise. Check at 1.25M and 1.5M. At the pilot's measured rates, about 2.7 minutes per arm, 5.4 minutes total for optimizer steps plus evaluation and data preparation. This is a proposal, not a launched run. Keep confidence-2 as the reference, with confidence-4 and one-pass controls. Require improved native generation and selection NLL as well as initial recovery; if only initial predictions improve, stop rather than automatically adding tokens. The motivation is the pilot's rising 500K→1M recovery and the weak starting predictions, not a guarantee of overcoming feedback errors. Do not tune an adaptive policy until fixed-four generates credible text. Then keep commitment schedule fixed while comparing loop counts, charging all coda reads and stopping overhead.

From the repository root with the [existing environment](../README.md) and [pilot artifacts](story_pilot.md#reproduction), use a fresh destination. No model optimization occurs.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
$run="runs/story-decoding-replica"
python -m experiments.story_decoding --root $run
python -m scripts.story_attribution --root $run
python -m scripts.story_decoding_report --root $run
```

[Study runner](../experiments/story_decoding.py), [experimental decoders](../evaluation/story_decoding.py), [metrics](../evaluation/commit_metrics.py), [tests](../tests/test_story_decoding.py). The [run protocol](../runs/story-decoding/protocol.json) lists hardware, seed formulas, story IDs and pilot digest. [CE](../runs/story-decoding/ce-attribution.json) and [DUO](../runs/story-decoding/duo-attribution.json) include panel costs, paired intervals and factorial cells indexed by bitmask (1 = factual writes, 2 = scheduled time, 4 = previous latent). Each cell is [selection accuracy, NLL]. All generated artifacts are Git-ignored.
