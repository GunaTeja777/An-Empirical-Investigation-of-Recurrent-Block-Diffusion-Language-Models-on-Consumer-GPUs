# Frozen 1.5M checkpoints: noise conditioning and fixed depth

**Decision: run a controlled training–inference alignment experiment next, not a 5M extension or a default decoder change.** Holding noise at its maximum improved token agreement, predictive NLL and calibration. It did not fix factual dependence or coherent generation. Four loops did not clearly outperform three in final accuracy. This is a diagnostic, not an adaptive-depth result.

[Protocol](research_plan.md) · [Starting checkpoints](story_continuation.md) · [Local plot](../runs/story-noise/noise-depth.svg) · [Paired results](../runs/story-noise/summary.json)

## Design and leakage checks

30 December 2026, RTX 3050 Laptop, BF16. Both 14,896,768-parameter models were frozen; checkpoint hashes were verified before and after. No training, loss, model or [native decoder](../minibasil/inference/decode.py) changes. The [experimental replay](../experiments/story_mismatch.py) varies only the live block's conditioning time or the fixed loop count. The clean prefix always has zero sigma. Each strategy runs its **own complete trajectory** with confidence top-k writes, unchanged open noise and previous latent feedback. This differs from the preceding one-forward intervention with a fixed history.

- **Evaluation:** the same 64 validation stories × 11 prefixes × 8 positions = 5,632 tokens. Noise seed 674 + prefix length; forward seed 45000 + prefix length. Free generation: the same 64 clean 32-token prefixes, three new blocks, seeds 80640–80642, truncated at EOS. The original four-loop arms matched the [prior study](story_continuation.md) for final accuracy, selection NLL and all generated texts at each write count.
- **Calibration:** [separate validation-only selection](../experiments/story_noise.py) on 48 fresh stories from the same pinned official validation prefix. Excluded known document hashes (including training, tokenizer documents and all earlier panels) and shared 16-token spans with previous windows or other tuning windows. No tuning on the 64 scoring stories or the deterministic tasks. No scoring or fitting on the reserved assessment and adaptive-calibration partitions. The 64 stories remain a reused development panel, not a new test set.
- **Schedules:** decreasing t = open slots / 8 (1, .75, .50, .25 for two writes); full t = 1; intermediate t = .5 throughout, including the initial uniform draw. The training schedule maps t to sigma = −log[.001 + .999(1−t)]. These are conditioning changes, not additional corruption. The validation grid also included constants .75 and .90 and decreasing schedules floored at .75 or .90. Choose minimum held-out NLL at selection over prefixes 8, 40 and 80 (1,152 positions per arm), independently by objective and write count. Exact duplicate trajectories were evaluated once; [calibration scores](../runs/story-noise/calibration.json) and per-family aliases retain the identities.
- **Depth:** separately vary 1–4 loops under the original schedule with two writes. Both checkpoints were trained at four, not with randomized depth. Full coda and output head at each pass. No dynamic exits.
- **Uncertainty:** 10,000 paired story bootstrap draws, keeping all prefixes together; fact-pair contrasts resample within task type. Intervals are 95%, descriptive, conditional on the frozen weights and noise draws, not corrected for multiple comparisons. No human preference study or claim of generalization to other seeds.

## Schedule results, fixed four loops

**Validation chose full noise for both models at two and four writes.** Calibration NLL, original → full: CE 6.711 → 6.018 and 6.403 → 5.839; DUO 6.581 → 6.067 and 6.305 → 5.918. At eight writes the decreasing, full and calibrated schedules are the identical one-pass t = 1 condition. The table combines identical results instead of counting them as independent wins.

NLL scores each position's reference token before its first write; it is not a joint sequence likelihood. ECE = 20-bin top-1 expected calibration error. Context = rotated-prefix selection NLL minus true-prefix NLL with complete, matched rollouts (nats/token). Repair = change in raw selection accuracy from correcting the preceding write group for **one** forward at a time, holding the factual positions, latent and recurrent draw fixed. It excludes inserted labels from credit and never affects the main rollout. Final accuracy counts positions after early EOS as misses. No full reference block was recovered exactly (0/704 in every condition).

| Model | Writes | Schedule | Final | NLL | ECE | Context | Repair, pp | Repeat-3 | Distinct-2 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| CE | 2 | Decreasing | 6.98% | 6.871 | 15.10% | 1.104 | +6.41 | 0.85% | 95.65% |
| CE | 2 | Full / calibrated | 8.03% | 6.104 | 5.57% | 0.970 | +7.40 | 2.06% | 89.80% |
| CE | 2 | Intermediate | 5.79% | 6.765 | 22.29% | 1.168 | +6.61 | 0.57% | 96.33% |
| CE | 4 | Decreasing | 8.20% | 6.466 | 9.38% | 1.071 | +7.48 | 3.20% | 88.32% |
| CE | 4 | Full / calibrated | 8.91% | 5.905 | 2.77% | 0.960 | +7.99 | 3.69% | 84.64% |
| CE | 4 | Intermediate | 6.29% | 6.484 | 19.46% | 1.165 | +7.74 | 0.43% | 96.47% |
| CE | 8 | Original / full / calibrated | 10.28% | 5.581 | 0.91% | 0.906 | — | 24.29% | 60.46% |
| CE | 8 | Intermediate | 6.75% | 6.141 | 16.78% | 1.124 | — | 2.77% | 89.47% |
| DUO | 2 | Decreasing | 6.32% | 6.710 | 4.66% | 0.704 | +4.81 | 4.48% | 84.46% |
| DUO | 2 | Full / calibrated | 6.73% | 6.151 | 2.12% | 0.578 | +4.67 | 4.97% | 79.76% |
| DUO | 2 | Intermediate | 5.88% | 6.774 | 6.99% | 0.755 | +5.11 | 3.84% | 86.21% |
| DUO | 4 | Decreasing | 7.03% | 6.327 | 3.49% | 0.612 | +4.97 | 6.18% | 78.60% |
| DUO | 4 | Full / calibrated | 7.49% | 5.960 | 2.07% | 0.539 | +3.92 | 10.09% | 71.26% |
| DUO | 4 | Intermediate | 6.68% | 6.412 | 5.27% | 0.709 | +5.59 | 3.62% | 82.74% |
| DUO | 8 | Original / full / calibrated | 8.79% | 5.844 | 1.41% | 0.485 | — | 25.85% | 56.25% |
| DUO | 8 | Intermediate | 8.03% | 5.973 | 3.46% | 0.604 | — | 16.26% | 66.24% |

### Full minus decreasing, two writes

| Paired change | CE [95% interval] | DUO [95% interval] |
|---|---:|---:|
| Final accuracy (pp) | +1.05 [0.66, 1.42] | +0.41 [0.02, 0.78] |
| NLL (nats) | −0.767 [−0.803, −0.733] | −0.558 [−0.596, −0.520] |
| ECE (pp) | −9.53 [−10.05, −9.00] | −2.54 [−2.93, −2.04] |
| Context advantage (nats) | −0.133 [−0.180, −0.087] | −0.126 [−0.173, −0.079] |
| Repair benefit (pp) | +0.99 [0.37, 1.65] | −0.14 [−0.69, 0.41] |
| Distinct bigrams (pp) | −5.86 [−7.96, −3.69] | −4.70 [−7.08, −2.38] |

### Accuracy of the newly selected positions by denoising pass

| Objective / schedule | Two writes: passes 1 → 4 | Four writes: passes 1 → 2 |
|---|---|---|
| CE original | 18.96 → 5.68 → 1.99 → 1.35% | 14.38 → 2.20% |
| CE full | 18.96 → 7.46 → 3.12 → 2.56% | 14.38 → 3.59% |
| CE intermediate | 8.38 → 7.60 → 4.62 → 2.56% | 7.95 → 4.65% |
| DUO original | 13.28 → 5.75 → 4.12 → 2.13% | 10.55 → 3.55% |
| DUO full | 13.28 → 6.53 → 4.97 → 2.13% | 10.55 → 4.44% |
| DUO intermediate | 12.86 → 5.11 → 2.77 → 2.77% | 10.05 → 3.30% |

The selection sets get harder, so falling accuracy by itself does not measure propagation. With identical initial predictions, full noise reduced the first-to-final loss from 3.30 to 2.26 pp for CE and 2.47 to 2.06 pp for DUO. But fixing previous errors still helped considerably. In CE, third-pass mean confidence fell from 27.00% to 11.80% while selection accuracy rose from 1.99% to just 3.12%. Constant half noise was particularly misleading at initialization: CE selected at 51.23% confidence with 8.38% accuracy. The evidence favors a partial conditioning mismatch, not a complete cure via a scalar time change.

## Context and coherence

[Deterministic tasks](../evaluation/context_completion.py): 128 minimal pairs, 32 each for color recall, binding a person to a destination, tracking a changed color, and word repetition. Each 32-token prompt has one intended next token. Swap one fact or two assignments, changing the answer while preserving length and the question. Within a pair and across settings, use identical initial random blocks and recurrent streams (4432, 41532). Score the first generated token from an **unrestricted** block, not a constrained answer. Separately compare its selection logits for the two possible answers (ties get half credit). A fixed preference can get 50% on that comparison without using context.

| Model / two writes | Free exact (256) | Correct on both sides (128) | Answer changed | Two-choice | Free exact, sentence control |
|---|---:|---:|---:|---:|---:|
| CE decreasing | 5.47% | 0 | 4.69% | 52.34% | 4.30% |
| CE full | 5.86% | 0 | 4.69% | 50.00% | 5.86% |
| CE intermediate | 5.08% | 0 | 1.56% | 50.98% | 4.69% |
| DUO decreasing | 4.69% | 0 | 3.91% | 50.00% | 4.69% |
| DUO full | 5.47% | 0 | 2.34% | 49.61% | 5.47% |
| DUO intermediate | 4.30% | 0 | 2.34% | 50.00% | 4.69% |

Every free hit in these six rows was **“park”**. Always answering “park” would get 15/256 (5.86%). Neither model answered both sides of any pair correctly at **any** tested setting. The initial bank uses window-like clipped lead-ins and 12 prompts have “a orange”; a [second control](../scripts/story_context_control.py) uses complete lead-ins and neutral articles, with the same facts and noise. The zero-pair result persisted. Tasks use four synthetic English templates; they are not a broad measure of language understanding.

Generation repetition = duplicate trigram fraction, diversity = distinct bigram fraction, averaged over the 64 continuations. Under full noise CE lost 3.05 unique tokens per response on average and DUO lost 2.02. For the same first prompt ending “faucet for the kitchen sink. Mia's”, the four-loop, two-write continuations included:

- CE decreasing: “ eas both able sing tinyper new sing. Finally. They was so happy happily the button and fairy..”
- CE full: “ mom both,, and the new, and it and the park.. They were the other and the and sl.”
- DUO decreasing: “ mom was very to the big. The, then, the, the big, the park. He looked up.”
- DUO full: “ mom was happy to the. He. He the end and wanted and the. He was so happy and said..”

Line breaks normalized. Fragments and repeated generic phrases remain. Prefix rotation affects probabilities, but the minimal pairs show that this does not imply using the relevant fact. The samples and surface metrics are qualitative diagnostics, not a blinded human rating.

## Fixed-depth diagnostic (original schedule, two writes)

| Model | Loops | First proposal | Final | NLL | ECE | Free fact accuracy | Panel time |
|---|---:|---:|---:|---:|---:|---:|---:|
| CE | 1 | 9.20% | 6.37% | 6.831 | 14.57% | 1.95% | 1.34 s |
| CE | 2 | 10.01% | 6.80% | 6.865 | 14.92% | 4.30% | 1.96 s |
| CE | 3 | 10.25% | 7.01% | 6.849 | 14.95% | 4.69% | 2.52 s |
| CE | 4 | 10.28% | 6.98% | 6.871 | 15.10% | 5.47% | 2.44 s |
| DUO | 1 | 8.01% | 5.66% | 6.735 | 7.30% | 3.91% | 2.07 s |
| DUO | 2 | 8.70% | 5.98% | 6.744 | 5.88% | 4.30% | 2.34 s |
| DUO | 3 | 8.74% | 6.20% | 6.729 | 5.07% | 4.69% | 2.96 s |
| DUO | 4 | 8.79% | 6.32% | 6.710 | 4.66% | 4.69% | 3.15 s |

| Increment | CE first Δ, pp [95%] | CE final Δ, pp [95%] | DUO first Δ, pp [95%] | DUO final Δ, pp [95%] |
|---|---:|---:|---:|---:|
| 1 → 2 | +0.82 [0.46, 1.17] | +0.43 [−0.18, 1.03] | +0.69 [0.32, 1.05] | +0.32 [−0.18, 0.80] |
| 2 → 3 | +0.23 [−0.02, 0.48] | +0.21 [−0.25, 0.66] | +0.04 [−0.20, 0.27] | +0.21 [−0.11, 0.55] |
| 3 → 4 | +0.04 [−0.18, 0.25] | −0.04 [−0.37, 0.30] | +0.05 [−0.12, 0.23] | +0.12 [−0.16, 0.43] |

The second loop helps initial prediction. Later benefits are uncertain. End-to-end 1 → 4 final gains were +0.60 pp [−0.07, 1.28] CE and +0.66 pp [0.11, 1.21] DUO. The fourth loop fixed 31 CE matches and lost 33; DUO gained 29 and lost 22. Similar averages can hide changes on individual examples. Failure to detect a difference is not equivalence.

Each pass costs 4 + 2 × loops transformer layers. Across the two-write panel, depths 1/2/3/4 executed 16,896 / 22,528 / 28,160 / 33,792 layer-sequences, approximately 3.878 / 5.176 / 6.473 / 7.770 TFLOPs. Four or eight writes at depth four cost 3.885 or 1.942 TFLOPs. Changing conditioning alone does not remove a model pass. Times are single synchronized wall-clock replays of 11 batches of 64 with inputs ready, excluding metric logging, oracle and rotated passes. System load varied; do not interpret these spot timings as speed guarantees. No adaptive readout overhead was incurred because no adaptive policy ran.

## Recommendation

**Controlled alignment experiment, not yet launched.** Use the frozen full-noise arm as an inference control, not a replacement for the reference decoder. Its better scores came with poorer diversity and no evidence of reliable fact tracking. A further scale-up alone is not justified.

To isolate the mismatch, start paired CE continuations from the same checkpoint with the same data, optimizer state, times and exposure. On a small prespecified fraction of training-only blocks, use no-gradient predictions from a frozen copy to select two positions from a uniform start. In the control put true tokens in those positions; in the treatment put the predicted tokens there. Match positions, open noise, conditioning, proposal cost and unchanged CE scoring. Use the original denoising pipeline elsewhere and keep DUO untouched; this would be a diagnostic data intervention, not a Basil reproduction. Evaluate untouched natural text and new fact pairs with fixed commitment schedules. Require lower error propagation without loss of contextual relevance or diversity before comparing adaptive compute. No additional experiment is implied by these results.

## Reproduction

Use the [isolated environment](../README.md) and local [1.5M checkpoints and data](story_continuation.md#reproduction). From the repository root, choose a fresh output path:

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
$run="runs/story-noise-replica"
python -m experiments.story_noise --root $run
python -m experiments.story_mismatch --root $run
python -m scripts.story_context_control --root $run
python -m scripts.story_noise_report --root $run
```

The final command alone regenerates the figure and summary. Omit `--root` to read the local completed study. [CE](../runs/story-noise/ce/) and [DUO](../runs/story-noise/duo/) contain per-arm trajectories, paired intervals, completion results, generated strings, prompts, cost and aliases. The [summary](../runs/story-noise/summary.json) includes marginal gains/losses and per-pass accuracy. [Tests](../tests/test_story_noise.py) cover native equivalence, live conditioning, factual/repair separation, paired prompts, calibration disjointness and saved comparisons. Artifacts are local, Git-ignored and separate from prior runs.
