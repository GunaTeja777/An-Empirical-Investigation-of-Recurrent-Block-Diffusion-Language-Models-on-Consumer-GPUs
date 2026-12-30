# TinyStories · continuing the paired 1M checkpoints

30 December 2026 · single RTX 3050 Laptop · validation only · four recurrent loops

**Stop at 1.5M.** Both models improved held-out denoising, but neither clearly improved final two-write accuracy. DUO's first-to-final accuracy loss widened from 1.01 to 2.47 points. Shorter commitment schedules improved token agreement without establishing coherent generation. No adaptive-depth claim.

[Original pilot](story_pilot.md) · [Decoding diagnosis](story_decoding.md) · [Plan](research_plan.md) · [Local curves](../runs/story-continue/progress.svg) · [Local estimates and paired intervals](../runs/story-continue/summary.json)

## What is matched

- [Continuation driver](../experiments/story_continue.py): exact 14,896,768-parameter CE and original DUO weights, all 73 AdamW parameter states including moments and step counters, and cumulative update seed schedule from the 1M pilot. The two frozen parent hashes and data identity are in the [protocol](../runs/story-continue/protocol.json). The same optimizer settings, CE LR 0.0001 and DUO LR 0.0008, BF16, clip 10, 90% detached latent retention and per-microbatch stratified times apply. The same input order and update seeds are used across objectives. This compares selected configurations, not the isolated effect of changing only the objective.
- New training windows use the existing pinned TinyStories training prefix and frozen tokenizer. Exclude normalized document hashes from every previous panel and the pilot extension, all 1,600 tokenizer documents and complete stories from the cached validation prefix. Exclude any contiguous 16-token match with held-out windows and any 32-token match with past or newly accepted training windows. These are exact-overlap safeguards, not proof of semantic uniqueness. No calibration or assessment window is scored.
- Seed 7732, 5,210 new stories. Each 250K interval has 2,604 full 96-slot windows plus one 16-slot window; each first eight slots are unscored. Per objective, 500,000 new input slots, 458,320 new scored targets, 652 AdamW updates. At 1M / 1.25M / 1.5M: 1,305 / 1,631 / 1,957 cumulative updates. The denominator excludes right padding. Do not confuse input exposures with target counts.
- [Matched replay](../experiments/story_progress.py) re-evaluates the 1M controls and both milestones. Same 64 validation stories, 11 prefixes each, 704 blocks, 5,632 held-out positions. Macro recovery pools genuinely changed tokens at each of t = 0.1/0.25/0.5/0.75/uniform, then averages the five accuracies. Context gain = first-pass NLL with rotated prefix minus true prefix, holding noise and recurrent draws fixed. Higher is better.
- Confidence-2 is the reference, 4 is the two-pass control and 8 predicts the full block at once. These are **commitments per pass**, not recurrent depths. Scores use the [previous study's definitions](story_decoding.md#controlled-design). Final accuracy counts tokens after early EOS as misses. Predictive NLL and 20-bin top-1 expected calibration error (ECE) are measured before each position's first write, not on already revealed targets. This NLL is not joint sequence perplexity. Lower ECE and NLL are better.
- Confidence intervals below use 10,000 paired bootstrap draws over whole validation stories (seed 293); all positions, noise levels, checkpoints and decoders stay paired for each contrast. ECE is recomputed from bin sums within each draw. These are descriptive 95% intervals on one reused validation panel, not independent training seeds, test results or multiplicity-adjusted bounds.
- Native free generation uses the eight earlier prompts and stock decoder. The original pilot screen uses a continuous RNG stream; paired strategy timing uses the decoding study's shared per-block seeds. An additional vectorized panel generates 24 tokens from **all 64** clean 32-token prefixes with fresh shared seeds 80640–80642 and truncation at first EOS. No reference token enters free generation. The reference continuations are used only for comparison. Text repetition, unique tokens and training-bigram support describe surface patterns, not factual or narrative coherence.

## Training and held-out learning

| Objective | Slots | Train loss | Validation loss | Changed recovery | Uniform accuracy | Uniform NLL | Context gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| CE | 1M | 3.089 | 2.795 | 14.53% | 9.32% | 5.754 | 0.718 |
| CE | 1.25M | 2.901 | 2.664 | 16.70% | 9.64% | 5.633 | 0.815 |
| CE | 1.5M | 2.803 | 2.597 | 19.09% | 10.28% | 5.581 | 0.906 |
| DUO | 1M | 5.861 | 5.690 | 10.49% | 6.59% | 5.939 | 0.301 |
| DUO | 1.25M | 5.433 | 5.501 | 13.37% | 8.06% | 5.904 | 0.362 |
| DUO | 1.5M | 5.178 | 5.239 | 14.83% | 8.79% | 5.844 | 0.485 |

Training loss is weighted by scored targets over the preceding interval. The two objectives' absolute losses are not directly comparable. The pilot validation protocol is unchanged, including independent block times and 90% feedback with a fixed seed. CE took 175.38 s of synchronized optimizer steps (2,851 slots/s), DUO 178.84 s (2,796 slots/s); combined 354.22 s, excluding validation and checkpoint I/O. Peak PyTorch training allocations during the extension were 1,072 / 1,160 MiB. Clip norm 10 was reached on 11 / 652 CE and 5 / 652 DUO updates. No additional exposure beyond 1.5M.

## Commitment comparison

Each cell in the three strategy columns gives **final token accuracy / selection NLL / ECE**. No complete eight-token reference block was exactly matched at any checkpoint or commitment count. Exact reference matching alone is a weak measure of open-ended text quality.

| Model | Slots | 2 writes (native) | 4 writes | 8 writes (one pass) |
|---|---:|---:|---:|---:|
| CE | 1M | 6.37% / 7.004 / 16.59% | 7.17% / 6.707 / 12.95% | 9.32% / 5.754 / 2.23% |
| CE | 1.25M | 6.30% / 6.962 / 16.13% | 7.40% / 6.595 / 11.32% | 9.64% / 5.633 / 2.06% |
| CE | 1.5M | 6.98% / 6.871 / 15.10% | 8.20% / 6.466 / 9.38% | 10.28% / 5.581 / 0.91% |
| DUO | 1M | 5.58% / 6.473 / 2.53% | 5.89% / 6.249 / 1.35% | 6.59% / 5.939 / 0.82% |
| DUO | 1.25M | 5.95% / 6.588 / 5.70% | 7.12% / 6.331 / 5.12% | 8.06% / 5.904 / 2.85% |
| DUO | 1.5M | 6.32% / 6.710 / 4.66% | 7.03% / 6.327 / 3.49% | 8.79% / 5.844 / 1.41% |

### Paired changes, 1.5M minus 1M

Percentage points (pp) unless marked nats. Zero is included in **both** native final-accuracy intervals. The unconditional mode is 6.50% on uniform starts. These endpoints do not establish robustly better native generation.

| Metric | CE Δ [95% interval] | DUO Δ [95% interval] |
|---|---:|---:|
| Macro changed-token recovery | +4.56 [3.46, 5.69] | +4.34 [3.35, 5.34] |
| Correct-prefix advantage, nats | +0.188 [0.163, 0.212] | +0.184 [0.154, 0.215] |
| 8 writes: initial accuracy | +0.96 [0.44, 1.49] | +2.20 [1.53, 2.84] |
| 4 writes: final accuracy | +1.03 [0.43, 1.62] | +1.14 [0.43, 1.86] |
| 2 writes: final accuracy | +0.60 [−0.23, 1.44] | +0.75 [0.00, 1.47] |
| 2 writes: selection NLL, nats | −0.132 [−0.208, −0.056] | +0.237 [0.154, 0.320] |
| 2 writes: ECE | −1.49 [−2.50, −0.49] | +2.12 [1.31, 2.80] |
| 2 writes: first-to-final accuracy loss | +0.36 [−0.51, 1.23] | +1.46 [0.62, 2.31] |
| 2 writes: benefit of repairing last pair | +1.70 [0.94, 2.49] | +1.70 [0.89, 2.54] |

## Does extra training reduce error propagation?

**No evidence of a reduction.** The first-to-final accuracy loss was 2.95 → 3.34 → 3.30 pp for CE and 1.01 → 2.11 → 2.47 pp for DUO. The latter increase is supported by the paired interval. The difference between selection NLL and first-pass NLL grew from 1.250 to 1.291 nats for CE (uncertain) and 0.534 to 0.865 nats for DUO. Better initial guesses and greater context sensitivity did not translate into proportional improvements on self-generated histories.

The [interventions](../evaluation/story_decoding.py) hold positions, open noise and random state fixed. For one forward, replace only the last selected pair with its true tokens while leaving the factual latent untouched. Measure the benefit on **new** positions only. No free-generation score receives credit for injected tokens. A stronger model might simply benefit more from correct information. To separate this from harm caused by incorrect words, also restore the original random tokens without injecting labels, or set the noise level to full while keeping the actual words.

| Objective | Slots | Repair-last acc. gain | Remove all writes: NLL gain | Full-noise time: NLL gain |
|---|---:|---:|---:|---:|
| CE | 1M | +4.71 pp | 0.871 | 0.847 |
| CE | 1.25M | +5.45 pp | 1.020 | 0.837 |
| CE | 1.5M | +6.41 pp | 0.921 | 0.826 |
| DUO | 1M | +3.11 pp | 0.537 | 0.162 |
| DUO | 1.25M | +4.10 pp | 0.683 | 0.517 |
| DUO | 1.5M | +4.81 pp | 0.822 | 0.543 |

- At 1.5M, when both first writes were incorrect, repairing them raised second-pass accuracy on still-open tokens from 3.34% to 13.83% (CE, 2,754 positions) and from 4.97% to 10.80% (DUO, 3,120 positions). These subsets differ by checkpoint; use the paired all-story estimates above for longitudinal comparisons.
- DUO's label-free benefit from removing earlier writes grew by 0.285 nats [0.215, 0.357], and the benefit of full-noise conditioning grew by 0.380 [0.345, 0.415]. For CE the respective changes were +0.050 [−0.021, 0.121] and −0.021 [−0.054, 0.010]. These overlapping interventions are **not additive**.
- CE's first two predictions at 1.5M averaged 18.90% confidence and 18.96% accuracy. On pass 3 those numbers were 27.00% and 1.99%. DUO went from 14.16% and 13.28% to 10.47% and 4.12%. A confident later prediction cannot be treated as evidence for early recurrent exit.
- The evidence supports a mismatch: at lower training noise many tokens are truly retained; at the same nominal decoding time most earlier commitments are wrong. This is not proof of an implementation defect or a claim that training can never resolve it.

## Free-generation quality

64 matched validation continuations per condition. Repetition = mean fraction of duplicate token trigrams within each response, diversity = mean distinct token bigrams / total token bigrams. Bigram support uses the original frozen 1,024-window training index. Unique IDs are per response, not pooled. The final latency column uses the separate eight batch-one prompts and synchronized wall time, not the vectorized panel. Short spot measurements include per-block seeding and EOS handling.

| Model / slots | Writes | Repeat-3 | Distinct-2 | Supported | Unique IDs | ms / prompt |
|---|---:|---:|---:|---:|---:|---:|
| CE 1M | 2 | 1.07% | 95.45% | 54.62% | 18.63 | 641 |
| CE 1.25M | 2 | 0.85% | 94.90% | 64.67% | 17.80 | 663 |
| CE 1.5M | 2 | 0.85% | 95.65% | 64.40% | 17.95 | 607 |
| CE 1.5M | 4 | 3.20% | 88.32% | 60.15% | 14.59 | 272 |
| CE 1.5M | 8 | 24.29% | 60.46% | 61.62% | 8.53 | 142 |
| DUO 1M | 2 | 14.70% | 66.58% | 65.56% | 8.59 | 594 |
| DUO 1.25M | 2 | 10.65% | 73.30% | 74.12% | 9.98 | 659 |
| DUO 1.5M | 2 | 4.48% | 84.46% | 80.32% | 13.36 | 801 |
| DUO 1.5M | 4 | 6.18% | 78.60% | 70.58% | 10.77 | 375 |
| DUO 1.5M | 8 | 25.85% | 56.25% | 58.97% | 6.56 | 215 |
| Reference continuations | — | 0.14% | 98.57% | 79.62% | 20.98 | — |

Both objectives passed the original **numerical** eight-prompt screen at 1.25M and 1.5M, but neither produced credible narratives on inspection. CE improved native bigram support by 9.78 pp [6.11, 13.59] with little change in repetition. DUO reduced within-output repetition by 10.22 pp [7.67, 12.89], yet repeatedly used the same content across prompts. In a post-hoc check, “park” occurred in 0 → 19 → **38 of 64** native DUO continuations, versus 0/64 reference continuations. At 1.5M, it appeared in 20/64 with four writes and 1/64 with eight. This is a descriptive illustration, not a prespecified significance test. Cross-prompt counts use lowercase ASCII word sequences and count each word/phrase at most once per response.

Same first prompt ending “faucet for the kitchen sink. Mia's”; native 1.5M excerpts with paired block seeds:

- CE: “ mom and wanted toAt the flour. They were happy to play and said, "Thank you, I love read your”
- DUO: “ mom was the big and the park. He looked, the big the park and wanted the park..”

## Decision

**Do not continue to 5M on this evidence.** The improved recovery is real on this panel. Native accuracy remains uncertain, DUO's predictive NLL got worse, and sample quality falls short. Four writes deserve inclusion in future evaluations, especially for CE, but one pass maximizes token agreement at the expense of much greater repetition. No commitment-count comparison demonstrates a recurrent-depth benefit.

Next, keep both 1.5M checkpoints frozen. Test whether the scheduled assumption about how many inputs are reliable explains the failures by comparing the original schedule against full-noise conditioning throughout an actual rollout with identical starting noise. This would test the one-forward intervention under self-generated trajectories without changing training or the reference decoder. Keep recurrent depth fixed until output quality is credible. Then compare depths 1–4 and adaptive with commitment count held fixed, including every coda, stopping check and latency cost. No such experiment or further training was launched.

## Reproduction

With the [pilot](story_pilot.md#reproduction) and [decoding study](story_decoding.md#decision-and-reproduction) available locally, from the repository root in the isolated environment:

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
$run="runs/story-continue-replica"
python -m experiments.story_continue --root $run
python -m experiments.story_progress --root $run
python -m scripts.story_progress_report --root $run
```

The first command trains the bounded extension. The second replays saved weights, checking the 1M baseline against the earlier study. The last command only rebuilds reports; omit `--root` to use the completed local run. Checkpoints, optimizer logs, all per-pass measurements, paired bootstrap intervals, prompts and generated samples are in [CE](../runs/story-continue/ce/) and [DUO](../runs/story-continue/duo/). Original 1M models remain in [the pilot](../runs/story-pilot/). Large artifacts are Git-ignored. See [continuation tests](../tests/test_story_continue.py).
