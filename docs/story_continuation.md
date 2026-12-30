# TinyStories · continuing the paired 1M checkpoints

30 December 2026 · single RTX 3050 Laptop · validation only · four recurrent loops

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
