# Fixed-depth baseline recovery

**Question:** can the existing model learn from a small fixed set, and can it generate correct answers on new arithmetic problems? The goal is a fixed-depth reference for subsequent adaptive-depth research. No architecture, decoder, DUO or loss-function changes are required. The previous token-value score appears only as a historical diagnostic arm. It is excluded from the memorization check, LR sweep and model selection.

## 1. Full-corruption diagnostic

The [diagnostic](../experiments/corruption.py) replays the previous fold-120 seed-211 denoising CE checkpoint. It fits two matched arms from the same 1M weights, using the saved tokenizer, 76 × 5 direct-answer rows, 9,120 aligned tokens, the identical balanced example order and orientation, AdamW at 0.0004 and the original fold's clipping threshold. Full corruption feeds an entirely uniform eight-token block after the clean prompt with the **native first-pass** conditioning, no latent or gold length. The training labels enter only scoring. This also removes the standard training self-conditioning path; the contrast is not an isolated noise-rate effect. The last arm reuses the previous token-value implementation and its fixed coefficient on those same full-corruption logits; it does not introduce a new objective.

[Trajectory inspection](../evaluation/trajectory.py) observes, but never modifies, four-loop generation with two commits per pass. At each pass the preview keeps committed tokens and fills open positions with current argmaxes. These are not necessarily committed answers. The final preview must equal native generation; the CE replay also matched the stored final test outputs. Each trace stores raw token IDs, committed positions, confidence, text, grade and EOS behavior.

| Arm | Validation hits after passes 1 / 2 / 3 / 4 (of 10) | Test hits (of 10) | Test digit accuracy, pass 1 → 4 |
|:---|:---|:---|---:|
| Denoising CE | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 33.3% → 24.0% |
| Full-corruption CE | 1 / 2 / 2 / 2 | 2 / 2 / 1 / 2 | 43.8% → 41.2% |
| Full CE + prior score | 1 / 1 / 2 / 2 | 0 / 0 / 1 / 1 | 31.2% → 31.6% |

| Full CE prompt | Gold | Pass 1 | Pass 2 | Pass 3 | Pass 4 |
|:---|---:|---:|---:|---:|---:|
| 8+8 | 16 | 16 | 16 | 11 | 11 |
| 2+9 | 11 | 10 | 10 | 10 | 11 |
| 7+3 | 10 | 10 | 10 | 10 | 10 |
| 4+2 | 6 | 0 | 1 | 1 | 1 |

Full CE's two correct first-pass answers are not the same two as its final answers. Later passes both helped and hurt. Six of the 20 first-pass commitments in full CE were **after** the reference EOS position (ten in standard CE), illustrating how confidence can be spent on irrelevant positions. This is a post-hoc observation, not an oracle used by the decoder. One previously examined split and one seed cannot establish a reliable winner.

**Post-commit check.** Replayed all 60 trajectories from saved weights and checked every preview and commitment against the original recordings. After each pair of commits, locked tokens have point mass one and open slots retain that pass's native softmax. For every integer 0–99 take the product of the probabilities of FINAL, its canonical digits, and EOS; ignore the suffix. Valid mass is the sum over those disjoint paths, gold mass the single reference path. These are snapshot probabilities under independent slots, **not** the likelihood of later greedy decoding. Labels are used only for measurement. At the last pass everything is locked; gold mass is exact match on this panel.

| Test mean | Valid mass after commits 2 / 4 / 6 / 8 | Gold mass after commits 2 / 4 / 6 / 8 |
|:---|:---|:---|
| Denoising CE | 98.6 / 74.2 / 57.0 / 50.0% | 5.8 / 2.6 / 1.9 / 0.0% |
| Full-corruption CE | 99.4 / 99.3 / 100.0 / 100.0% | 7.6 / 7.2 / 8.9 / 20.0% |
| Full CE + prior score | 98.1 / 98.2 / 100.0 / 100.0% | 5.8 / 4.9 / 6.5 / 10.0% |

The first pass already puts little probability on the right number, even where numerical syntax is nearly certain. Later decoding can compound errors, but it is not the only failure.

## 2. Memorization gate

An independent random initialization (seed 321), MiniBasil 14,896,768 parameters, fixed four, denoising CE, 90% latent self-conditioning, AdamW 0.0004 and clip 10. Repeat eight questions twice per batch; no vocabulary restrictions, answer injection or forced EOS. The test requires ≥23/24 **stock decoder** generations, across three noise streams. A batched check every 25 steps triggers stock verification.

| Update | Aligned tokens | Mean loss over last 25 steps | Batched EM | Stock EM |
|---:|---:|---:|---:|---:|
| 25 | 9,600 | 4.906 | 0/24 | — |
| 50 | 19,200 | 1.096 | 11/24 | — |
| 75 | 28,800 | 0.106 | 24/24 | 24/24 |

All four stock previews were correct for all eight problems in each stream at step 75. The fixed equations were 1+2, 4+1, 2+5, 6+3, 7+3, 8+4, 5+9 and 9+8. The gate demonstrates memorization of **eight** examples, not 24 independent questions or generalization. Each question had 150 training exposures. None of these weights initializes the sweep.

## 3. Graded arithmetic and selection protocol

The [generator](../data/graded.py) builds 4,736 verified questions (seed 1701). Eight equally represented levels: two-digit addition without/with carry, nonnegative two-digit subtraction without/with borrow, two-digit multiplication, exact division (two-digit quotient and divisor), and three-digit addition without/with carry. Each consecutive group of eight has one row per level. Python answers are independently checked with SymPy. Canonical task IDs, including commutative swaps, and prompt text are disjoint across splits. Different operations may share operands. This is a new random-initialization experiment, not a continuation from the pilot.

| Split | Rows | Distinct answer strings | Rows with answer absent from training |
|:---|---:|---:|---:|
| Train | 4,096 | 1,271 | — |
| Validation | 128 | 111 | 26 |
| ID test | 256 | 188 | 51 |
| OOD larger operands | 128 | 124 | 98 |
| OOD alternative wording | 128 | 109 | 32 |

OOD range uses four-digit addition and three-digit subtraction, factors, quotients and divisors. It can also require longer answers. OOD wording changes “Compute …” to “What is the value of …?” with distinct problems at ID difficulty. It is not a same-question paired paraphrase test. The original train-only 4,096-token BPE is frozen for every arm.

[Screen](../experiments/baseline.py) · [Settings](../configs/baseline.toml) · [Analysis](../scripts/baseline_report.py). Single training seed 551, random initialization; CE and DUO have identical initial weights. The original parameter-matched AR control has 14,895,660 parameters, six ordinary causal layers and FFN 1,778. MiniBasil retains the original 14,896,768 parameters and executes four loops. AR uses shifted CE. Both diffusion controls use the same variable block-corruption schedule and latent self-conditioning rate 0.9. DUO uses the original exact implementation, not an auxiliary or surrogate. All arms score direct replies including EOS, not prompt or PAD. AdamW, BF16, norm clipping at 10, batch 32, one common ordering, no warmup, no replay. Equal aligned budgets are not equal FLOPs.

At each budget use the same 128 previously seen training examples and 128 validation examples. These are **generation** scores, not teacher-forced likelihoods. The training panel is the first 128 examples, not a claim about the entire training set. Validation losses use fixed noise, and are not comparable across objectives. Use the existing batched one-block evaluator, eight output slots (enough for six digits plus FINAL and EOS), two confidence commits per diffusion pass and greedy causal generation. A correct answer requires FINAL, a canonical numeric string and EOS. Digit accuracy counts matches from the left, divided by summed maximum lengths, penalizing missing and extra characters.

The first screen evaluates 16/32/64 updates. Select one rate per family at 64 by validation exact match, then digit accuracy, then completion, then lower learning rate. Restore weights **and optimizer** and continue each winner to 128 updates, a single pass through 4,096 unique problems. Freeze the overall and diffusion-only ranking at that point, before any ID/OOD scoring. No adaptive policy selection or additional supervision.

## 4. Results on the graded dataset

**Learning-rate screen at 49,152 aligned tokens.** Train and validation exact match are counts out of 128 each. Train loss is the mean for updates 33–64 and validation loss is from the current checkpoint. Bold rates were continued. All nine arms had zero validation hits at selection, so the digit tie-break determined the rates.

| Objective | LR | Train / val hits | Train / val digit | Val complete | Train / val loss |
|:---|---:|:---|:---|---:|:---|
| AR | 0.0001 | 2 / 0 | 15.1 / 15.3% | 100% | 2.530 / 1.970 |
| AR | **0.0004** | 1 / 0 | 15.4 / 16.2% | 100% | 1.444 / 1.320 |
| AR | 0.0008 | 4 / 0 | 14.4 / 13.1% | 100% | 1.445 / 1.338 |
| CE | 0.0001 | 0 / 0 | 0 / 0% | 0% | 4.332 / 2.775 |
| CE | **0.0004** | 0 / 0 | 12.0 / 10.5% | 100% | 1.086 / 0.895 |
| CE | 0.0008 | 0 / 0 | 10.8 / 8.4% | 100% | 0.868 / 0.823 |
| DUO | 0.0001 | 0 / 0 | 0 / 0% | 0% | 4.690 / 3.304 |
| DUO | 0.0004 | 0 / 0 | 0 / 0% | 0% | 2.289 / 2.195 |
| DUO | **0.0008** | 0 / 0 | 7.2 / 6.7% | 61.7% | 2.120 / 1.686 |

**Learning curves for the selected rates.** Entries are seen / validation hits, each out of 128. Digit and loss columns are validation values at the same four budgets, in order. At 98,304 tokens training digit accuracies were 16.5%, 12.3%, 11.8%; training losses over updates 65–128 were 1.298, 0.745, 1.530 respectively.

| Objective | 12,288 | 24,576 | 49,152 | 98,304 | Digit accuracy (%) | Loss |
|:---|:---|:---|:---|:---|:---|:---|
| AR | 1 / 0 | 1 / 1 | 1 / 0 | 1 / 1 | 11.0 → 13.5 → 16.2 → 17.3 | 2.472 → 1.620 → 1.320 → 1.264 |
| CE | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 → 0.9 → 10.5 → 14.0 | 3.493 → 1.710 → 0.895 → 0.754 |
| DUO | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 1 | 0 → 0 → 6.7 → 14.2 | 2.301 → 2.347 → 1.686 → 1.390 |

Clipping affected 1, 3 and 16 updates of 128 for AR, CE and DUO respectively, not all steps. All three reached 100% validation completion. AR ranked first on validation digit accuracy after tying DUO on exact match. DUO ranked first among diffusion configurations on a **one-question** validation advantage over CE.

**Held-out generation after a single training pass.** Each cell shows exact count and digit accuracy. The two OOD splits each contain 128 questions, not the same 128.

| Objective | ID (256) | Larger operands (128) | New wording (128) | ID distinct outputs | ID complete |
|:---|:---|:---|:---|---:|---:|
| AR | 1 · 16.4% | 0 · 10.6% | 0 · 9.9% | 8 | 100% |
| CE | 1 · 12.1% | 0 · 6.2% | 0 · 6.0% | 52 | 100% |
| DUO | 1 · 11.7% | 0 · 9.4% | 0 · 0.0% | 11 | 99.6% |

Each ID score is 0.39% (approximate 95% Wilson interval 0.07–2.18%); each OOD zero has an upper bound of 2.91%. These are descriptive, question-level intervals conditional on one fit and one decoding stream, not uncertainty over seeds, LR selection or different curricula. The splits are balanced by design. Do not pool arms as independent trials. The OOD wording task also stresses formatting: only 65.6%, 37.5% and 0% complete respectively, versus 96.9%, 58.6% and 99.2% for larger operands.

**What the falling losses conceal.** AR and DUO both got only `43-32=11` right, producing `11` on 96 and 63 ID questions respectively. CE got only `364/28=13` right; its most frequent output was `1133` (41/256). The most frequent DUO output was `1117` (73/256). Digit 1 accounts for 16.1% of ID reference digits versus 81.2% AR, 45.7% CE and 74.4% DUO generated digits. All three emitted EOS in every ID response.

As a post-hoc check, rotate the reference answers within each of the eight grades by every nonzero offset (31 rotations, no self-pair). This breaks the specific operand–answer correspondence but preserves grade and answer frequencies. Mean rotated digit accuracy was 16.9%, 11.5% and 11.9%, respectively, within 0.6 percentage points of the true pairing. Rotated mean exact counts were 1.00, 0.26 and 1.00. These are comparisons to a null, not additional independent tests. There is no convincing evidence of arithmetic transfer. Low seen-panel accuracy after one exposure also argues against attributing the failure solely to overfitting or a distribution shift.

## 5. Decision and timing

**Do not scale yet.** Keep AR 0.0004 as the provisional causal control and original DUO 0.0008 as the provisional fixed-four comparator under the predeclared rule. Neither is a reliable generalization baseline. Keep CE 0.0004 as a useful optimization check, given the eight-question result. The comparison does not justify an architecture change, another loss, or tuning adaptive thresholds.

The proposed short no-carry check has now [completed](#7-repetition-versus-diversity). It varied repetition at fixed budget rather than extending the mixed run. Freeze a new test panel before any confirmatory evaluation.

| Selected fit | Aligned tokens/s | Peak allocated MiB | Estimated minutes per 1M aligned tokens |
|:---|---:|---:|---:|
| AR | 6,073 | 448 | 2.74 |
| CE | 2,459 | 1,075 | 6.78 |
| DUO | 2,547 | 988 | 6.54 |

Measured on Windows 11, RTX 3050 Laptop (4,096 MiB), Python 3.12.10, PyTorch 2.9.1+cu128, CUDA runtime 12.8, BF16. The screen consumed 589,824 aligned tokens **across nine fits**, 205.4 seconds of synchronized training steps. Timings exclude seed reset, validation, generation, checkpoint I/O and startup. Memory is PyTorch peak allocation during the fit including milestone evaluation, not total device memory. These are projections for the same short, 24-slot aligned rows including prompt and padding; not directly comparable to long-context pretraining. A million slots on this dataset would be about 10.2 passes, not a million supervised answer tokens. No such run has started.

## 6. Reproduction

Use the repository's isolated environment and deterministic CUDA settings in the [README](../README.md). Run from the repository root. Historical inputs: `runs/pilot-1m/sft/tokens-1000000.pt`, `runs/arithmetic/data/single/tokenizer.json` and the [token-value experiment](token_value.md) fold `runs/token-value/120`, including its seed-211 CE checkpoint, calibration, data and metrics. The first two commands fit models; the last two are read-only on model weights.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
python -m experiments.corruption --root runs/baseline-replica
python -m experiments.baseline --root runs/baseline-replica
python -m experiments.corruption --root runs/baseline-replica --replay
python -m scripts.baseline_report --root runs/baseline-replica
```

Use a fresh destination for a new experiment. For the recorded results, omit `--root` from the last two commands only. The report checks dataset digests, row pairing, budget accounting, aggregate metrics and validation selection. Under `runs/baseline/`: `corruption/post_commit.json` contains all trajectories; `memorize/` contains the small fit and checks; `graded/` contains generated splits and hashes; `sweep/<family>-<rate>/` contains curves, `step64.pt` and winners' `step128.pt` plus held-out predictions. `summary.json` and `curves.svg` are derived results. The earlier experiment directories are read only.

## 7. Repetition versus diversity

**Development check, 2026-12-30.** Does the model fail because it sees each question only once? With DUO at the same 128-update cap, repeating 64 questions 64 times each still produced at most **3/64** exact answers on those very questions. Neither exposure count established a trainable arithmetic baseline under these settings. This differs from the eight-question CE success in objective, difficulty, initialization, learning rate, batch size and exposure count; it cannot isolate an effect of DUO versus CE.

### Controls

The [paired experiment](../experiments/repetition.py) used the previous validation selection, not a new sweep. All four fresh fixed-four MiniBasil fits used 14,896,768 parameters, original DUO at 0.0008, the same optimizer, clipping, tokenizer, BF16 and decoder as the graded screen. Two initialization and order seeds (42, 43), with the same per-step corruption and evaluation streams across fits. No test-set scoring.

Of 1,000 unordered no-carry two-digit addition pairs, 786 remained after excluding earlier pilot, graded and no-carry curriculum validation/test/OOD IDs, including swaps. Group by sum, shuffle reproducibly (seed 1230), then take 64 groups of eight distinct problems each. Within a group the entire reply block is identical. The 64-example condition uses the first problem in each group instead of all eight. The two schedules therefore match **all 4,096 target blocks in order** within each seed. Every 16 updates cover all 512 slots. An evaluation panel of 64 seen questions is common to both conditions; the 512 arm's reported seen EM is not over all 512 questions.

Both train on the same 42 sums. The 128 validation problems are unseen pairs with 37 of those sums; this measures interpolation only. Grouping excludes rare sums and favors high digits, so this is not a representative no-carry benchmark. No previous model weights were reused. All validation references have exactly two digits. An always-88 predictor (smallest of five tied training modes) gets 1/128.

### Learning curves and generation

Entries are **shared training hits / validation hits** out of 64 / 128. Each fit used 98,304 aligned tokens at its last point. No checkpoint chosen by these results.

| Seed | Unique | 12,288 | 24,576 | 49,152 | 98,304 | Final val loss | Val digit / rotated | Most common validation output |
|---:|---:|:---|:---|:---|:---|---:|:---|:---|
| 42 | 64 | 0 / 0 | 0 / 0 | 3 / 1 | 1 / 1 | 1.024 | 14.0 / 13.5% | 999 (26/128) |
| 42 | 512 | 0 / 0 | 0 / 0 | 3 / 4 | 3 / 1 | 1.025 | 17.5 / 17.5% | 88 (127/128) |
| 43 | 64 | 0 / 0 | 0 / 0 | 0 / 0 | 3 / 4 | 1.029 | 18.0 / 17.8% | 99 (127/128) |
| 43 | 512 | 0 / 0 | 0 / 0 | 0 / 0 | 3 / 4 | 1.020 | 16.8 / 17.9% | 99 (119/128) |

The 512-minus-64 validation EM difference was **0.00 pp** (paired question bootstrap 95% interval −1.17 to +1.17 pp). Shared training difference +1.56 pp (−2.34 to +5.47). The [analysis](../scripts/repetition_report.py) averages the two paired seed differences within each question and then resamples questions 10,000 times. Intervals are conditional on these two seeds, this split and coverage of sums; they do not establish equivalence. Seed 42 got different individual questions right. Seed 43 got the same four sums of 99 right in both conditions. Correctly paired digit scores remain close to rotating the labels by all 127 nonzero offsets.

### Known corruption versus generation

Read-only, post-hoc [single-pass probes](../evaluation/arithmetic.py) on the same validation questions. At time 0.5 the model saw a mixture of retained and corrupted tokens; count digit positions by whether they actually changed. At time 1 the whole reply is sampled independently and uniformly as in the first generation pass. Neither probe has a previous latent. Rotate prompts within each batch of 32 while holding noise fixed to test how often the two digit argmaxes depend on the operands. Gold positions are used for scoring only. These raw slot counts are different from string-level digit accuracy above, which penalizes length errors.

| Seed / unique | Retained hits /157 | Changed hits /99 | Uniform hits /256 | Shuffled prompt hits /256 | Argmax slots changed /256 | First → final EM hits /128 | Two-digit final outputs /128 |
|:---|---:|---:|---:|---:|---:|:---|---:|
| 42 / 64 | 23 | 18 | 46 | 49 | 44 | 3 → 1 | 47 |
| 42 / 512 | 22 | 23 | 45 | 45 | 0 | 1 → 1 | 127 |
| 43 / 64 | 22 | 24 | 46 | 46 | 0 | 4 → 4 | 127 |
| 43 / 512 | 23 | 23 | 47 | 46 | 3 | 4 → 4 | 128 |

There is no strong retained-digit copying signal in this draw. For two fits **not one digit argmax changed** under the prompt rotation. Seed 42 / 64 was more sensitive but did no better with the right prompts, and 80/128 final answers had three digits. For example, `27+52` (79) produced `999`, `88`, `99` and `99` respectively. This is not simply a late decoding failure: most first-pass predictions already resemble frequent answers. In the new distribution it is 8 and 9, not the earlier 1, that dominate.

**Cost and next decision.** Four short fits used 393,216 aligned tokens and 141.6 seconds of timed training (2,302–3,099 tokens/s; peak process allocation 987–1,337 MiB). The original estimate was 154 seconds, excluding evaluation and I/O. At this speed one million aligned slots would take about 5.4–7.2 minutes per fit, not a recommendation to run it. No longer or adaptive run was launched. Before increasing the budget, isolate the training objective on identical small fixed questions: compare standard CE and DUO from identical initial weights at a common LR and exposure count. A useful fixed-depth baseline requires genuine held-out performance beyond frequency controls, not just improvement in loss.

### Reproduce

The [protocol](research_plan.md) and original split files under `runs/pilot-1m/data`, `runs/arithmetic/data/no_carry` and `runs/baseline/graded` are required, as are the original tokenizer and validation selection. For the existing outputs, omit `--root` from only the last two commands. The default output is `runs/repetition/`, with a final `step128.pt` per fit, exact schedules, panels, learning curves, `summary.json`, `noise.json` and `paired.json`.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
python -m experiments.repetition --root runs/repetition-replica
python -m experiments.repetition --root runs/repetition-replica --inspect
python -m scripts.repetition_report --root runs/repetition-replica
```
