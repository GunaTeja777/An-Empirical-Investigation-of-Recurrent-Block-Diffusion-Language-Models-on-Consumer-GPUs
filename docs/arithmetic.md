# Can MiniBasil learn single-digit addition?

This diagnostic separates three questions: whether the pilot uses its input, whether the model can fit 35 training pairs, and whether it transfers to unseen operand combinations. It does not measure adaptive depth. See the [protocol](research_plan.md) and [original pilot](pilot_results.md).

## Audit of the frozen 1M model

- **Data.** Of 20,000 rows, 2,223 each were addition and subtraction and 2,222 each were the other seven categories; 9,906 had traces. Not one addition involved two single-digit operands. The answer counts for digits 0…9 were 8,174 / 13,138 / 11,007 / 10,472 / 9,857 / 9,308 / 9,047 / 8,685 / 8,632 / 8,309. The most common digit, 1, was 13.60% of 96,629 digits and led 4,625 of 20,000 answer strings (including negatives in the denominator).
- **Representation.** The pilot tokenizer has 4,096 entries; digits are ten independent IDs 22–31, not merged multi-digit tokens. Verified all 20,000 aligned SFT prefixes against the generation prompt, one FINAL and EOS, exact answer round trips, and only PAD after EOS. The pilot excludes PAD and SFT prompts from both numerator and denominator; EOS is scored. Alignment positions in valid blocks remain noisy. Clean/current and future target attention is blocked. Tests exercise these properties, leakage, EOS committed out of order, and decoder parity.
- **Objective.** The [schedule](../minibasil/diffusion/duo.py) retains a token with probability α = 1 − 0.999t plus chance replacement with the same ID, sampling t uniformly from [0.001, 1]. DUO uses the exact ratio objective, with separate gradient and pinned reference tests. At generation the initial block is fully uniform, not 0.1% retained, but conditioning still uses α(1) = 0.001. Later passes have confidence-selected commitments rather than independent training corruption. The first pass has no preceding latent, unlike most self-conditioned training examples. These are distribution differences, not by themselves proof of a bug.
- **Diagnostic CE.** Replace only the per-token DUO score by −log p(x₀ | xₜ, prompt, t), including unchanged positions. Same loss mask and denominator, noise draws, architecture, and latent feedback. CE may reward copying visible tokens; accuracy on *actually changed* digits matters more than aggregate denoising accuracy. DUO and CE loss magnitudes are not directly comparable.

### What happens before the first commit?

[Audit code](../evaluation/arithmetic.py) used 156 pilot validation prompts whose direct answers fit one block and had a same-task, same-prefix-length partner. Single forward pass, four loops, no previous latent. Gold-aligned digit positions only; changed means token ID actually differs from clean.

| Input | Changed digit hits | Retained digit hits | Top-1 is 1 | Exact |
|:---|---:|---:|---:|---:|
| t = 0.5 | 44/326 | 41/318 | 326/644 | 0/156 |
| t = 0.9 | 73/588 | 11/56 | 254/644 | 0/156 |
| Uniform start | 89/643 | 0/1 | 283/644 | 1/156 |
| Same noise, prompts rotated within groups | 83/643 | 0/1 | 284/644 | 1/156 |

At uniform start, 1 was the argmax on **43.94%** of positions despite a mean probability of **13.45%** and a true frequency of **12.11%**. Rotating prompts left 510/644 digit argmaxes unchanged. Standard two-at-a-time greedy commitment from the same random starts produced 0/156 exact, EOS on 156/156, and 465 ones among 747 emitted digits (62.25%). The emitted-digit denominator differs from the gold-position denominator. These observations support weak input dependence and amplification of a modest marginal preference by argmax. They rule out an explanation based solely on a late decoding step. They do not isolate a single causal parameter or imply that another decoder would solve addition.

## Controlled comparison

The [dataset builder](../data/curriculum.py) uses the original tokenizer verbatim. It excludes pilot task IDs from all splits. The entire single-digit domain has only 55 unordered pairs. Seed 73 reserves 35 for training, ten each for validation and test. Reversals never cross splits. Both holdouts have five answers ≥10 and five below 10, and all 19 answer values occur in training. Both prior tiny-batch tasks are training-only. This tests new combinations, **not** new digit identities or new answer classes. For each harder level the generator writes 640/80/80 rows: two-digit addition without carry, with carry (ones or tens overflow), three-digit addition, subtraction, multiplication, exact division and mixed operations. These are data only. The split key is the canonical task, not every possible subexpression.

[Five arms](../experiments/arithmetic.py) each use 200 fresh AdamW steps with 16 draws per step, paired example sampling and orientation, direct replies, seed 101. That's 76,800 aligned tokens each, **not** 76,800 distinct problems. The four MiniBasil arms use 14,896,768 parameters, fixed depth four, BF16, LR 0.0004, 90% latent feedback. Continuation initializes from the 1M weights, not its optimizer. AR uses 772,416 parameters and LR 0.001, hence is a data-matched, not capacity-matched control. Validation loss averages four fixed draws. No selection by test score or best-checkpoint search.

### Measurement definitions

- Exact match uses the existing FINAL, numeric answer and EOS grader. Digit accuracy counts positional matches divided by summed max(predicted length, gold length); malformed characters, missing and extra positions cost credit. Compare this free-generation metric separately from aligned one-pass digit recovery.
- Four-pass free generation from uniform IDs, two confidence commits per pass, no digit filtering or forced delimiters. The first test repeat uses the original batch-one decoder. Remaining repeats use an equivalent single-block batch implementation; CPU parity tested at commit widths 1/2/8. Seeds 811–813 vary diffusion randomness, **not** training seed or question identity. AR is deterministic. Training-set generation uses one orientation per pair.
- Positive controls fit scalar least-squares readouts from two categorical digit slots or two frozen four-loop pre-final-norm prompt states. No reply enters the features. Fit on both orders of training pairs only, then round, without an answer lookup or arithmetic call at prediction. All frozen-feature examples share the same initial noise seed. The readout imposes a strong linear inductive bias and skips token generation, so it cannot establish native MiniBasil accuracy.

## Measured results · 29 December 2026

All five generators failed the ≥90% advancement criterion. Final validation **and** test exact match were 0/10 on every decoding seed. No additional training launched. One seed of optimization, ten unique test questions: too small to rank close methods. Below, train EM is one free decode per training pair. Loss is the last 50 updates' mean and step-200 validation loss. Peak is allocated tensor memory, not board usage. Elapsed seconds include periodic monitoring but exclude model loading, final comparison and checkpoint I/O.

| Arm | Train EM | Loss train / val | Test EM | Test digit | Share of emitted answer digits = 1 | Peak MiB | s |
|:---|---:|---:|---:|---:|---:|---:|---:|
| AR | 31/35 | 0.365 / 1.173 | 0/10 | 25.0% | 7/15 | 100 | 27.5 |
| CE, fresh | 18/35 | 0.243 / 1.521 | 0/10 | 23.5% | 22/48 | 557 | 66.2 |
| CE, pilot | 9/35 | 0.315 / 0.607 | 0/10 | 29.5% | 26/48 | 557 | 63.8 |
| DUO, fresh | 5/35 | 0.770 / 0.977 | 0/10 | 25.0% | 27/44 | 599 | 65.9 |
| DUO, pilot | 5/35 | 0.643 / 0.604 | 0/10 | 28.0% | 30/44 | 599 | 61.9 |

Digit shares pool repeated decodes; digit accuracies average repeat-level ratios. Gold digits were 19/50 ones for training and 5/15 for test. EOS was present in 100% of test generations, but two of 30 pilot-DUO outputs failed the numeric format check. Every other arm had 100% completion. On `4+4` (8), the original decoder gave AR 10, fresh CE 11, pilot CE 10, fresh DUO 15 and pilot DUO 1. On `9+7` (16), the same order gave 15, 17, 10, 11 and 11.

**Learning curves.** Fresh CE's training loss fell from 0.629 to 0.243 over steps 100→200, while validation loss rose 0.754→1.521. AR training EM rose 4/35→31/35 over that interval without a validation hit. The highest interim validation score among all arms was just 1/10. Neither changing the objective nor reusing the pilot weights was sufficient. The AR gap is evidence for memorization outside diffusion as well.

### Known corruption versus generation

Test, pooled over three noise seeds on the same ten pairs. First three columns count correct *digit positions*. One-pass EM counts entire numeric answers with delimiters. The uniform first pass and free decoder have the same noise distribution, not necessarily identical random draws across batching implementations.

| Initialization / loss | t=.5 changed | t=.5 retained | t=.9 changed | t=.5 EM | Uniform one-pass EM | Free EM |
|:---|---:|---:|---:|---:|---:|---:|
| Fresh CE | 4/25 | 13/20 | 9/39 | 4/30 | 0/30 | 0/30 |
| Pilot CE | 6/25 | 19/20 | 11/39 | 10/30 | 0/30 | 0/30 |
| Fresh DUO | 5/25 | 7/20 | 10/39 | 0/30 | 0/30 | 0/30 |
| Pilot DUO | 8/25 | 7/20 | 10/39 | 1/30 | 0/30 | 0/30 |

Pilot CE appeared strongest at t=.5 but 19 of its 25 correct digits were already visible. All four models failed on fully random blocks before the iterative decoder could help or hurt. The main limitation is conditional prediction of unseen sums, not merely stopping, confidence ordering or the DUO estimator. No inference-only fix is supported by this sample.

### Numerical controls and decision

| Frozen features | Readout parameters incl. bias | Leave-one-pair-out on train | Validation | Test |
|:---|---:|---:|---:|---:|
| Two categorical token identities | 21 | 35/35 | 10/10 | 10/10 |
| Random MiniBasil prompt states | 769 | 35/35 | 10/10 | 10/10 |
| Pilot MiniBasil prompt states | 769 | 35/35 | 10/10 | 10/10 |

The [readout](../baselines/operand_probe.py) is deliberately easier than generation: identified slots, a numerical loss and rounding, not an unrestricted vocabulary. The categorical model learns one effect per digit per slot. The random network's initially zero adaptive gates leave digit identities accessible without contextual mixing. Both centered designs had rank 18; the pilot's rank was 63. Maximum absolute error before rounding on test was ~0.399 for the pilot and below 1e−12 for the other two. Holding out an entire pair in cross-validation removes both orders. This demonstrates that a structured learner can generalize on the split, **not** that the pilot learned arithmetic.

**Recommended next budget, not run:** zero extra broad pretraining. Use two paired 100-update arms (38,400 aligned tokens each; 76,800 total) from the same saved initialization: standard denoising CE vs CE plus a training-only scalar regression loss on clean operand states, with the original unconstrained decoder as the sole EM measure. Log changed digits and fully random generation every 25 steps. The goal is to test transfer of the numerical bias, not assume it. Use validation only for the screen. The test set here is spent: if encouraging, preregister multiple training seeds and held-pair cross-validation with fresh fits, reporting each pair only out of fold. Do not treat repeated orientations or restarts as more questions. Remain on single digits until native generation reliably reaches ≥90%; only then revisit carry tasks or adaptive depth.

## Reproduction

Use the [isolated CUDA installation](../README.md#install-and-verify), retain `runs/pilot-1m` unchanged and use a fresh output root. The original source checkpoint SHA-256 remained `455af2d2c9eacd16ca7b9b075c633a471c165710db3b820d76a07118451f2325`. Single-digit manifest SHA-256 `b35705a874c1e8f95db46806069a02d6cfd6381365330eeb715042d08471126f`. Verify the manifest locally; line endings can change serialized hashes across platforms.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
python -m pytest -q
python -m scripts.audit_arithmetic --out runs/arithmetic
python -m experiments.arithmetic --root runs/arithmetic
python -m baselines.operand_probe --root runs/arithmetic
python -m scripts.arithmetic_report --root runs/arithmetic
```

The audit writes `audit.json`, `source.json` and eight data directories. Each generated arm retains `config.json`, `history.jsonl`, `model.pt` and `metrics.json`. The reporting step rechecks 5,655 rows and matching questions and produces `summary.json` and `learning.{pdf,png}`. Numerical predictions are in `readouts.json`. The 31-test suite, including CUDA and upstream DUO parity, passed on this machine.
