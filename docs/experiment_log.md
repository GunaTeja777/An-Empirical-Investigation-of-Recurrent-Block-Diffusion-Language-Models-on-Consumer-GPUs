# Experiment log

## 2026-12-29 • Reference audit
Started from an empty repository. Windows 11 build 26300, system Python 3.14.6 and CPU-only torch 2.13.0. NVIDIA driver 595.79 reports 4096 MiB and CUDA ceiling 13.2. Inspected arXiv:2612.37545v1 and Rhine-AI-Lab/basil at `4df164f4ad5c331e0c702e3b9184942864496357`, including the pure PyTorch reference in `src/rl/duo_loss.py`. [Reference notes](reference.md). No pretrained weights used. Defined success criteria before held-out testing.

## Implementation verification

- An early CPU suite passed the reference loss and gradient comparison and mask/leakage tests. A CPU debug run traversed all three stages, calibration and reporting. On three validation prompts, no answers were correct. Repeated probes made estimated work **49.9% higher** than fixed-four in that preliminary run; it preceded the final initialization/seed settings.
- Created an isolated CPython 3.12.10 environment with torch 2.9.1+cu128, capability 8.6 and working CUDA/BF16. Torch reported 4,294,508,544 bytes. First CUDA suite exposed a checkpoint recomputation mismatch: the no-grad teacher's autocast cache polluted the graded pass. Disabled cast caching in that pass and the managed AMP context. Used a new local pytest temp directory after Windows denied use of shared temp paths. Switched from warn-only to strict deterministic algorithms and set cuBLAS workspace configuration before CUDA initialization.
- **Final suite: 26 passed, no skips**, including both CPU and GPU, all four physical model families, upstream DUO fallback value/gradient comparisons, shape, masks, no target/future leakage with nonzero weights, self-conditioning, shared recurrent execution, auxiliary supervision, data and BPE, checkpoint replay, policy decisions, compute accounting, paired statistics and scripted-reward optional update paths. Ruff check passed. No Triton kernel test or external benchmark was run.

## Final CUDA smoke • debug

Command: `python -m scripts.smoke --device cuda --out runs/debug-final`. Seed 42; generator 17, 180 train rows and 18 per held-out split. BF16, two rows × two microbatches, auxiliary coefficient 0.2. These are optimizer plumbing checks, not converged losses.

| Stage | Steps | Aligned tokens | Last train loss | Validation loss | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Pretraining | 3 | 560 | 7.6571 | 8.1931 | 141.2 |
| Reasoning SFT | 2 | 344 | 7.5391 | 7.8883 | 158.6 |
| Short solutions | 2 | 448 | 7.9745 | 8.7871 | 187.5 |

Total timed training 0.00171 GPU-hours. On three validation prompts, trace mode, 16-token cap and two commits per pass, the fast grid selected stability ≥0.5. Mean two visits instead of four, but 16 coda/head reads instead of eight per question. Estimated 336.4 vs 329.5 MFLOP/question (**2.1% more**), latency 528.4 vs 506.3 ms (**4.4% slower**), 0/3 complete or correct in both. Additional coda projections more than erased the small layer savings (88 vs 96). No claim about generalization.

## Full-size profile and validation • seed 42

Commands from the root with `CUBLAS_WORKSPACE_CONFIG=:4096:8`:

```text
python -m scripts.profile --device cuda --out runs/verified
python -m scripts.validate_checkpoint --checkpoint runs/verified/fit/last.pt --data runs/verified/data --out runs/verified/validation
```

- Theoretical and instantiated size **14,896,768**. BF16 autocast, AdamW, batch 2, accumulation 4, checkpointed blocks. Data seed 17, 512 train and 18 per held-out split, manifest SHA-256 `c645be995ed26ac372d3a03b6452bbd9d3c1beb5ceff89582692c9a0b02699ae`. No SFT for this profile.
- 4,400 aligned tokens in 13 updates, 22.054 timed seconds (0.006126 GPU-hours), 2.035×10¹² estimated training operations. Final train loss 5.0763; validation loss 6.7369. Overall 199.5 tokens/s, warm 218.9 tokens/s (last 11 updates). Peak allocated tensors 335.15 MiB. Separate random-init stress step: two 256-token rows, four loops, loss 7.1623, peak 482.05 MiB. No OOM. This is not a maximum batch-size search.
- An earlier seed-stream implementation measured 256.5 warm tokens/s, 346.8 MiB stress peak and a 108 h projection. The final implementation separates seed and stage streams. Use the final **126.9 h per 100M tokens** projection, not the faster preliminary run. Short sequences, thermal state, power limits, checkpoint I/O, calibration and generation can change elapsed time substantially. No 100M-token job was launched.
- Checkpoint SHA-256 `805ba6e536b45a0540baaae15b5e73d787c183a3159a9a8428c0e79639650dfe`. Three direct-answer validation prompts, fast calibration on the same prompts, 16-token budget, two commits/pass. [All fixed depths and adaptive table](../README.md#measurements-on-this-laptop). The entropy rule exited at one on every pass. Fixed-four and adaptive both emitted only padding (0/3 complete, 0 correct/min). **Not a successful reasoning result.** The 49.6% estimated work and 49.0% latency reduction merely reflect near-fixed-one computation at the accuracy floor. There were 2,097,408 estimated extra score operations/question over fixed-one. Typical outputs and all timings remain in the ignored run directory.
- The observed padding collapse is consistent with a very short run on frequently aligned examples, not proof of a specific cause. Next diagnostic: track padding/EOS frequency and per-category validation performance as the fixed-depth model learns. Do not select on the test split.

## Status before the 1M pilot

No long training, multi-seed final comparison, OOD/test generation, GSM8K download, or genuine reward-driven fine-tuning was performed. The larger experiment requires an explicit training-budget decision. Optional objective code was exercised with controlled test rewards only. There is no unresolved GPU execution blocker.

## 2026-12-29 • Authorized 1M-token pilot

- **Before training:** replayed the 13-update model and inspected logits, PAD/EOS/FINAL frequencies, scoring masks and EOS commit ordering. PAD was the top prediction for all 120 open positions observed across passes. Enabled `ignore_pad` for this pilot only, retaining full-block corruption and EOS supervision. A separate 15M model memorized 2+3 and 3+4 at step 125, six of six free decodes correct. The complete suite passed (29 tests), including CUDA and upstream parity.
- **Training:** started fresh, seed 42. Exactly 600,000 pretraining and 400,000 aligned SFT tokens. Ten checkpoint hashes verified; 90 sample generations recorded. Peak allocated GPU tensors 1,415.02 MiB, 3,124 aligned tokens/s. Validation loss 2.682 → 1.572 in pretraining and 1.820 → 1.789 in SFT. At the last checkpoint all nine numeric responses terminated, none correct.
- **Evaluation:** validation-only selection picked entropy confidence ≥0.4 at loop 1. Verified the same 45 held-out questions against the manifest for all five modes. Every mode scored 0/45 with no PAD. Adaptive was identical to fixed-one on 45/45 outputs. Estimated work fell 49.73% and observed latency 11.71% versus fixed-four, but the baseline accuracy floor prevents a preservation claim. No additional experiments launched.
- [Complete results, hashes, artifact locations and reproduction commands](pilot_results.md). This pilot supersedes the earlier smoke-only status, not the separate confirmatory protocol.

## 2026-12-29 • Single-digit learning diagnostic

- Rechecked the pilot checkpoint hash, 20,000 training rows and 156 eligible validation prompts. No single-digit addition appeared in the pilot training set. At fully random start, 283/644 digit argmaxes were 1 vs 78/644 true ones. Swapping prompts preserved 510/644 digit argmaxes. See [audit and measurements](arithmetic.md).
- Generated and verified 5,655 examples in eight levels, preserving the tokenizer and holding reversals together. Only trained on the 35 single-digit training pairs. Five 200-step controls, each 76,800 aligned tokens; final validation and held-out exact match 0/10 in every arm. MiniBasil peaked at 599 MiB allocated. All final test generations terminated with EOS. CE can recover retained digits without reliably reconstructing changed digits.
- Categorical and frozen-feature numerical readouts solved 10/10 held-out, including on random features. This positive control is not native generation; the 90% gate remains closed. No harder training, adaptive search or increase to the pilot budget. Recommended but not run: a paired 2 × 100-step numerical auxiliary loss screen. All 31 tests, lint and formatting checks passed.

## 2026-12-29 • Paired numerical supervision

Executed the [76,800-token diagnostic](numerical.md) with optimization seeds 211/431. Four fits × 19,200 aligned tokens; identical 1M initialization and paired sampling, corruption, head initialization and optimizer. Each control trained a detached 769-parameter probe; the joint arm allowed the same loss to reach the backbone. Matched first-step losses verified. 33 tests passed, including plain-CE control equivalence, label invariance, CUDA and DUO reference parity.

On the same ten questions, native EM 0/10 → 1/10 for both seeds. Only 5+5 was correct in each joint fit; constant 10 matched that score. Scalar MAE fell 3.968 → 0.841 and 2.603 → 1.089. After changing one operand, joint generation changed by the correct signed unit only 1/20 and 0/20 times. No evidence of reliable native transfer. All 400 steps clipped; mean embedding-gradient cosines near zero. Head, backbone, prior results and run-level diagnostics stored separately from source. The 1M checkpoint digest is unchanged. No two-digit or adaptive run.

## 2026-12-29 • Native token-value diagnostic

[Full protocol and results](token_value.md). Added an experimental first-pass ordered score over canonical decimal + EOS paths; no readout parameters or decoder changes. Training-only calibration set auxiliary weights 0.633/0.690 and common clipping thresholds 18.64/18.87 by fold. Matched draws, 20 repetitions per sum, 76 updates per fit; 72,960 aligned tokens total over eight runs. Pairing was checked by matching stored schedule digests and per-sum counts. 37 tests passed, including CUDA, DUO parity and native first-pass equivalence.

20 distinct held-out pairs across two new partitions and two training seeds: CE 2/40, token variant 1/40; paired difference −2.5 pp (conditional question-bootstrap 95% interval −7.5 to 0). Constant 10 scored 3/20. Neither neural arm responded with the correct signed change to any of 80 edits. All 608 norms exceeded the old cutoff; 21 exceeded the calibrated cutoffs. No evidence of useful transfer. Existing larger datasets reviewed only; no budget expansion or adaptive experiment.

## 2026-12-29 • Fixed-depth baseline recovery

[Diagnostic, sweep, learning curves and timing](baseline.md). Replayed all four native passes for 60 trajectories across three historical/diagnostic arms. Full-corruption CE had 2/10, 2/10, 1/10, 2/10 test hits by pass; one correct answer was lost and another gained. The stock fixed-four decoder verified 24/24 generations on eight memorized questions at 28,800 aligned training tokens. No new auxiliary loss was added.

Generated 4,736 verified problems over eight grades. Matched nine short fits across three LRs and three objectives; restored the three validation-selected configurations for a total of one pass each. The 589,824 aggregate aligned tokens took 205.4 seconds of training steps. AR 0.0004, denoising CE 0.0004 and DUO 0.0008 each got 1/256 ID and 0/128 on each OOD split. Digit accuracy differed by less than one point from rotating labels within grade. Selection is exploratory, not evidence of reasoning or a basis for adaptive testing. Longer training not launched.

## 2026-12-30 • Matched no-carry repetition check

[Results, controls and diagnostics](baseline.md#7-repetition-versus-diversity). Original fixed-four DUO, LR 0.0008, seeds 42 and 43. With identical target tokens at every training slot, compared 64 questions repeated 64 times with 512 repeated eight times. Each fit stayed within the previous 128-update cap. Total 393,216 aligned tokens, 141.6 seconds of synchronized training (154 estimated). No additional objective, inference change, adaptive run or test scoring.

At the end, the shared panel had only 1–3 hits out of 64. Validation: 1/128 for both seed-42 fits, 4/128 for both seed-43 fits. Paired 512-minus-64 difference 0.00 pp (conditional 95% bootstrap interval −1.17 to +1.17). Rotating prompts changed zero of 256 first-pass digit choices in two fits, and never substantially reduced accuracy. The dominant answers shifted from 1-heavy strings on mixed data to 88/99 here. Neither repetition nor higher diversity at this budget established operand-based generation. The full suite passed (44 tests). No larger run recommended.

## 2026-12-30 • Matched objective check and TinyStories

[Configuration, measurements, interpretation and reproduction](stories.md). Four matched 75-update fits used 115,200 aligned tokens total; initial parameter hashes matched within seeds. CE 24/24 and 22/24, DUO 0/24 twice (always 1). The archived seed-321 CE checkpoint was reproduced exactly. No change to the model or loss definitions.

Trained three fresh, single-pass story controls on 1,024 independent 96-token windows. 294,912 input slots total; 110.5 seconds of synchronized training steps. Final native held-out losses AR 4.952, CE 3.769, DUO 6.380, not directly comparable. The 5,632-position replay showed very little gain from correct prefixes for diffusion: 0.0143 nat/token CE, 0.0002 DUO vs 0.3790 AR. CE mostly recovered retained tokens; DUO generated punctuation; AR still repeated phrases. No qualified model, adaptive tuning, reserved assessment scoring, or longer training. All 50 tests passed.

## 2026-12-30 • TinyStories optimization and DUO pipeline audit

[Full results and commands](story_sweep.md). Completed six 128-step fits, identical initial weights and per-step corruption counts. 589,824 input slots, 277.6 seconds of timed training. Both 0.0004 controls reproduced their previous weights. The audit matched pinned Basil's independent sampling, schedule, mask, weighted scalar, gradients and 16 greedy confidence passes across two saved models. Upstream stratifies block times by default; this sweep retained the earlier independent draws to isolate LR.

Mean changed-token recovery by validation selected CE 0.0001 (6.55%) and DUO 0.0008 (6.78%; tie broken by full-noise NLL). The training-frequency mode scored 6.78%. Neither selected model beat the smoothed unigram's 6.082 nats/token from uniform starts. CE never clipped; DUO clipped four times across 384 updates. No longer training, reserved assessment or adaptive testing. All 55 tests passed.

## 2026-12-30 • Basil timestep sampler and 1M TinyStories runs

[Full report, paired intervals, generation samples and reproduction](story_pilot.md). Native sampler matched the pinned upstream CPU/CUDA streams and uneven accumulated gradients passed. No objective or architecture change. At 98,304 matched slots the stratified estimator reduced conditional gradient variance by 0.66% (CE) and 60.71% (DUO), but recovery fell 0.30 and 2.58 percentage points. DUO overfit reached 24/24 native generations at 300 updates on eight fixed questions.

Both stratified arms completed exactly 1M input slots each with saved optimizer state at 100K, 250K, 500K and 1M. 648.79 seconds combined timed training, peak allocations 1,073/1,334 MiB. Neither plateaued. At 1M CE/DUO macro changed-token recovery was 14.53/10.49% versus 6.78% mode. All 704 fully random validation blocks were replayed at each checkpoint. Final 1M token agreement fell from first-pass 9.32/6.59% to 6.37/5.58% after confidence commits, 0/704 exact blocks each. Samples remained incoherent. Both failed the development gate. Stopped without further training, adaptive tuning or reserved assessment. 67 tests passed, including all prior 55. Ruff checks and formatting passed.

## 2026-12-30 • Frozen-checkpoint decoding study

[Full report, interpretation and commands](story_decoding.md). Reproduced the four archived passes on both 1M models. Compared seven inference strategies, a fixed-order oracle, single-step repairs and eight combinations of token, time and feedback inputs on 704 paired validation blocks. CE accuracy fell 9.32→6.37%, DUO 6.59→5.58%. CE's later commitments were strongly overconfident. Factual writes hurt both models; scheduled time conditioning also hurt CE. Corrected-history selection accuracy was 15.34/10.42%, not a generation result. Single-pass decoding used 75% less estimated work but increased repetition. Neither revision nor randomizing order solved the problem. All 81 tests passed, including the previous 67. No training, test scoring or adaptive evaluation.

## 2026-12-30 • TinyStories 1.5M continuation

[Full report and commands](story_continuation.md). Resumed both model and AdamW states at step 1,305; saved 1.25M and 1.5M checkpoints at steps 1,631 and 1,957. Added 500,000 fresh input slots per objective with 5,210 distinct stories. Combined synchronized training time 354.22 s. Matched 2/4/8-write evaluation at all three budgets. Recovery improved by 4.56 pp CE and 4.34 pp DUO, but both 95% intervals for final native accuracy change included zero. DUO's decoding loss widened by 1.46 pp [0.62, 2.31]. CE remained overconfident in later passes. No 5M extension or adaptive evaluation. All 87 tests passed; verified parent and child digests and finite optimizer moments.

## 2026-12-30 • Frozen 1.5M conditioning and loop-depth diagnostics

[Results and commands](story_noise.md). Calibrated only on 48 separate validation windows. Both models selected full noise for two/four writes. On 704 paired scoring blocks, full noise at two writes improved final accuracy from 6.98 to 8.03% CE and 6.32 to 6.73% DUO. Calibration error fell but context NLL advantage and bigram diversity also fell. No arm answered both sides of any of 128 fact pairs, including the second prompt format. The second loop improved first proposals; the fourth loop did not clearly improve final accuracy. All 97 tests passed. Checkpoint hashes unchanged. No training, reserved assessment or adaptive inference.

## 2026-12-30 • Three-way CE commitment alignment, 1.5M to 2M

[Protocol, results, commands and limitations](story_alignment.md). Each branch resumed the same CE weights and AdamW state, consumed 500K slots from 5,210 new windows and saved two snapshots. The observations and generated proposals had matching position/word hashes. Three matched decoding draws at each snapshot. Final native accuracy: original 7.40%, observed 7.66%, generated 8.17%. Less error propagation and better calibration, but greater repetition; all correct fact answers were “park”. The batch-one adaptive diagnostic saved 22.6% estimated work and 18.1% time vs four loops, but was slower and costlier than fixed two. Training updates totaled 526.34 seconds. All 103 tests passed. Verified both original 1.5M checkpoint hashes and all six new checkpoints. No 5M run or reserved assessment.

## 2026-12-30 • Bounded 2M → 5M TinyStories CE continuations

[Report and reproducibility](story_scale.md). Both branches resumed from step 2,609 with their AdamW states, passed the 4M continuation gate on native accuracy, and stopped at 5M (step 6,521). 24 checkpoints, 6M total additional slots, 39.2 timed training minutes on the RTX 3050 Laptop. Generated vs original CE at 5M: 10.18% vs 9.996% final token accuracy, +0.18 pp [−0.36, +0.73]. Paired fact successes 3 vs 0 of 384, no coherent sample in the masked 72-excerpt review. No 5M adaptive evaluation. Fixed two tied fixed four at 8.33% on the smaller timing panel, 33.3% less estimated work, 30.1% lower latency. Historical adaptive point dominated by fixed two. Stop this scaling recipe. Both 1.5M reference hashes and the complete new checkpoint lineage verified. All 116 tests passed.

## 2026-12-30–31 · Final DUO continuation, 1.5M → 20M

[Full report, gates, costs and reproduction](duo_final.md) · [Measurements](../runs/duo-final/summary.json) · [Audit](../runs/duo-final/audit.json). Resumed from step 1,957 with the original DUO loss, stratified sampler, native decoder and all 73 AdamW states. No CE continuation. Four-loop recovery / native: 5M 22.63% / 7.44%; 10M 26.52% / 8.55%; 15M 26.78% / 8.95%; 20M 29.43% / 9.72%. The 15M NLL gain qualified for the final interval. Hard cap reached, step 26,081. Added 1.674 timed GPU-hours, 3,070 slots/s, peak 989.2 MiB allocated. No instability. Verified 74 new checkpoints plus both prior CE endpoints. All 123 tests passed, including the 116 originals. At 20M, fixed 1/2/3/4 scored 9.21/9.80/9.81/9.72%. No both-correct pairs at any depth; no coherent excerpts in the shuffled 60-sample review. Only repetition passed the terminal screen. Closed with no new adaptive run, held-out assessment or budget extension.

## 2026-12-31 · Repository finalization and inference release

No training or new adaptive benchmark. [Manuscript](manuscript.md) and [aggregate results](results.json) consolidate the studies; [reproduction guide](reproduction.md) separates historical training commands from offline inference. The [20M inference release](release.md) contains FP32 safetensors, the exact story BPE, constructor config, checksums and comparison traces. Verified 73 tensors, two prompts × four depths, 64 native passes per device on CPU FP32 and CUDA BF16. No logit, commitment or ID differences within device. ZIP-only CPU replay also passed. The original 123 tests remain intact; 125 collected including two release tests. The nine release and final-DUO checks passed. The remaining tests were not rerun during packaging because the original suite includes training steps. The research verdict is unchanged.
