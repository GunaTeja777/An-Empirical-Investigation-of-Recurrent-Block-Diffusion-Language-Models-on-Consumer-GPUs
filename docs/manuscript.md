# When is an early exit cheaper than a smaller fixed depth?

## A bounded study of recurrent block diffusion in MiniBasil

**Research manuscript · 31 December 2026 · single-device reproduction and negative results**

[Project](../README.md) · [Aggregate data](results.json) · [Decision record](research_plan.md) · [Experiment log](experiment_log.md) · [Model card](release.md)

### Abstract

A recurrent transformer can vary inference depth without storing additional core layers, but deciding when to stop can itself require substantial computation. We implemented a 14,896,768-parameter reduction of Basil 1B and examined whether confidence-based stopping improves the accuracy–compute trade-off over fixed depths. We first tested arithmetic learning, then separated denoising from native generation on TinyStories. In the final uniform-state diffusion run, increasing exposure from 1.5M to 20M input tokens improved changed-token recovery from 14.83% to 29.43% and native reference-token agreement from 6.04% to 9.72%. Neither result established reliable context-dependent generation: no fixed depth correctly completed both variants of any paired fact probe. On an earlier experimental cross-entropy checkpoint, adaptive inference reduced estimated work by 22.6% relative to four loops but required more work and time than two loops, with lower observed accuracy. The final DUO checkpoint failed the predefined criteria for adaptive evaluation. We report a working implementation and a negative result for the generation prerequisite, **not** evidence of mathematical reasoning, a validated early-exit method, or a failure of adaptive recurrence in general.

## 1. Research question and scope

[Basil 1B](https://arxiv.org/abs/2612.37545v1) combines block diffusion with recurrent computation. We asked whether a small version could save inference work by deciding, separately for each denoising pass, how often to visit the recurrent core. This question requires two comparisons. First, is there useful task performance to preserve? Second, if so, is a dynamic policy better than simply using fewer loops everywhere?

The initial criterion was at least 20% less estimated inference work with at most two percentage points (pp) of accuracy loss versus fixed four. The arithmetic pilot exposed a flaw in treating that comparison alone as sufficient: a failed task can satisfy it trivially. Before the bounded final study, we required a reliable baseline and a non-dominated operating point saving at least 20% relative to the **cheapest competitive fixed depth**, within two pp and without material quality regression. We retained the unsuccessful earlier results, rather than applying the later safeguards retrospectively. The [dated protocol](research_plan.md) distinguishes development choices from criteria fixed before each run. This was an iterative research program, not one prospectively registered trial.

## 2. Model and objectives

### 2.1 Reduction, recurrence and readout

The [source audit](reference.md) identifies the paper version, upstream files and [source revision](https://github.com/Rhine-AI-Lab/basil/tree/4df164f4ad5c331e0c702e3b9184942864496357). We trained a separate PyTorch implementation from random initialization. We did not compress a trained Basil checkpoint.

| Quantity | Basil 1B | MiniBasil |
|---|---:|---:|
| Parameters | 1,000,251,648 | 14,896,768 |
| Vocabulary; document context | 65,536; 4K then 16K | 4,096; 256 |
| Width; heads × head dimension | 2,048; 32 × 64 | 384; 6 × 64 |
| FFN; time-conditioning width | 8,192; 128 | 1,536; 64 |
| Prelude / shared core / coda | 2 / 5 / 7 | 1 / 2 / 3 |
| Diffusion block; layers at four loops | 32; 29 | 8; 12 |

The six stored MiniBasil layers use full multi-head attention with rotary positions, adaptive LayerNorm, gated residuals and GELU feed-forwards. A sinusoidal encoding of noise magnitude $\sigma=-\log\alpha$ enters a two-layer SiLU network. The token embedding and output matrices are untied. If $v$ is the prelude output, $z_0\sim\mathcal N(0,I/d)$, and $\delta=\mathrm{softplus}(g)$, a core visit is

$$z_s=C\left(e^{-\delta\odot e^r}\odot z_{s-1}+\delta\odot Wv\right).$$

The two layers in $C$ share parameters across visits. At depth $s$ we branch from the current state to the full coda $D$, modulated final norm $N_\sigma$ and output matrix:

$$p_s=\mathrm{softmax}\left(W_oN_\sigma(D(z_s))\right).$$

If inference continues, the next visit consumes $z_s$, not the branch output. This gives intermediate predictions in the model's native vocabulary without a trained auxiliary classifier. It is **not free**. For $S$ visits and $R$ readouts the transformer count per pass is $1+2S+3R$. A failed one-loop probe followed by a four-loop prediction costs 15 layers rather than 12; probing at every depth can cost 21. Projection, normalization, probabilities, confidence checks, prefix recomputation and latent feedback add work beyond layer counts. See [implementation](../minibasil/modeling/network.py), [operation estimates](../minibasil/modeling/cost.py) and [decoder counters](../minibasil/inference/decode.py).

For $V=4096,d=384,f=1536,c=64$, the count below agrees with the instantiated model and the exported weights. Recurrent visits, RoPE and confidence checks add no parameters.

| Component | Trainable scalars | Count |
|---|---|---:|
| Input and output matrices | $2Vd$ | 3,145,728 |
| Six unique transformer layers | $6[4d^2+2df+f+3d+6d(c+1)]$ | 11,531,520 |
| Noise MLP | $(258+c)c$ | 20,608 |
| Recurrent write and gates | $d^2+2d$ | 148,224 |
| Final norm and modulation | $d+2d(c+1)$ | 50,304 |
| Latent norm | $d$ | 384 |
| **Total** | | **14,896,768** |

### 2.2 Uniform corruption and original DUO training

For a clean token $x_0$ and block time $t$, let $\alpha=.001+.999(1-t)$, $\dot\alpha=-.999$. Retain the token with probability $\alpha$; otherwise sample uniformly over **all** vocabulary entries. Thus a match has probability $\alpha+(1-\alpha)/V$. The final runs use Basil's stratified sampler: for $N$ row-blocks in a microbatch, randomly permute $(i+u_i)/N$ with independent uniform jitters $u_i$, then scale to $[.001,1)$. Generate separate strata per microbatch, not per accumulated optimizer step. Sampling changes dependence between times, not the marginal weighting.

Training concatenates clean and noisy streams with reset positions. Clean queries see clean blocks up to their own; noisy queries see their noisy block and only **strictly earlier** clean blocks. A detached first pass supplies pre-final-norm coda states through a gain-only latent norm to noisy embeddings with 90% row retention. No clean target is given to the native generator. At inference latent feedback comes from the previous pass within the live block, resetting at each new block.

Following the uniform-state objective in [The Diffusion Duality](https://arxiv.org/abs/2506.10892) as implemented in Basil, define $a_j=1-\alpha+V\alpha\,\mathbf1[j=x_0]$, $b_j=1-\alpha+V\alpha p_j$, $r_j=a_j/a_{x_t}$, $s_j=b_j/b_{x_t}$. The exact tokenwise negative DUO ELBO used here is

$$\mathcal L_{\mathrm{DUO}}=-\frac{\dot\alpha}{V\alpha}\sum_j\big[s_j-r_j+r_j\log(r_j/s_j)\big].$$

We evaluate the bracket as $r_j[\mathrm{expm1}(u)-u]$ for $u=\log s_j-\log r_j$ in FP32, neutralize unscored positions before division, and average over scored tokens. [Parity tests](../tests/test_model.py) and [sampler checks](../tests/test_timestep_sampler.py) cover the pinned PyTorch oracle, gradients, masking and uneven accumulation. This is not validation against a production FP8 or fused kernel.

Denoising CE instead minimizes $-\log p_\theta(x_0\mid x_t,\mathrm{prefix},t)$, including retained scored positions. The autoregressive (AR) control uses shifted next-token CE. These losses are not on a common scale. A low denoising loss can coexist with poor generation if the model mostly learns to preserve visible tokens. **Neither numerical diagnostic nor generated-commitment CE is the original Basil objective.**

### 2.3 Implementation scope

The upstream recipe used a much larger corpus and model, matrix Muon with AdamW, scheduling, EMA and specialized training and serving infrastructure. We used single-device AdamW, dense attention, no KV cache, no EMA and no distributed or FP8 kernels. The general trainer supports uniform depth sampling and stage-specific supervision. The principal TinyStories runs instead trained at fixed four loops with the same depth on detached and graded passes. Shallow inference is a truncation diagnostic, not a separately trained small model. Optional GDSD and temporal distillation paths were implemented and tested on controlled inputs, **not** validated as learning or acceleration methods. The [differences](reference.md#scope-differences) preclude a claim of reproducing original benchmark performance.

## 3. Design and measurements

**Arithmetic.** The [generator](../data/synthetic.py) cross-checks exact integer and rational arithmetic, equations, sequences, compositions and word problems with Python and SymPy. It supports direct answers and short verified traces, with canonical problem IDs, commutative-pair deduplication and held-out ranges, wording and compositions. A training-only byte BPE isolates digits and math symbols. The curriculum moves from single-digit addition to two-digit addition with and without carry, three-digit addition and other operations. The 35/10/10 single-digit split is over the 55 unordered pairs including zero. Reversing operands does not create a new held-out combination. Later graded data use 4,096 train, 128 validation, 256 ID and two 128-example OOD panels. The graded OOD scores below cover larger operands and different wording, not every supported split. No GSM8K result is claimed.

**TinyStories.** We used [Eldan and Li's synthetic stories](https://arxiv.org/abs/2305.07759) at a [pinned dataset revision](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64). A separate 4,096-token byte BPE was fitted on 1,600 training documents. A 96-token window was sampled per qualifying story, without invented EOS at truncation. The later streams exclude earlier documents and exact overlaps of 32 tokens with training windows and 16 with held-out windows. This does not rule out semantic overlap. The [final extension](../data/duo_final.py) used a verified 304 MiB prefix. From 1.5M through 5M, DUO saw the same additional windows as the CE series, not CE-generated labels. Subsequent data were fresh. Each 250K interval contains 2,605 windows, one shorter than 96, and 229,160 scored targets after unscored eight-token prefixes. Input slots, target count and FLOPs are different exposure measures.

**Generation.** Initialize eight uniform IDs. At each pass use the fraction of positions still open as $t$, then commit the two most confident open argmax predictions, leaving other random IDs unchanged. Complete the block before truncating at the first EOS. We distinguish:

- **Changed-token recovery:** pool positions whose sampled token differs from truth within each of five conditions (0.10, 0.25, 0.50, 0.75 and uniform start), then macro-average. This is not full generation.
- **Native accuracy:** exact agreement with the next eight reference positions given a clean prefix, counting missing positions after EOS as misses. For the final study, 64 development stories × 11 prefixes × 8 positions × 3 matched random streams = 16,896 slots. A separate confirmation panel uses 64 disjoint stories and one draw. This panel informed stopping; it is not a sealed test.
- **Predictive NLL and calibration:** probabilities just before each position's first write. Report mean negative log probability of the reference token in nats, and top-1 expected calibration error (ECE) from 20 bins. This is **not** joint sequence likelihood or AR perplexity. Repair gain measures the effect of correcting prior writes on a separate probe; labels never enter factual generation.
- **Fact use:** 32 deterministic pairs each for color recall, entity–place binding, state updates and word copying. Each 32-token prompt has a single correct next token. Change the relevant fact, hold noise fixed and require both answers to change correctly. Also report unrestricted single hits and true-vs-foil preference with half credit for ties. A fixed preference scores 50% on the balanced comparison.
- **Free text:** up to 24 generated tokens after a 32-token prefix. Average repeated-trigram and distinct-bigram fractions over 192 responses per milestone. For qualitative review shuffle the first four prompts × three draws per milestone with checkpoint labels hidden. Require two connected grammatical clauses grounded in the prompt. This was an assistant review, not an independent human study.

We report paired 95% intervals from 10,000 bootstrap draws over whole stories or pairs within task, preserving matched noise and averaging repeated draws within the unit. They quantify finite-panel uncertainty, not independent training variability. Earlier studies use their own denominators, detailed in the linked reports. The reserved TinyStories assessment partition was not scored.

## 4. Results

### 4.1 Arithmetic: memorization did not transfer

The [initial pilot](pilot_results.md) used 600K aligned pretraining slots and 400K reply-only SFT slots. In a preceding small corpus, alignment PAD represented 14.04% of pretraining targets. The pilot excluded PAD from both loss numerator and denominator while retaining alignment corruption, answer markers and EOS. It also changed data, duration and batching, so masking alone cannot be credited. No returned PAD occurred on nine monitored prompts at any of ten milestones. All five inference modes nevertheless scored **0/45** exact on the common test panel. A validation-selected entropy threshold always exited at one loop; it saved 49.7% estimated work and 11.7% time versus four without producing a correct answer.

A [distribution audit](arithmetic.md) found no two-single-digit addition problem among the original 20,000 training rows. Digit 1 represented 13.60% of answer digits. On a separate uniform-start diagnostic its mean probability was 13.45% but it won 43.94% of digit-position argmaxes; rotating prompts left 510/644 predictions unchanged. It constituted 62.25% of emitted answer digits after decoding. These denominators differ. Weak conditional information and greedy amplification are consistent with the observations; a single causal explanation is not identified.

On the single-digit curriculum, AR, fresh CE, continued CE, fresh DUO and continued DUO respectively solved 31, 18, 9, 5 and 5 of 35 training combinations. Each solved **0/10** unseen combinations, missing the 90% diagnostic target. A scalar readout with known operand positions and rounding could succeed even on frozen random features. This was a positive control for the split, not evidence that the native generator could add.

#### Numerical diagnostics (retired)

1. **[Prompt-only regression](numerical.md).** Both arms added the same 769-parameter linear head on two normalized 384-dimensional operand states. A separate forward saw only the question. Targets were standardized using the training mean and standard deviation. The control detached the probe's backbone input; the treatment allowed its $0.25\times$ normalized MSE gradient into the backbone alongside CE. Paired seeds 211 and 431 consumed 38,400 aligned slots per arm in total. Scalar test MAE improved from 3.968 to 0.841 and 2.603 to 1.089. Unconstrained generation improved from 0/10 to 1/10 in each seed, solving only 5+5. Always answering 10 matched it. The scalar output did not construct or correct the answer.
2. **[Native token-value score](token_value.md).** An independent fully noisy pass supplied probabilities for a final-answer marker, canonical decimal digits and EOS. For each $n=0,\ldots,99$, multiply the relevant position probabilities, putting EOS immediately after the last digit. Normalize these masses by $Z$ and compare their cumulative distribution $F$ to the label using $M^{-1}\sum_{k=0}^{M-1}(F(k)-\mathbf1[y\le k])^2-0.05\log Z$, with $M=99$. The ordering encodes place value. Neither answer length nor gold token IDs enter the forward pass. This product approximation is not the likelihood of iterative generation. It added no parameters. Both arms used balanced sums, two folds, two seeds and 9,120 slots per fit. The calibrated thresholds clipped 21/608 observed updates; norm 1 would have clipped every one. CE achieved 2/40 versus 1/40 with the score; digit accuracy was 26.44% versus 26.74%. Neither produced a correct signed response in 80 operand edits. Constant 10 scored 3/20 distinct questions, and a marginal digit baseline scored 0/20 exact but 33.33% digit accuracy. The [specified fold-355, seed-431 run](../runs/token-value/355/431-token/metrics.json) had 2/35 training hits and 0/10 validation and test hits. The pooled 40 outcomes represent only 20 questions. Neither numerical intervention became part of the release.

#### Corruption, optimization and diversity

In the [full-corruption replay](baseline.md#1-full-corruption-diagnostic), ordinary CE, uniform-input CE and uniform-input CE with the previous score ended at 0, 2 and 1 of 10 test hits. For 8+8, the provisional full-CE answer changed from 16 to 11; for 2+9, it changed from 10 to 11. Full corruption also removed the ordinary feedback path. The small, reused split cannot isolate corruption alone.

The [matched eight-item check](stories.md) held initialization, LR 0.0004, exposure and decoding fixed within seed. At 75 updates CE achieved 24/24 and 22/24 native generations, DUO 0/24 in each. In a later [stratified DUO check](story_pilot.md), the sequence was 0, 16, 21 and 24 of 24 at 75, 150, 225 and 300 updates. DUO could memorize; this did not isolate the sampler effect or show held-out reasoning.

On [graded arithmetic](baseline.md#4-results-on-the-graded-dataset), a three-rate screen selected 0.0004 for AR and CE and 0.0008 for DUO. With one pass over 4,096 problems each family solved 1/256 ID and 0/128 on each OOD panel. Holding the sequence of target sums fixed while varying no-carry input diversity from 64 to 512 problems did not improve validation exact match at 98,304 slots in either seed. We broadened evaluation to language modeling rather than treating repeatedly sampled arithmetic as new evidence.

### 4.2 TinyStories: learning to recover is not learning to generate

The [first matched-exposure study](stories.md) used 98,304 input slots per model. On the 64 × 8 validation probe, AR scored 21.7% **with teacher forcing**; CE and DUO scored 4.1% and 7.0% respectively from a uniform block without a previous latent. AR saw the true preceding tokens inside the block, so these percentages do not rank free generation. In free text, AR repeated trigrams at 35.2%; DUO continued every sampled prompt with periods. CE at half noise reconstructed 85.9% of retained tokens but only 3.0% of changed tokens. Neither objective loss nor low repetition alone was a useful selection criterion.

A [three-rate sweep](story_sweep.md) selected CE at 0.0001 by changed-token recovery (6.55% versus a 6.78% mode baseline). DUO tied the mode at every rate; full-noise NLL broke the tie in favor of 0.0008. On one fixed batch and frozen checkpoint, [stratification](story_pilot.md) reduced estimated gradient covariance trace by 60.71% for DUO and 0.66% for CE. At 98,304 slots it did not improve recovery: DUO 6.78% → 4.21%, CE 6.55% → 6.25%. We used stratification for fidelity, not because it won. There was no independent-sampling 1M control.

| Exposure | CE recovery | DUO recovery | CE native | DUO native |
|---|---:|---:|---:|---:|
| 1M | 14.53% | 10.49% | 6.37% | 5.58% |
| 1.25M | 16.70% | 13.37% | 6.30% | 5.95% |
| 1.5M | 19.09% | 14.83% | 6.98% | 6.32% |

These [paired continuation scores](story_continuation.md) use one native draw. The later three-draw 1.5M DUO estimate is 6.04%, not a different checkpoint. The selected rates differ across objectives, and equal input exposure is not equal compute.

### 4.3 Iterative commitment and error propagation

[At 1M](story_decoding.md), frozen models saw identical prompts, initial noise and matched seeds. Final reference-token agreement varied with the number and order of irrevocable writes:

| Native or experimental rule | CE | DUO |
|---|---:|---:|
| Confidence, one write | 5.22% | 5.26% |
| **Confidence, two writes (reference)** | **6.37%** | **5.58%** |
| Confidence, four writes | 7.17% | 5.89% |
| Confidence, eight writes | 9.32% | 6.59% |
| Random order, two | 4.74% | 5.59% |
| Left to right, two | 6.16% | 4.95% |
| Revisable, two | 6.43% | 4.67% |

One-pass agreement improved at the cost of more repetition. Order alone did not explain the degradation. In separate probes that preserved selection positions, correcting just the preceding writes raised raw selection accuracy from 6.46% to 11.17% for CE and from 5.58% to 8.68% for DUO. With correct history and corrected latent the respective scores were 15.34% and 10.42%. These oracle diagnostics score unseen positions **before** supplying their labels. They are not usable inference algorithms or achieved free-generation scores.

[At 1.5M](story_noise.md), we compared decreasing, intermediate, full and validation-calibrated conditioning. A disjoint 48-story tuning bank favored full noise for two and four writes. At two writes, full noise raised agreement from 6.98% to 8.03% CE and 6.32% to 6.73% DUO. ECE fell, but prefix NLL advantage and bigram diversity also fell. Neither model completed both variants of any fact pair. We retained native decreasing conditioning. These results suggest that later passes can trust self-generated inputs too strongly, without ruling out an underspecified initial prediction.

### 4.4 CE alignment: a partial improvement that did not persist

The [three-way continuation](story_alignment.md) restored the same 1.5M CE model and optimizer. Each branch saw 500K additional input slots. Every fourth update in the two interventions used two positions selected by the frozen 1.5M teacher from a uniform live block and earlier clean context. The observed control supplied the true words there; the generated branch supplied teacher predictions. No labels entered selection. The remaining six positions were scored by ordinary CE at time 0.75. This changed training inputs and effective targets, not the architecture or decoder.

| At 2M | Native | Write NLL | ECE | Repair gain | Repeat-3 |
|---|---:|---:|---:|---:|---:|
| Plain CE | 7.40% | 6.858 | 17.75% | 7.81 pp | 1.04% |
| Observed commitments | 7.66% | 6.913 | 17.32% | 7.63 pp | 1.23% |
| Generated commitments | 8.17% | 6.320 | 12.62% | 6.05 pp | 1.81% |

Generated exposure primarily helped the trained second pass (8.33% vs 5.23% newly chosen accuracy). All correct fact answers were “park”. Each intervention required 163 teacher calls, adding an estimated 13.20 TFLOPs (+6.3%) per branch, and aligned updates clipped frequently. Equal slots therefore did not mean equal training cost or identical effective gradients.

![Original and generated-commitment CE learning curves through 5M.](ce_learning.svg)

*Figure 1. The 2M → 5M CE continuations. Each point is a development estimate; changed-token recovery was available for the later milestones only.*

| Cumulative | Plain CE native | Generated CE native | Plain / generated recovery | Plain / generated NLL |
|---|---:|---:|---:|---:|
| 3M | 8.19% | 9.33% | 23.02% / 22.49% | 6.816 / 6.340 |
| 4M | 9.64% | 10.38% | 24.97% / 24.24% | 6.664 / 6.310 |
| 5M | 9.996% | 10.18% | 27.11% / 25.70% | 6.704 / 6.320 |

The [5M comparison](story_scale.md) stopped at its cap. Generated minus plain CE: +0.18 pp native [−0.36, +0.73], −0.14 pp confirmation [−0.83, +0.59], −0.384 nats write NLL [−0.432, −0.338], and −4.50 pp ECE [−5.23, −3.80]. The calibration and NLL gains were clearer than the accuracy contrast. Both-correct fact counts were 3 versus 0 of 384 draws, and none of 72 shuffled continuations across arms and milestones passed the coherence rubric. These branches are closed.

### 4.5 Bounded original-objective DUO scaling

**Protocol.** We resumed the [verified 1.5M parent](duo_final.md#controls-and-reproducibility) at update 1,957, restoring all 73 AdamW states. The model used fixed four loops, BF16, LR 0.0008, betas (0.9, 0.95), decay 0.1, gradient clip 10, 90% latent retention and stratified times. Step seeds were 62000 plus cumulative update. No CE weights, teacher, auxiliary objective or decoder override entered this trajectory.

Before the first update we defined progress relative to the last milestone: +0.5 pp native or −0.05 nats write NLL with the same direction on confirmation; alternatively, +1 pp both-correct or +2 pp free facts with nonzero both-correct. With none of these, stop if recovery gains less than 1 pp, or after two consecutive weak milestones regardless of recovery. Halt on nonfinite values or three consecutive update losses above 20 or gradient norms above 1,000. Stop by 20M in all cases.

| Tokens | Changed | First proposal | Native | Confirm | Write NLL | ECE | Repair gain | Repeat-3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5M | 14.83% | 8.66% | 6.04% | 5.89% | 6.715 | 4.95% | 4.76 pp | 4.12% |
| 5M | 22.63% | 10.25% | 7.44% | 7.21% | 6.713 | 13.15% | 7.42 pp | 3.84% |
| 10M | 26.52% | 11.46% | 8.55% | 8.15% | 6.694 | 16.96% | 8.52 pp | 2.65% |
| 15M | 26.78% | 11.79% | 8.95% | 8.29% | 6.595 | 16.42% | 8.62 pp | 3.15% |
| 20M | 29.43% | 12.31% | 9.72% | 9.14% | 6.586 | 15.21% | 8.49 pp | 1.96% |

![DUO: five checkpoints, changed-token recovery, native accuracy, write NLL, factual completion, calibration error and repetition.](duo_learning.svg)

*Figure 2. Four-loop scoring on matched development examples. The second story panel confirmed the direction of native improvement but remained below 10%. Neither panel is the reserved assessment split.*

**Decisions.** Native improvements of +1.40 and +1.11 pp qualified at 5M and 10M. At 15M, recovery gained only 0.26 pp and native agreement 0.40 pp; a 0.099-nat write NLL reduction [0.032, 0.164] with a 0.104-nat reduction on confirmation justified the final interval. At 20M, native gain was +0.77 pp [0.08, 1.41], confirmation +0.85 pp [−0.11, 1.86]. The hard cap ended the study. No instability rule triggered.

**What improved?** At 20M changed-token recovery across increasing noise was 42.86%, 39.65%, 31.01%, 21.46% and 12.18%. The mean beat the training mode by 22.65 pp [21.01, 24.36]. The uniform-start value is based on changed positions on one draw; the first-proposal column uses all positions on three draws. First-pass NLL improved from 5.845 to 5.311, yet the additional penalty at commitment grew from 0.870 to 1.276 nats. At 20M newly selected accuracies on passes 1–4 were 24.55%, 9.45%, 3.36% and 1.96%. Positions differ by pass, so this decline alone is not evidence of propagation. The independent repair diagnostic and the 25.04% confidence versus 9.83% raw write accuracy provide stronger evidence of vulnerability to incorrect commitments. No complete eight-token reference block matched at four loops at any milestone.

**Which context mattered?** At 20M the correct story prefix improved write NLL by 1.588 nats over a rotated prefix. But all 50 free fact hits were “park” (32), “red” (13) or “beach” (5). The model changed predictions across only 8.59% of paired draws. Free hits across the five milestones were 41, 43, 5, 37 and 50 out of 768. Both-correct remained zero. A zero-width empirical bootstrap on all misses would not establish a zero population probability.

| 20M fact family | Unconstrained hits / 192 | Both / 96 | True word preferred to foil |
|---|---:|---:|---:|
| Color recall | 7 | 0 | 47.92% |
| Entity–place binding | 37 | 0 | 50.00% |
| State update | 6 | 0 | 50.00% |
| Word copying | 0 | 0 | 64.32% |

The copying contrast is instructive: the prompt sometimes shifted the relative scores of two words without making the correct word the best of 4,096. Lower repetition also did not ensure coherence. For example, when Freddy was asked to help paint, one 20M continuation read, “She was excited and angry. She protected the stick and the park. Then, she started to pick the ball”. Across five milestones, 0/60 shuffled excerpts met the rubric. Four recurring prompts and one assistant review cannot estimate the prevalence of coherent generation precisely. The [full report](duo_final.md) includes the scoring key, sample limitations and noise breakdown.

### 4.6 Fixed and adaptive depth

Two experiments bear directly on the hypothesis, but they have different checkpoints and timing units.

**Exploratory adaptive test, 2M generated CE.** A single probe at loop one checked the mean top probability on open positions against 0.116025, the lower tertile from 192 passes on 48 separate validation windows. Otherwise the model continued to four loops. The policy was calibrated for a range of exits, not optimized for accuracy. On 24 scoring prompts × three seeds, the first eight tokens were scored; work and batch-one latency include free continuation up to 24 tokens, with randomized method order.

| Policy | Mean loops/pass | Layers total | GFLOPs/prompt | ms/prompt | First-block accuracy |
|---|---:|---:|---:|---:|---:|
| Fixed 1 | 1 | 5,184 | 14.11 | 449 | 5.73% |
| Fixed 2 | 2 | 6,912 | 18.82 | 557 | 7.81% |
| Fixed 3 | 3 | 8,640 | 23.52 | 658 | 8.33% |
| Fixed 4 | 4 | 10,368 | 28.22 | 774 | 7.81% |
| Adaptive 1 or 4 | 2.12 | 8,040 | 21.86 | 634 | 7.47% |

The policy exited early on 540/860 passes. It executed 860 checks and 1,180 coda/head reads, including 188.88 GFLOPs of additional probe work in 1.574 TFLOPs total. Offline calibration is separate. Estimated work fell 22.6% and latency 18.1% relative to four, partly because of earlier EOS. **Fixed two dominated the adaptive point on observed work, latency and accuracy.** This is a point-estimate comparison on a weak generator, not a statistically established superiority claim. In the later 5M generated-CE timing check, fixed two and four both matched 48/576 positions; two was 30.1% faster. No 5M adaptive result was inferred from the earlier checkpoint.

**Fixed-depth test, 20M DUO.** The main panel instead used 11 batches of 64 for timing and three streams for accuracy. Each timing sweep covers 704 eight-token blocks, not single-prompt service latency. Estimated work includes the complete model, coda, head, feedback and confidence selection on each of four passes.

| Loops | Native | Difference vs four, pp [95%] | Write NLL | Layers | GFLOPs/block | Panel seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9.21% | −0.51 [−0.97, −0.04] | 6.530 | 16,896 | 5.51 | 1.263 |
| 2 | 9.80% | +0.08 [−0.27, +0.43] | 6.550 | 22,528 | 7.35 | 1.703 |
| 3 | 9.81% | +0.09 [−0.13, +0.30] | 6.569 | 28,160 | 9.19 | 2.075 |
| 4 | 9.72% | Reference | 6.586 | 33,792 | 11.04 | 2.515 |

![Native accuracy and write NLL against estimated work for the four fixed depths at each DUO milestone.](duo_depth.svg)

*Figure 3. The fixed-depth alternatives. Lines connect the four measured discrete depths, not hypothetical adaptive operating points.*

Two loops used 33.4% less estimated work and 32.3% less time than four. Three matched just one more token than two across 16,896 slots. The intervals do not resolve an accuracy advantage over four for either. One loop had the best write NLL at all milestones from 5M onward but lower 20M accuracy. Ranking depends on the outcome.

**Eligibility decision.** At the terminal checkpoint we required ≥10% native on both story panels, ≥10% free fact accuracy, ≥5% both-correct, ≥55% two-choice preference, ≤5% repeated trigrams and ≥6/12 coherent continuations. Observed values were 9.72%, 9.14%, 6.51%, 0%, 53.06%, 1.96% and 0/12, respectively. Only repetition passed. No depth at any milestone completed a fact pair correctly. We did not fit thresholds, run adaptive evaluation or score the reserved assessment. The failure concerns the prerequisite for a credible comparison; it does not estimate a 20M adaptive treatment effect.

## 5. Resource accounting and reproducibility

Windows 11, Python 3.12.10, PyTorch 2.9.1+cu128, CUDA 12.8, GeForce RTX 3050 Laptop GPU, 4,096 MiB detected. The table reports the additional interval ending at each milestone. DUO loss is target-weighted training loss, not write NLL.

| Interval | Updates | Loss | Input slots/s | Peak allocated MiB | Training min | Estimated PFLOPs |
|---|---:|---:|---:|---:|---:|---:|
| 1.5→5M | 4,564 | 4.646 | 2,283 | 989.2 | 25.55 | 1.467 |
| 5→10M | 6,520 | 4.247 | 3,275 | 985.7 | 25.45 | 2.095 |
| 10→15M | 6,520 | 4.049 | 3,568 | 985.7 | 23.35 | 2.095 |
| 15→20M | 6,520 | 3.924 | 3,194 | 985.7 | 26.09 | 2.095 |

The added 18.5M slots contained 16,957,840 targets. Training consumed 6,026.6 synchronized seconds (1.674 GPU-hours; 1.814 including the parent), averaging 3,070 slots/s. The estimated 7.752 PFLOPs count one detached latent forward and approximately three feedback-forward equivalents for the graded forward/backward. These are not hardware counters; optimizer and scalar loss operations are excluded. Time includes batching, updates and monitoring, not preparation, checkpoints or scoring. Memory is peak PyTorch allocation, not total board use. Laptop load varied, and the inference timing sweep was not repeatedly benchmarked. Of 24,124 updates, 858 clipped; the largest pre-clip norm was 120.33.

[Installation and inference](../README.md#install-and-verify), [historical reproduction paths](reproduction.md), [original reference differences](reference.md), [20M protocol and hashes](duo_final.md) and [aggregate results](results.json) accompany this manuscript. The archive preserves 74 additional checkpoints with optimizer state, ending at step 26,081. [Export validation](release.md) compared the original and safetensors-loaded models on two prompts at every depth, separately on CPU FP32 and GPU BF16. All 73 tensors, live logits, choices and IDs matched at zero tolerance over 128 total passes. This verifies serialization on the checked inputs, not generation quality.

## 6. Limitations, implications and future research

1. **Measurement validity.** A story has many acceptable continuations. Token agreement alone understates some useful predictions, while repeated stock phrases can inflate it. The paired tasks supply objective answers but use only four template families and single-token answers. They are not a general reasoning benchmark. Their failure together with poor qualitative continuations is more informative than either measure alone.
2. **Generalization and uncertainty.** The main scaling branch is one training trajectory. Paired draws are not independent replications. Small arithmetic panels were inspected repeatedly, and development panels informed selections and stopping. Reported intervals are descriptive, without multiplicity correction. No population-wide or cross-hardware claim follows.
3. **Attribution.** The 5M CE and DUO branches share later windows, not identical learning rates, earlier optimization or training objective. A close or superior score at one checkpoint would not identify an intrinsically superior objective. Neither capacity, data quantity, optimization nor the training–inference mismatch is uniquely identified as the cause of failure.
4. **Efficiency.** A full coda probe is costly. An implementation with prefix caching, dynamic batching or other hardware may rank policies differently. The apparent fixed-depth savings here are real measurements for this decoder, but do not establish preserved reasoning or an adaptive advantage.

A future independent study should first establish useful held-out generation, predefine task-specific noninferiority and economic margins, and freeze a validation-only stopping rule. It should compare every fixed depth and simple prompt-independent depth mixtures at equal expected work, across independent training seeds. It should measure batch-one and batched latency distributions including every readout, synchronization and routing cost, and use a sealed outcome panel with independent human assessment for open text. These are design requirements for interpreting a future result, **not a proposal to extend this run**.

**Conclusion.** MiniBasil reproduced a tractable architecture and objective, and it learned partial denoising. It did not demonstrate mathematical generalization or a reliable generation baseline for adaptive inference. The one adaptive configuration that reduced work on nontrivial story predictions did not beat the cheaper fixed alternative. The bounded study ends here.

## References

- Miele, Tripodi, Faro, Protopapas, Lucchi and Bogunovic. [Basil 1B: Building a Reasoning Diffusion Language Model with Resource-Efficient Training](https://arxiv.org/abs/2612.37545v1), 2026. [Pinned implementation](https://github.com/Rhine-AI-Lab/basil/tree/4df164f4ad5c331e0c702e3b9184942864496357).
- Sahoo, Deschenaux, Gokaslan, Wang, Chiu and Kuleshov. [The Diffusion Duality](https://arxiv.org/abs/2506.10892), 2025.
- Eldan and Li. [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759), 2023. [Dataset revision](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64).
