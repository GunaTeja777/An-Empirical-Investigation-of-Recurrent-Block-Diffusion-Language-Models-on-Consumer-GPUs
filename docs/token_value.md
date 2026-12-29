# Numerical supervision on native answer logits

**Diagnostic modification, not a reproduction of Basil's objective.** The stock DUO loss and all earlier models, training code and decoding paths remain unchanged. The new experiment is isolated in [a training module](../training/token_value.py), [driver](../experiments/token_value.py), [evaluation module](../evaluation/token_value.py) and [sampler](../data/token_value.py).

## Protocol fixed before scoring

The preceding [scalar-head experiment](numerical.md) often estimated the sum without generating it. Here both conditions optimize the ordinary all-eligible-token denoising cross-entropy (CE), including EOS but excluding prompt and PAD. One adds an ordered score on the native output logits. No new trainable parameters. Start from the same immutable 1M model (14,896,768 parameters), fixed four loops, mixed BF16, AdamW (0.0004, betas 0.9/0.95, decay 0.1), eight-token diffusion block and 90% latent feedback for CE. The extra first-pass forward is measured in both arms; only the treatment incurs its backward pass.

### Native probability model

Construct a second, **independent** input from the question string, the aligned direct-answer prompt and eight fresh uniform token IDs. Use the stock first-pass attention mask and noise conditioning, without a teacher or latent from the CE pass. No answer IDs, target-length mask, gold EOS position or gold-dependent candidate set enters that prediction. Separate random streams are reset per step. Only the final scoring rule uses the integer label. A parity test checks the logits against the stock decoder's first call.

Given position probabilities pᵢ from a full 4,096-way softmax, assign each nonnegative integer n with canonical decimal digits d₁…dₗ the unnormalized mass

    w(n) = p₀(FINAL) × ∏ᵢ₌₁…ₗ pᵢ(dᵢ) × pₗ₊₁(EOS).
    Z = Σₙ w(n),     q(n) = w(n)/Z.

The score enumerates 0–99 for **every** single-digit problem, including incorrect and impossible sums. No leading zero except 0 itself. For 7 the next position must be EOS; for 70 it must be 0 and the following position EOS. Positions after EOS integrate to one. Paths are disjoint under the one-pass product approximation, not normalized likelihoods of the iterative decoder. Log-softmax and log-sum-exp in FP32 prevent underflow. The implementation also supports up to three decimal digits (0–999), not arbitrary signed or fractional strings.

For integer label y and upper endpoint M=99, use a discrete continuous ranked probability score (CRPS) plus a validity cost:

    F(k) = Σₙ≤ₖ q(n)
    L_order = (1/M) Σₖ₌₀…M−1 [F(k) − 1{y ≤ k}]²
    L_num = L_order − 0.05 log Z
    L_train = CE + λ L_num

A point forecast incurs |n−y|/M: an error of one ten costs ten times an error of one unit. Unlike squaring an expected number, an equal mixture of two distant answers cannot earn zero loss by averaging to the right value. The log-mass term penalizes assigning nearly all probability to malformed strings, missing EOS or non-digits. It includes a format-learning signal; this two-arm study cannot separate its effect from CRPS. No scoring code is used for generation.

### Pairing, splits and inference

- Two new partitions, 120 and 355, chosen by disjointness of test IDs from each other and the preceding partition 73, not by accuracy. Each uses all 55 unordered pairs of digits: 35 training, 10 validation, 10 test. Training contains all 19 sums. Held sets have five one-digit and five two-digit answers each. Reversals stay within a partition. Models start afresh from the pilot for each fit; a test pair can be a training example for a **different** fit. No previous single-digit fit supplies weights.
- Two paired optimization seeds (211, 431) per partition. Each training schedule cycles through all 19 sums 20 times, shuffling combinations without replacement within each sum and randomly swapping operand order. Same initialization, optimizer settings, schedules, recurrent noise, corruption, tokenizer and token counts across arms. 76 updates × 5 examples × 24 aligned tokens = 9,120 tokens per fit, 36,480 per arm, 72,960 total. Additional forward passes are not new training examples. No test-based selection.
- Before updating, measure full-parameter CE and numerical gradient norms on ten training-only minibatches per partition. Freeze λ at 0.25 × median(||gCE||/||gnum||) and use the 90th percentile of initial CE norms as a common clip threshold for both arms. This is a gradient-scale heuristic, not threshold search by accuracy. Compare actual clipping to the counterfactual count of these same preclip norms above 1; this is not a re-run at threshold 1.
- Final test scoring uses the unchanged batch-one decoder with two confidence commits per pass. Training/validation use its previously parity-tested batched equivalent. No constrained tokens, regression head, numeric reranking, forced EOS, adaptive stopping or oracle lengths. An intervention changes one operand by ±1 with fixed noise; score any change separately from the exact signed response. Each question has two edits; edits are not additional independent test questions.
- Prompt-blind controls are constant 10 (from the prior diagnostic), training-mode sum, modal-length position-wise digit modes, and the overall most frequent digit repeated to the modal length. Estimate frequencies from the unique training rows, not their balanced repetitions. Break ties toward smaller values. Controls never see test labels or answer lengths.
