# Reference audit and objective

**Paper.** Miele, Tripodi, Faro, Protopapas, Lucchi & Bogunovic, [Basil 1B: Building a Reasoning Diffusion Language Model with Resource-Efficient Training](https://arxiv.org/abs/2612.37545v1), v1, 22 December 2026. PDF SHA-256: `80ea132f886f945ba5b196b1d19145038acf93dda0b612078304bae3ce45efc6`. See sections 3–6, Appendices A, D, G, M.

**Source.** [Rhine-AI-Lab/basil, 4df164f4ad5c331e0c702e3b9184942864496357](https://github.com/Rhine-AI-Lab/basil/tree/4df164f4ad5c331e0c702e3b9184942864496357), inspected before implementing. The upstream citation file declares Apache-2.0. MiniBasil is an independent small PyTorch implementation, not a checkpoint conversion. No original weights, training corpus, TorchTitan or Triton kernels are bundled.

| Source in pinned checkout | What was checked |
|---|---|
| `src/basil_train/configs/duodit_1b_w2048.toml` and `configs/stages/` | depth, conditioning, Muon, EMA, packed token budget |
| `src/basil_train/duo/dit.py` | actual bias-free head (despite generic loss docstring mentioning bias), gain-only norm, half-split RoPE, Xavier weights, AdaLN-Zero, latent and diagonal write |
| `src/basil_train/titan/models/duodit/model.py`, `duo/mask.py`, `duo/noise.py` | paired streams, sample floor, latent pass, uniform replacement and block visibility |
| `src/basil_train/duo/duo_loss.py` and `src/rl/duo_loss.py` | exact fused operator and executable `pytorch_duo_loss` oracle |
| `src/basil_train/duo/engine.py`, `src/basil_infer/samplers.py` | kept-fraction schedule, confidence order and accelerated alternatives |
| `src/rl/gdsd.py`, `src/rl/train_tsd.py` | score clipping, reference penalty, top-eight JS |

## Architecture and count

Let $d=384$, $f=1536$, $c=64$, $V=4096$. Each transformer has gain-only pre-norms, six 64-dimensional attention heads, bias-free QKV and output, and biased GELU-tanh FFN. Each diffusion block has a biased projection to six shift/scale/gate vectors. A sinusoidal 256-vector of $\sigma=-\log\alpha$ enters a 256→64→64 SiLU network. Each residual branch applies $x+g\,F((1+s)\mathrm{LN}(x)+u)$. RoPE base 500,000; no learned position table. The final gain-only norm gets shift and scale. Linear weights use Xavier uniform except zero head/modulations in diffusion; embeddings uniform on $[-1/\sqrt d,1/\sqrt d]$.

| Term | Formula | Parameters |
|---|---|---:|
| Two separate token matrices | $2Vd$ | 3,145,728 |
| Six unique blocks | $6[4d^2+2df+f+3d+6d(c+1)]$ | 11,531,520 |
| Noise MLP | $(258+c)c$ | 20,608 |
| Diagonal write | $d^2+2d$ | 148,224 |
| Final norm and modulation | $d+2d(c+1)$ | 50,304 |
| Bias-free latent norm | $d$ | 384 |
| **Total** | **theoretical = instantiated** | **14,896,768** |

The training microbatch draws $S$ uniformly from 1 to 4; all iterations receive gradients. With $v$ the prelude output and $z_0\sim N(0,I/d)$, let $\delta=\mathrm{softplus}(g)$ and
$$z_s=C(\exp(-\delta\exp(r))\odot z_{s-1}+\delta\odot Wv).$$
Gate and log rate start at zero; initial retention is 0.5. Each visit uses the **same** two layers. For any $s$, the valid predictor is $p_s=\mathrm{softmax}(W_o\,N_\sigma(D(z_s)))$, with shared coda $D$ and modulated norm $N$. The probe result never replaces $z_s$. No intermediate classifier or added parameters. Optional auxiliary loss is $(L_S+\lambda\,\mathrm{mean}_{s<S} L_s)/(1+\lambda)$ when $S>1$. Training draws, not confidence, determine the supervised depth.

## Corruption, conditioning and exact negative DUO ELBO

Following Eqs. 1–2, factorize into conditionals on strictly earlier blocks. Draw one time per row/block uniformly from $[0.001,1]$. Write $\alpha=.001+.999(1-t)$ and $\dot\alpha=-.999$. Keep $x_0$ with probability $\alpha$, otherwise draw uniformly from **all** $V$ entries (including $x_0$). Thus the observed match probability is $\alpha+(1-\alpha)/V$.

For a scored position let $p$ be the predicted clean distribution, $x_j=1-\alpha+V\alpha\,1[j=x_0]$, $y_j=1-\alpha+V\alpha p_j$, $r_j=x_j/x_{x_t}$, $s_j=y_j/y_{x_t}$. We minimize

$$L=-\frac{\dot\alpha}{V\alpha}\sum_j \left[s_j-r_j+r_j\log(r_j/s_j)\right].$$

This is the full Appendix M expression, **not** masked cross-entropy. Summing the linear terms gives $V(1/y_{x_t}-1/x_{x_t})$ because both scaled distributions sum to $V$. Splitting the log terms into $j=x_0$ and all other entries recovers the equal/unequal branches, including the constant offset. Compute the bracket as $r_j[\mathrm{expm1}(u)-u]$, $u=\log s_j-\log r_j$, in FP32 (FP64 for gradcheck); make unscored entries nonsingular before division. The training estimator averages over valid tokens across accumulated microbatches. Tested against the pinned PyTorch oracle on 4,096-way logits including both branches; no Triton comparison claimed.

Rows are `[clean; noisy]` with positions reset halfway. Clean queries see clean blocks through their own. Noisy queries see only earlier clean blocks and their own noisy block. Documents are not packed together. SFT preserves prompts and scores completion through EOS and final block alignment; batch-tail padding never contributes. The unscored noisy prompt copy uses sigma zero here instead of upstream's sampled block sigma; no scored query can access it because reply boundaries are block-aligned.

Loopholing runs the same depth twice on the same corruption, with independently sampled initial states. The first pass is detached and skips its head. Its **pre-final-norm coda output** enters only noisy embeddings through a bias-free, zero-gain LayerNorm with 90% row retention. Validation loss uses full retention when enabled. During sampling there is no extra teacher pass: feed back the preceding latent within a block, reset at the boundary. Each pass uses the remaining open fraction as $t$ and fills the highest-probability open position(s) with greedy predictions. Uncommitted random tokens remain in place.

The above validation convention refers to the general trainer. The [TinyStories pilot](story_pilot.md) retains the original story sweep's fixed-seed 90% validation feedback and AdamW settings (clip 10, decay on all parameters). The general trainer defaults to independent draws for compatibility; set `timestep_sampler = "stratified"` under `[train]` for Basil's per-microbatch sampler. The pilot uses the latter for training and common independent draws for validation loss.

## Scope differences

- Basil: 1,000,251,648 parameters, 65,536-token BPE, width 2,048, 32 heads, FFN 8,192, time width 128, block 32; 2/5/7 stored stacks, 21.5 mean training layers and 29 at four loops. Paper document contexts 4K then 16K; 8K packed pretraining rows are not the document limit.
- Upstream trains on about 89B tokens including broad math/code pretraining, reasoning SFT and short-solution decay, then specialized RL and merging. Here all three stages reuse only the synthetic training partition, with replacement. Short mode forces verified concise traces; it is not a second external corpus. Synthetic traces show arithmetic, not teacher-generated long reasoning.
- AdamW with constant stage LR, $(.9,.95)$, norm clip 1, decay 0.1 on matrices except embeddings replaces matrix Muon plus AdamW, warmup/decay and EMA. No distributed, FP8, fused loss, FlexAttention, CUDA graphs, speculative verification, KV cache or expert merge. Per-token conditioning and dense SDPA trade throughput for transparent cost accounting. Recomputed clean prefixes also redraw recurrent noise, unlike cached serving.
- Optional GDSD uses paper Eq. 3 with denominator 100, $\psi=34.4$, length/200 clip scaling, $\epsilon=.2$, leave-one-out rewards, two draws, four updates and $\beta=.167$. The source also supports a varying token denominator. TSD uses one early state after the first commit per block rather than three strata, commit-time top-8 JS and 0.05 reverse-KL, no EMA. Both use frozen anchors, FP32 and a strict exact-answer/trace-format reward. They have no evidence of improving accuracy or speed here.
