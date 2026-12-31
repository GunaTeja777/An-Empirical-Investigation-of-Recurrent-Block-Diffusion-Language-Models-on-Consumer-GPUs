<p align="center">
  <img src="docs/banner.jpg" alt="MiniBasil — Adaptive Recurrent Depth in Small Diffusion Language Models" width="100%">
</p>

<p align="center">
  <a href="https://github.com/GunaTeja777/Adaptive-Recurrent-Depth-in-Small-Diffusion-Language-Models-under-Consumer-GPU-Constraints"><img src="https://img.shields.io/badge/GitHub-MiniBasil-2d6a2e?style=flat&logo=github" alt="GitHub"></a>
  <a href="https://arxiv.org/abs/2612.37545v1"><img src="https://img.shields.io/badge/Based%20on-arXiv%3A2612.37545-b31b1b?style=flat&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="docs/manuscript.md"><img src="https://img.shields.io/badge/Report-Manuscript-ead7b7?style=flat" alt="Manuscript"></a>
  <a href="https://huggingface.co/Teja555/MiniBasil"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Teja555%2FMiniBasil-ead7b7?style=flat" alt="Hugging Face Weights"></a>
  <a href="docs/release.md"><img src="https://img.shields.io/badge/Release-20M%20DUO-ead7b7?style=flat" alt="Release"></a>
</p>

# MiniBasil

**Adaptive recurrent depth in small diffusion language models**
14,896,768 parameters · PyTorch · single RTX 3050 Laptop GPU · study closed at 20M TinyStories tokens

[Research manuscript](docs/manuscript.md) · [Results JSON](docs/results.json) · [20M study](docs/duo_final.md) · [Model release](docs/release.md) · [Experiment log](docs/experiment_log.md)

**What worked:** an independently implemented, reduced [Basil 1B](https://arxiv.org/abs/2612.37545v1) with a numerically checked DUO objective, shared recurrent core, native block decoding and costed early exits. The CPU and CUDA safetensors reloads reproduced the original checkpoint's predictions exactly on the release checks.

**What did not:** the model never established reliable arithmetic or coherent story generation. At 20M it recovered 29.43% of corrupted tokens but matched only 9.72% of reference tokens under native generation. No fixed depth answered both variants of a fact pair correctly. The final DUO model **did not qualify for adaptive testing**. Earlier adaptive results did not beat competitive cheap fixed depths.

## MiniBasil in four figures

<p align="center">
  <a href="docs/minibasil-linkedin.pdf">
    <img src="docs/minibasil-01-cover.png" width="320" alt="Two loops or four? Open the five-page MiniBasil research carousel.">
  </a>
</p>

**[Open the LinkedIn carousel (PDF)](docs/minibasil-linkedin.pdf)** · [Download all images, PDFs and caption (ZIP)](docs/minibasil-linkedin.zip) · [Read the post caption](docs/minibasil-linkedin-caption.txt)

[Illustrated research brief (PDF)](docs/minibasil_brief.pdf) · [Full-resolution cover (PNG)](docs/minibasil-01-cover.png)

Select a figure to open the full-resolution image. The comparison uses fixed loop counts, not an adaptive exit policy.

| [Architecture](docs/minibasil-02-architecture.png) | [Training and validation](docs/minibasil-03-learning.png) |
|:---:|:---:|
| [![Six stored transformer layers with two shared core layers repeated one to four times.](docs/minibasil-02-architecture.png)](docs/minibasil-02-architecture.png) | [![DUO loss fell from 5.067 to 3.819. Recovery reached 29.43% but native accuracy reached only 9.72%.](docs/minibasil-03-learning.png)](docs/minibasil-03-learning.png) |
| **[Fixed-loop computation](docs/minibasil-04-fixed-depth.png)** | **[Research limitations](docs/minibasil-05-limitations.png)** |
| [![Two loops used 33.4% less estimated work and 32.3% less panel time than four, with similar token agreement.](docs/minibasil-04-fixed-depth.png)](docs/minibasil-04-fixed-depth.png) | [![Zero of 384 fact-pair draws were fully correct. The final checkpoint did not qualify for adaptive testing.](docs/minibasil-05-limitations.png)](docs/minibasil-05-limitations.png) |

## Representative results

| Experiment | Measured outcome | Interpretation |
|---|---|---|
| [Arithmetic DUO, 1M](docs/pilot_results.md) | 0/45 exact at every depth; no returned PAD on milestone samples | Removing padding collapse was not reasoning. |
| [Matched arithmetic controls](docs/baseline.md) | AR, CE and DUO each 1/256 ID; 0/128 on each of two OOD panels | Small-set memorization did not generalize. |
| [Generated-commitment CE, 2M](docs/story_alignment.md) | Adaptive 7.47% at 21.86 GFLOPs/prompt; fixed two 7.81% at 18.82 | A saving vs four loops did not beat fixed two. |
| [CE vs generated CE, 5M](docs/story_scale.md) | 9.996% vs 10.18% native; paired difference +0.18 pp [−0.36, +0.73] | The accuracy advantage was uncertain. |
| [Original-objective DUO, 20M](docs/duo_final.md) | 9.72% native, 9.14% confirmation; 0/384 both-correct pair draws | Denoising improved without reliable fact use. |

These panels are not interchangeable: the 2M timing study scores the first eight generated positions, while the scaling studies score 704 next blocks across three decoding streams. Story accuracy means **token agreement**, not exact solutions or human-rated quality.

![Four-loop DUO validation from 1.5M to 20M: changed-token recovery increases while both-correct fact completion stays at zero.](docs/duo_learning.svg)

| DUO at 20M | Native accuracy | Write NLL (nats) | Est. GFLOPs/block | Time for 704 blocks |
|---|---:|---:|---:|---:|
| Fixed 1 | 9.21% | 6.530 | 5.51 | 1.263 s |
| Fixed 2 | 9.80% | 6.550 | 7.35 | 1.703 s |
| Fixed 3 | 9.81% | 6.569 | 9.19 | 2.075 s |
| Fixed 4 | 9.72% | 6.586 | 11.04 | 2.515 s |

One synchronized sweep of 11 batches of 64, not single-request latency. Two loops used 33.4% less estimated work and 32.3% less elapsed time than four; the paired accuracy difference was +0.08 pp [−0.27, +0.43]. **This is a fixed-depth observation, not an adaptive speedup.** [All depth curves](docs/duo_depth.svg) · [CE learning curves](docs/ce_learning.svg).

## Architecture

<p align="center">
  <img src="docs/architecture.jpg" alt="MiniBasil Architecture" width="100%">
</p>

| | Basil 1B | MiniBasil | Debug |
|---|---:|---:|---:|
| Trainable parameters | 1,000,251,648 | 14,896,768 | 822,432 |
| Vocabulary / context | 65,536 / 4K→16K | 4,096 / 256 | 4,096 / 128 |
| Width / heads / head width | 2,048 / 32 / 64 | 384 / 6 / 64 | 64 / 4 / 16 |
| FFN / time width | 8,192 / 128 | 1,536 / 64 | 192 / 16 |
| Prelude / shared core / coda | 2 / 5 / 7 | 1 / 2 / 3 | 1 / 2 / 3 |
| Denoising block | 32 | 8 | 8 |
| Layers at four loops, one readout | 29 | 12 | 12 |

The reference study uses six unique transformer layers, RoPE, multi-head attention, GELU, adaptive LayerNorm and a diagonal gated write. The general trainer supports variable depth; the final story series trained at **fixed four**. The arithmetic and story experiments use different 4,096-entry tokenizers.

<p align="center">
  <img src="docs/decoding.jpg" alt="MiniBasil Block Decoding Loop" width="520">
</p>

Adaptive probes run the real coda and head without replacing the core state. With $S$ core visits and $R$ readouts, each pass executes $1+2S+3R$ layers. Probing every depth and not exiting costs **21**, versus **12** for fixed four. [Architecture, exact DUO math and parameter accounting](docs/reference.md) · [Stopping rules](docs/research_plan.md).

## Install and verify

Run from the repository root. Tested on Windows 11, CPython 3.12.10, PyTorch 2.9.1+cu128, NVIDIA driver 595.79, RTX 3050 Laptop GPU (4,096 MiB reported). Use an appropriate [PyTorch wheel](https://pytorch.org/get-started/locally/) for your driver. CUDA is optional for tests. No CUDA toolkit build, distributed services, external weights or FP8 support required.

```powershell
uv venv --python 3.12 .venv
. .\.venv\Scripts\Activate.ps1
uv pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r configs/windows-cu128.txt
uv pip install --no-deps -e .
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
python -m minibasil doctor
python -m pytest -q tests/test_duo_bundle.py
```

On Linux use `source .venv/bin/activate`, `export CUBLAS_WORKSPACE_CONFIG=:4096:8` and install `uv pip install -e ".[dev]"` after the platform-specific torch wheel instead of the Windows snapshot. For CPU-only use the PyTorch CPU index and the same editable dev install. Without shell activation, use `.venv\Scripts\python.exe` directly. If Windows denies access to a shared pytest cache, add `-p no:cacheprovider --basetemp=tmp/pytest-local` with a **new, disposable** directory. The doctor records actual VRAM, driver, runtime, compute capability and a CUDA matmul check. Automatic precision is BF16 when supported, otherwise scaled FP16 on CUDA or FP32 on CPU.

To enable the optional upstream parity test, check out the pinned revision under an ignored path, or point `BASIL_ROOT` at an equivalent trusted checkout. The test imports the original Python fallback directly.

```powershell
git clone https://github.com/Rhine-AI-Lab/basil.git tmp/basil
git -C tmp/basil checkout --detach 4df164f4ad5c331e0c702e3b9184942864496357
python -m pytest -q tests/test_model.py -k official
```

## Load the final model

The [inference ZIP](artifacts/minibasil-duo-20m.zip) and [unpacked directory](artifacts/minibasil-duo-20m/) are **local, Git-ignored deliverables**, not files included in a fresh source clone. If supplied separately, unpack the ZIP into `artifacts/`. The CLI uses no training data, network call, Hugging Face model adapter or optimizer. The local release tests skip archive replay if the ZIP is absent.

```powershell
python -m minibasil.inference.bundle artifacts/minibasil-duo-20m --device cpu --budget 16
python -m minibasil.inference.bundle artifacts/minibasil-duo-20m --device cuda --depth 2 --budget 16 --prompt "The little girl went to the park."
```

Actual CPU output (seed 42, four loops), not edited for fluency:

> **Prompt:** Once upon a time, there was a
>
> **Continuation:** little named named. He loved to play with it and help him. One day

Both the prompt length **in tokenizer IDs** and the output budget must be positive multiples of eight, totaling at most 256. The CLI adds no BOS or silent padding. Greedy commitment still depends on random initialization and recurrent states; set the seed. Do not expect identical outputs across devices.

```python
from pathlib import Path
from minibasil.inference.bundle import complete, load_bundle

model, tok = load_bundle("artifacts/minibasil-duo-20m", device="cpu")
reply = complete(model, tok, "Once upon a time, there was a", depth=4, budget=16)
print(reply["text"], reply["stats"]["layers"])

# Alternative: load the original trusted, optimizer-bearing training checkpoint.
from training.train import load_model
from tokenizers import Tokenizer

original, state = load_model(Path("runs/duo-final/duo/tokens-20000000.pt"), "cpu")
story_tok = Tokenizer.from_file("runs/stories/data/tokenizer.json")
assert state["tokens"] == 20_000_000
assert complete(original, story_tok, reply["prompt"], budget=16)["ids"] == reply["ids"]
```

With the original local checkpoint and tokenizer available, verify without training:

```powershell
python -m scripts.export_duo --verify-only --device both
```

Use `--device cpu` without CUDA. For a **new** export use `python -m scripts.export_duo --out artifacts/verified-copy --device both`. Existing exports are not overwritten. [File hashes, offline usage and verification scope](docs/release.md).

## Research archive

| Topic | Reports |
|---|---|
| Reproduction and data | [Source audit](docs/reference.md) · [Opt-in reproduction commands](docs/reproduction.md) · [Protocol](docs/research_plan.md) |
| Math | [Pilot](docs/pilot_results.md) · [Arithmetic curriculum](docs/arithmetic.md) · [Numerical head](docs/numerical.md) · [Token-value score](docs/token_value.md) · [Full corruption and graded baselines](docs/baseline.md) |
| Language modeling | [AR/CE/DUO comparison](docs/stories.md) · [Learning-rate sweep](docs/story_sweep.md) · [Sampler and 1M](docs/story_pilot.md) |
| Decoding | [Commitment order and oracle repair](docs/story_decoding.md) · [1.5M continuation](docs/story_continuation.md) · [Conditioning and depth](docs/story_noise.md) |
| Final comparisons | [CE alignment](docs/story_alignment.md) · [CE through 5M](docs/story_scale.md) · [DUO through 20M](docs/duo_final.md) |

The continuation from 1.5M to 20M took 1.674 timed GPU-hours at 3,070 input slots/s, peaking at 989.2 MiB allocated. No new fits are scheduled. The full suite (`python -m pytest -q -p no:cacheprovider`) includes small optimizer-update tests; it is not needed for inference. [Machine-readable aggregates](docs/results.json) and figures are tracked; large local run files are not. Earlier recommendations in dated reports describe decisions at the time, not pending work.

Based on Miele et al., [Basil 1B](https://arxiv.org/abs/2612.37545v1), and [the pinned Rhine AI Lab source](https://github.com/Rhine-AI-Lab/basil/tree/4df164f4ad5c331e0c702e3b9184942864496357). MiniBasil does not reproduce the original training scale, teacher data, accelerator kernels, expert merging or benchmark results.
