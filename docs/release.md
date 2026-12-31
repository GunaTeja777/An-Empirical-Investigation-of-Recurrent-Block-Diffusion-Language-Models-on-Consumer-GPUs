# Model card and verification · MiniBasil DUO 20M

**Intended use:** offline replication of inference, decoding diagnostics and cost accounting. This is a small research checkpoint, not an assistant, mathematical solver, factual source or production generator. Its [validation results](duo_final.md) do not establish reliable continuation or an adaptive-depth advantage. Generated strings may be incoherent, biased or inappropriate. No safety tuning or deployment evaluation was performed.

## What is included

The [local release archive](../artifacts/minibasil-duo-20m.zip) unpacks to [one directory](../artifacts/minibasil-duo-20m/). It needs this repository's Python implementation, not the original datasets, a web service, a model hub or a Python object deserializer. This is a native MiniBasil config, not a Transformers AutoModel checkpoint.

| File | Contents |
|---|---|
| [model.safetensors](../artifacts/minibasil-duo-20m/model.safetensors) | 73 named FP32 tensors, 14,896,768 trainable parameters at training time, 59,593,432 bytes including header. No quantization or casting. |
| [config.json](../artifacts/minibasil-duo-20m/config.json) | Exact model constructor fields, source fingerprint, training cursor, special IDs and default inference settings. |
| [tokenizer.json](../artifacts/minibasil-duo-20m/tokenizer.json) | Byte-for-byte copy of the 4,096-entry **TinyStories** BPE, not the arithmetic tokenizer. |
| [manifest.json](../artifacts/minibasil-duo-20m/manifest.json) | SHA-256 for the three assets required by the loader. |
| [verification.json](../artifacts/minibasil-duo-20m/verification.json) | Precision, device, seeds, prompts, decoded IDs, texts, number of passes and parity results. |

The release and original runs are deliberately Git-ignored. A clone contains instructions, aggregate results, figures and code, **not** the ZIP. No files were uploaded. A separately provided release can be checked against the hashes below. The local manifest detects accidental changes; it is not a digital signature.

| Artifact as released | SHA-256 |
|---|---|
| ZIP (55,530,208 bytes) | `fe63c2eb89d90ec301259d1a8fb7e06ae906a264feb183b078b6c170ea8b8936` |
| Safetensors | `4c456d146a134a56a739f198927d8488480a98f4fdf567d9d63ea90401672ced` |
| Tokenizer | `5c74236bdb5c2c52e4713251b76315be8b883ae453dd15ae24304056af555a43` |
| Configuration | `160f333fdd302f707310ef555504a245e6bfbba35f56946cc3d9cadf1b937ea5` |
| [Source checkpoint](../runs/duo-final/duo/tokens-20000000.pt) | `fc25322c0eb00bd745fa26c567baa1d1f66dd4ed586b1eede900481a08354194` |

The source is the original DUO objective at update 26,081, not an aligned CE branch, numerical head, arithmetic pilot or merged model. Weights were trained with BF16 autocast; stored parameters are FP32. The full checkpoint retains AdamW state; the inference bundle deliberately omits it. Model and decoder definitions, including RoPE and conditioning conventions, are in [the network](../minibasil/modeling/network.py) and [reference decoder](../minibasil/inference/decode.py). See [data provenance](stories.md) for the TinyStories revision and dataset terms. No training documents are bundled.

## Offline inference

Install the [pinned environment](../README.md#install-and-verify). Run from the repository root. If you have only the ZIP, check its hash first and extract into an empty destination. Skip extraction when the directory is already present.

```powershell
Get-FileHash artifacts/minibasil-duo-20m.zip -Algorithm SHA256
Expand-Archive -LiteralPath artifacts/minibasil-duo-20m.zip -DestinationPath artifacts
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
python -m minibasil.inference.bundle artifacts/minibasil-duo-20m --device cpu --depth 4 --budget 16 --seed 42
```

[The loader](../minibasil/inference/bundle.py) checks hashes before parsing assets, reconstructs the model, strictly matches keys and shapes and disables gradients. The prompt is encoded as-is, with no special prefix, padding or arbitrary truncation. Supply a nonempty multiple of eight tokens, plus an output budget divisible by eight, together at most 256. Two greedy commitments per pass, decreasing noise, fresh random block, previous latent only within a block. The output includes raw IDs, text and executed work. A fixed seed matters even at zero temperature. Reproducibility is device-, precision- and software-dependent.

## Export and verification contract

[Export script](../scripts/export_duo.py). On the original machine, verify the existing directory without changing any files, or create another export under an unused name:

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
python -m scripts.export_duo --verify-only --device both
python -m scripts.export_duo --out artifacts/verified-copy --device both
python -m pytest -q -p no:cacheprovider tests/test_duo_bundle.py
```

Use `--device cpu` for a CPU-only machine. The exporter requires the exact archived source files and checks their hashes before loading. It will not replace an existing directory or ZIP. A new archive may have a different ZIP checksum because of timestamps, verification environments or serialization metadata. Compare model contents and predictions, not just container bytes.

| Verification on the release machine | CPU FP32 | RTX 3050 BF16 |
|---|---:|---:|
| Tensors checked with zero tolerance | 73 | 73 |
| Prompts × fixed depths | 2 × 4 | 2 × 4 |
| Denoising passes compared | 64 | 64 |
| Maximum absolute logit difference | 0 | 0 |
| Mismatched commitment choices / generated sequences | 0 / 0 | 0 / 0 |

Each prompt uses two native blocks (16 slots), with seeds 42 and 43 respectively. We reset the same RNG before each source and restored call, comparing **every** position's vocabulary logits and committed indices at every pass, then decoded IDs. These are within-device comparisons, not claims of CPU–CUDA equivalence, language quality or universal bitwise reproducibility. A separate [ZIP test](../tests/test_duo_bundle.py) extracted the five files in a temporary directory, replayed all eight CPU examples without consulting the source checkpoint, and matched saved output IDs and text. An intentionally invalid checksum was rejected before weight loading.
