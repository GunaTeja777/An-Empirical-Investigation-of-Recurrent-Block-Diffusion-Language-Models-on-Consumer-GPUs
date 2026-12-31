"""Export or verify the frozen DUO endpoint. Never start training or replace a release."""

import argparse
from dataclasses import asdict
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import zipfile

from safetensors.torch import save_file
from tokenizers import Tokenizer
import torch

from data.tokenize import SPECIAL
from minibasil.config import Model
from minibasil.inference.bundle import FILES, FORMAT, PROMPT, load_bundle
from minibasil.inference.decode import decode
from minibasil.modeling.network import Transformer
from minibasil.runtime import digest, precision, save_json, seed_all
from training.train import load_model

SOURCE = "fc25322c0eb00bd745fa26c567baa1d1f66dd4ed586b1eede900481a08354194"
TOKENIZER = "5c74236bdb5c2c52e4713251b76315be8b883ae453dd15ae24304056af555a43"
DEFAULT = Path("artifacts/minibasil-duo-20m")
PROMPTS = (PROMPT, "The little girl went to the park.")


def trace(model: Transformer, prefix: list[int], depth: int, seed: int, mode: str):
    """Record every live-slot logit and write selection through two native blocks."""
    frames = []

    def observe(ids, active, latent, remaining, logits, choice):
        frames.append((logits.cpu().clone(), choice.cpu().clone()))

    seed_all(seed)
    output, _ = decode(model, prefix, 16, depth, mode, commit=2, observe=observe)
    return output, frames


def verify(root: Path, reference: Transformer, tokenizer: Path, device: str) -> dict:
    if digest(root / "tokenizer.json") != TOKENIZER:
        raise ValueError("not the original TinyStories tokenizer")
    net, tok = load_bundle(root, device)
    ref_tok = Tokenizer.from_file(str(tokenizer))
    reference = reference.to(device).eval()
    native = reference.state_dict()
    restored = net.state_dict()
    if native.keys() != restored.keys():
        raise ValueError("different parameter keys")
    for name, value in native.items():
        torch.testing.assert_close(restored[name], value, rtol=0, atol=0)
    mode = precision(device, "auto")
    rows = []
    for i, prompt in enumerate(PROMPTS):
        prefix = tok.encode(prompt).ids
        if prefix != ref_tok.encode(prompt).ids:
            raise ValueError("different tokenization")
        for depth in range(1, 5):
            seed = 42 + i
            a, x = trace(reference, prefix, depth, seed, mode)
            b, y = trace(net, prefix, depth, seed, mode)
            if a != b or not x:
                raise ValueError("native prediction mismatch")
            for (la, ca), (lb, cb) in zip(x, y, strict=True):
                torch.testing.assert_close(la, lb, rtol=0, atol=0)
                torch.testing.assert_close(ca, cb, rtol=0, atol=0)
            rows.append(
                dict(
                    prompt=prompt,
                    seed=seed,
                    depth=depth,
                    passes=len(x),
                    ids=b,
                    text=tok.decode(b, skip_special_tokens=False),
                )
            )
    return dict(
        device=device,
        precision=mode,
        tensors=len(native),
        max_abs_logit_error=0.0,
        passes=sum(r["passes"] for r in rows),
        cases=rows,
    )


def export(
    root: Path, source: Path, tokenizer: Path, verify_only: bool, device: str
) -> None:
    torch.set_num_threads(2)
    if digest(source) != SOURCE or digest(tokenizer) != TOKENIZER:
        raise ValueError(
            "source checkpoint or tokenizer does not match the audited 20M endpoint"
        )
    model, state = load_model(source, "cpu")
    if (state["family"], state["tokens"], state["step"], model.cfg) != (
        "duo",
        20000000,
        26081,
        Model(),
    ):
        raise ValueError("incorrect source state")
    devices = ["cpu", "cuda"] if device == "both" else [device]

    def check(folder: Path):
        reports = [verify(folder, model, tokenizer, d) for d in devices]
        for r in reports:
            print(
                r["device"],
                r["precision"],
                r["tensors"],
                "tensors,",
                len(r["cases"]),
                "native decodes,",
                r["passes"],
                "passes: logits, choices and IDs identical",
            )
        return reports

    if verify_only:
        check(root)
        return
    archive = root.with_name(root.name + ".zip")
    if root.exists() or archive.exists():
        raise FileExistsError("choose a fresh --out, or use --verify-only")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        folder = Path(tmp) / root.name
        folder.mkdir()
        save_json(
            folder / "config.json",
            dict(
                format=FORMAT,
                model=asdict(model.cfg),
                parameters=model.cfg.parameters(),
                objective="duo",
                dtype="float32",
                tokens=state["tokens"],
                step=state["step"],
                source_sha256=SOURCE,
                special_tokens={s: i for i, s in enumerate(SPECIAL)},
                decoder=dict(
                    loops=4,
                    commit=2,
                    temperature=0.0,
                    conditioning="remaining / block",
                    seed=42,
                ),
            ),
        )
        shutil.copyfile(tokenizer, folder / "tokenizer.json")
        save_file(
            model.state_dict(),
            str(folder / "model.safetensors"),
            metadata={"format": "pt"},
        )
        save_json(
            folder / "manifest.json",
            dict(sha256={n: digest(folder / n) for n in FILES}),
        )
        save_json(
            folder / "verification.json",
            dict(
                source_sha256=SOURCE,
                torch=str(torch.__version__),
                results=check(folder),
            ),
        )
        packed = Path(tmp) / archive.name
        with zipfile.ZipFile(packed, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for item in sorted(folder.iterdir()):
                z.write(item, arcname=f"{root.name}/{item.name}")
        with zipfile.ZipFile(packed) as z:
            if z.testzip() is not None:
                raise ValueError("archive verification failed")
        folder.rename(root)
        packed.rename(archive)
    print(root, digest(root / "model.safetensors"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("runs/duo-final/duo/tokens-20000000.pt")
    )
    parser.add_argument(
        "--tokenizer", type=Path, default=Path("runs/stories/data/tokenizer.json")
    )
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--device", choices=["cpu", "cuda", "both"], default="cpu")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    export(args.out, args.checkpoint, args.tokenizer, args.verify_only, args.device)
