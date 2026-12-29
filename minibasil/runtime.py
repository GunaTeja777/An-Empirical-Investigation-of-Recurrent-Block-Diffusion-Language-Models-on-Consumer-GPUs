from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import torch


def seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def hardware() -> dict:
    info = dict(
        os=platform.platform(),
        python=sys.version.split()[0],
        torch=str(torch.__version__),
        cuda_runtime=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
    )
    try:
        info["driver_gpu_mib"] = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version,name,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        info["driver_gpu_mib"] = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(
            gpu=p.name,
            vram_bytes=p.total_memory,
            capability=[p.major, p.minor],
            bf16=torch.cuda.is_bf16_supported(),
            cuda_matmul=bool(
                (torch.ones(2, 2, device="cuda") @ torch.eye(2, device="cuda"))
                .eq(1)
                .all()
            ),
        )
    return info


def precision(device: str, mode: str) -> str:
    if mode == "auto":
        return (
            ("bf16" if torch.cuda.is_bf16_supported() else "fp16")
            if device == "cuda"
            else "fp32"
        )
    return mode


def amp(device: str, mode: str):
    if mode == "fp32":
        return nullcontext()
    return torch.autocast(
        device,
        cache_enabled=False,
        dtype={"fp16": torch.float16, "bf16": torch.bfloat16}[mode],
    )


def sync(device: str):
    if device == "cuda":
        torch.cuda.synchronize()


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_data(root: Path, *splits: str) -> str:
    manifest = root / "manifest.json"
    hashes = json.loads(manifest.read_text())["sha256"]
    for name in ["tokenizer.json", *(f"{s}.jsonl" for s in splits)]:
        if digest(root / name) != hashes[name]:
            raise ValueError(f"dataset integrity failure: {name}")
    return digest(manifest)


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
