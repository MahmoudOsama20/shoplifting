"""Phase 1 check: load real clips and run a few training steps on the GPU.

Usage (Kaggle cell or terminal):
    python -m shoplift_core.smoke_test --require-gpu
It passes when it prints "ok": true and a CUDA device.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data.dataset import ShopClipDataset
from .data.index import build_index, summarize, unique_clips
from .models.smoke3d import TinyC3D
from .paths import find_data_root


def _grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # older PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def run(
    data_root: str | Path | None = None,
    num_frames: int = 16,
    size: int = 112,
    steps: int = 2,
    require_gpu: bool = False,
    seed: int = 0,
    num_workers: int = 2,
) -> dict:
    """Train TinyC3D for `steps` steps on one clip per class and report what happened."""
    torch.manual_seed(seed)
    root = Path(data_root) if data_root else find_data_root()
    index = build_index(root)
    clips = unique_clips(index)
    pick = clips.sort_values("rel_path").groupby("label").head(1).sort_values("label")
    if pick["label"].nunique() < 2:
        raise RuntimeError("Need at least one clip of each class.")

    cuda = torch.cuda.is_available()
    if require_gpu and not cuda:
        raise RuntimeError(
            "No CUDA GPU found. On Kaggle: Settings -> Accelerator -> GPU T4 x2, then restart the session."
        )
    device = torch.device("cuda" if cuda else "cpu")

    loader = DataLoader(
        ShopClipDataset(pick, root, num_frames=num_frames, size=size, train=True),
        batch_size=len(pick), shuffle=False, num_workers=num_workers, pin_memory=cuda,
    )
    model = TinyC3D().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    scaler = _grad_scaler(enabled=cuda)
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    losses, data_seconds, step_seconds = [], 0.0, 0.0
    model.train()
    x = y = None
    for _ in range(steps):
        t0 = time.perf_counter()
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            t1 = time.perf_counter()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cuda):
                logits = model(x).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logits.float(), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if cuda:
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            data_seconds += t1 - t0
            step_seconds += t2 - t1
            losses.append(float(loss.detach().cpu()))
            t0 = time.perf_counter()

    model.eval()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cuda):
        probs = torch.sigmoid(model(x).squeeze(1).float()).cpu().tolist()

    return {
        "ok": bool(losses) and all(math.isfinite(v) for v in losses),
        "device": str(device),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "mixed_precision": cuda,
        "data_root": str(root),
        "dataset": summarize(index),
        "clips_used": pick["rel_path"].tolist(),
        "labels": pick["label"].tolist(),
        "batch_shape": list(x.shape),
        "losses": [round(v, 5) for v in losses],
        "eval_probabilities": [round(p, 4) for p in probs],
        "data_seconds": round(data_seconds, 2),
        "step_seconds": round(step_seconds, 3),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default=None, help="folder holding the two class folders (auto-detected on Kaggle)")
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--size", type=int, default=112)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--out", default=None, help="optional path for the JSON report")
    args = parser.parse_args()

    report = run(args.data_root, args.frames, args.size, args.steps, args.require_gpu, num_workers=args.workers)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
