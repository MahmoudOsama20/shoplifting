"""Phase 4 training: one model, one view, one (seed, fold) per run, all with the same recipe.

Recipe (shared by the three Track A models, only the learning rate and the
number of epochs differ): AdamW, weight decay 0.05 (not on norms, biases and
position embeddings), 3 warm-up epochs then cosine decay, batch 16, mixed
precision, gradient clipping at 1.0, BCE with class weights and label smoothing
0.1. Validation (fold k+1) every 2 epochs; the checkpoint with the best
validation ROC-AUC is kept; training stops after 20 epochs without improvement.

After training, on the test fold (fold k): ROC-AUC, balanced accuracy, F1 at the
threshold chosen on validation, and two shortcut probes (see CachedClipDataset):
the empty shop seen through the person tube, and the person on an other-class shop.

Without a validation set (splits_v2.json, Phase 4d: leave-one-recording-out) the
model trains for exactly `epochs` epochs, the last checkpoint is kept and the clip
threshold is logit 0 (the class-weighted loss centres the two classes on it).

Usage (one process per GPU; finished runs are skipped, so a cut session resumes):
    python -m shoplift_core.train --cache CACHE --splits data/splits.json --out runs \
        --model r2plus1d --view tube --seeds 0 --folds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data.cache import ClipCache
from .data.cache_dataset import BACKGROUNDS, PERSON_ONLY, CachedClipDataset
from .data.splits import get_fold, load_splits
from .metrics import binary_metrics, choose_threshold
from .models import build_model, count_parameters

DEFAULT_LR = {"r2plus1d": 1e-3, "cnn_rnn": 1e-3, "transformer": 5e-4}
DEFAULT_EPOCHS = {"r2plus1d": 60, "cnn_rnn": 60, "transformer": 80}


@dataclass
class RunConfig:
    model: str
    view: str = "tube"
    background: str = "swap"                     # swap | relocate | mask | gray | silhouette (see CachedClipDataset)
    seed: int = 0
    fold: int = 0
    epochs: int | None = None
    lr: float | None = None
    batch_size: int = 16
    weight_decay: float = 0.05
    warmup_epochs: int = 3
    label_smoothing: float = 0.1
    t: int = 16
    bg_swap_p: float | None = None               # default 0.5 for swap, 0.8 for relocate
    eval_every: int = 2
    patience: int = 20
    clip_grad: float = 1.0
    num_workers: int = 2
    max_steps_per_epoch: int | None = None      # only for quick smoke runs
    model_kwargs: dict = field(default_factory=dict)

    def __post_init__(self):
        self.epochs = self.epochs or DEFAULT_EPOCHS[self.model]
        self.lr = self.lr or DEFAULT_LR[self.model]
        if self.bg_swap_p is None:
            self.bg_swap_p = 0.8 if self.background == "relocate" else 0.5

    @property
    def name(self) -> str:
        bg = "" if self.background == "swap" else f"-{self.background}"
        return f"{self.model}-{self.view}{bg}-s{self.seed}-f{self.fold}"


def _seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _param_groups(model, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or "pos_" in name else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def _scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def predict(model, dataset: CachedClipDataset, device, batch_size: int = 32, num_workers: int = 2) -> np.ndarray:
    """Clip-level logits (mean over evaluation spans), aligned with dataset.rel_paths."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda")
    sums = np.zeros(len(dataset.rel_paths))
    counts = np.zeros(len(dataset.rel_paths))
    for x, _, idx in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            z = model(x.to(device, non_blocking=True)).float().cpu().numpy()
        np.add.at(sums, idx.numpy(), z)
        np.add.at(counts, idx.numpy(), 1)
    return sums / np.maximum(counts, 1)


def run(cfg: RunConfig, cache_dir: str | Path, splits_path: str | Path, out_dir: str | Path,
        device: str | None = None) -> dict:
    out = Path(out_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    _seed_everything(1000 * cfg.seed + cfg.fold)
    cache = ClipCache(cache_dir)
    parts = get_fold(load_splits(splits_path), cfg.seed, cfg.fold)

    kw = {"view": cfg.view, "t": cfg.t, "background": cfg.background}
    train_ds = CachedClipDataset(cache, parts["train"], train=True, bg_swap_p=cfg.bg_swap_p, **kw)
    has_val = len(parts["val"]) > 0
    val_ds = CachedClipDataset(cache, parts["val"], train=False, **kw) if has_val else None
    test_ds = CachedClipDataset(cache, parts["test"], train=False, **kw)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                        num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                        persistent_workers=cfg.num_workers > 0)

    model = build_model(cfg.model, **cfg.model_kwargs).to(device)
    optimizer = torch.optim.AdamW(_param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=(0.9, 0.999))
    steps_per_epoch = len(loader) if cfg.max_steps_per_epoch is None else min(len(loader), cfg.max_steps_per_epoch)
    total, warm = cfg.epochs * steps_per_epoch, cfg.warmup_epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    scaler = _scaler(use_amp)
    y_train = train_ds.labels
    pos_weight = torch.tensor(float((y_train == 0).sum() / max(1, (y_train == 1).sum())),
                              dtype=torch.float32, device=device)

    history, best = [], {"auc": -1.0, "loss": float("inf"), "epoch": -1}
    t_start = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        losses = []
        for step, (x, y, _) in enumerate(loader):
            if cfg.max_steps_per_epoch is not None and step >= cfg.max_steps_per_epoch:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            target = y * (1 - cfg.label_smoothing) + 0.5 * cfg.label_smoothing
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logit = model(x)
            loss = F.binary_cross_entropy_with_logits(logit.float(), target, pos_weight=pos_weight)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
        row = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "lr": scheduler.get_last_lr()[0],
               "seconds": round(time.time() - t_start, 1)}
        if not has_val:
            if (epoch + 1) % cfg.eval_every == 0 or epoch + 1 == cfg.epochs:
                print(f"[{cfg.name}] epoch {epoch + 1:3d} loss {row['train_loss']:.3f} {row['seconds']:.0f}s", flush=True)
        elif (epoch + 1) % cfg.eval_every == 0 or epoch + 1 == cfg.epochs:
            z = predict(model, val_ds, device, num_workers=cfg.num_workers)
            yv = val_ds.labels
            row["val_auc"] = binary_metrics(yv, z)["roc_auc"]
            row["val_loss"] = float(F.binary_cross_entropy_with_logits(
                torch.tensor(z, dtype=torch.float32), torch.tensor(yv, dtype=torch.float32)).item())
            better = row["val_auc"] > best["auc"] + 1e-4 or (
                abs(row["val_auc"] - best["auc"]) <= 1e-4 and row["val_loss"] < best["loss"])
            if better:
                best = {"auc": row["val_auc"], "loss": row["val_loss"], "epoch": epoch + 1}
                torch.save(model.state_dict(), out / "best.pt")
            print(f"[{cfg.name}] epoch {epoch + 1:3d} loss {row['train_loss']:.3f} "
                  f"val_auc {row['val_auc']:.3f} best {best['auc']:.3f}@{best['epoch']} {row['seconds']:.0f}s", flush=True)
        history.append(row)
        if best["epoch"] > 0 and epoch + 1 - best["epoch"] >= cfg.patience:
            break
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)

    if has_val:
        model.load_state_dict(torch.load(out / "best.pt", map_location=device))
        z_val = predict(model, val_ds, device, num_workers=cfg.num_workers)
        threshold = choose_threshold(val_ds.labels, z_val)
    else:                                            # fixed epochs: keep the last weights
        torch.save(model.state_dict(), out / "best.pt")
        best["epoch"] = len(history)
        z_val, threshold = None, 0.0
    z_test = predict(model, test_ds, device, num_workers=cfg.num_workers)
    result = {"run": cfg.name, "model": cfg.model, "view": cfg.view, "background": cfg.background,
              "seed": cfg.seed, "fold": cfg.fold,
              "parameters": count_parameters(model), "best_epoch": best["epoch"], "epochs_run": len(history),
              "minutes": round((time.time() - t_start) / 60, 1), "threshold": threshold,
              "val_auc": binary_metrics(val_ds.labels, z_val)["roc_auc"] if has_val else float("nan"),
              **binary_metrics(test_ds.labels, z_test, threshold)}
    preds = [pd.DataFrame({"rel_path": ds.rel_paths, "label": ds.labels.astype(int), "logit": z, "role": role,
                           "probe": "none"}) for ds, z, role in ((val_ds, z_val, "val"), (test_ds, z_test, "test"))
             if ds is not None]
    if cfg.view == "tube" and cfg.background not in PERSON_ONLY:
        for probe in ("background", "swap"):
            ds = CachedClipDataset(cache, parts["test"], train=False, probe=probe, **kw)
            z = predict(model, ds, device, num_workers=cfg.num_workers)
            result[f"{probe}_auc"] = binary_metrics(ds.labels, z)["roc_auc"]
            preds.append(pd.DataFrame({"rel_path": ds.rel_paths, "label": ds.labels.astype(int), "logit": z,
                                       "role": "test", "probe": probe}))
    pd.concat(preds).to_csv(out / "predictions.csv", index=False)
    result["config"] = asdict(cfg)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(f"[{cfg.name}] done: test auc {result['roc_auc']:.3f} bal_acc {result['balanced_accuracy']:.3f} "
          f"background {result.get('background_auc', float('nan')):.3f} swap {result.get('swap_auc', float('nan')):.3f} "
          f"({result['minutes']} min)", flush=True)
    return result


def benchmark(cfg: RunConfig, cache_dir, splits_path, steps: int = 12, device: str | None = None) -> dict:
    """Seconds per training step (data loading included) after two warm-up steps."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    parts = get_fold(load_splits(splits_path), cfg.seed, cfg.fold)
    ds = CachedClipDataset(ClipCache(cache_dir), parts["train"], train=True, view=cfg.view, t=cfg.t,
                           background=cfg.background, bg_swap_p=cfg.bg_swap_p)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True, num_workers=cfg.num_workers,
                        pin_memory=device.type == "cuda")
    model = build_model(cfg.model, **cfg.model_kwargs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = _scaler(device.type == "cuda")
    t0, n = None, 0
    it = iter(loader)
    for step in range(steps + 2):
        try:
            x, y, _ = next(it)
        except StopIteration:
            it = iter(loader)
            x, y, _ = next(it)
        if step == 2:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            loss = F.binary_cross_entropy_with_logits(model(x.to(device)).float(), y.to(device))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        n += step >= 2
    if device.type == "cuda":
        torch.cuda.synchronize()
    sec = (time.time() - t0) / max(n, 1)
    mem = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0
    return {"model": cfg.model, "view": cfg.view, "background": cfg.background, "sec_per_step": round(sec, 3),
            "steps_per_epoch": len(loader), "epochs": cfg.epochs,
            "est_minutes_per_run": round(sec * len(loader) * cfg.epochs * 1.15 / 60, 1),   # +15% for validation
            "parameters": count_parameters(model), "peak_gpu_mb": round(mem)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True, choices=list(DEFAULT_LR))
    p.add_argument("--view", default="tube", choices=["tube", "context"])
    p.add_argument("--background", default="swap", choices=list(BACKGROUNDS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--max-steps-per-epoch", type=int)
    p.add_argument("--rerun", action="store_true", help="train again even if result.json exists")
    a = p.parse_args(argv)
    for seed in a.seeds:
        for fold in a.folds:
            cfg = RunConfig(model=a.model, view=a.view, background=a.background, seed=seed, fold=fold, epochs=a.epochs, lr=a.lr,
                            num_workers=a.num_workers, max_steps_per_epoch=a.max_steps_per_epoch)
            if (Path(a.out) / cfg.name / "result.json").exists() and not a.rerun:
                print(f"[{cfg.name}] already done, skipped", flush=True)
                continue
            run(cfg, a.cache, a.splits, a.out)


if __name__ == "__main__":
    main()
