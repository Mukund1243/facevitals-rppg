"""One TCN training loop for every experiment (replaces the 4 copies in stage4/ablation).

Same model and optimiser as the deployed TCN (AdamW 1e-3, wd 1e-4, cosine, clip 2.0,
batch 16, 10 s windows / 1 s hop). Differences that make results honest:
  * the epoch is chosen on the VAL subjects only (test is never looked at here),
  * windows with < 90% face coverage are left out of training,
  * the checkpoint goes to experiments/_cache, never over data/stage4_all50.pt.
"""

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from experiments.common import evaluate, metrics
from experiments.common.losses_extra import ComboLoss
from stage4 import HOP, WINDOW, PhysicsGroundedTCN, _device, refined_bpm


@dataclass(frozen=True)
class TrainConfig:
    loss: dict = field(default_factory=lambda: {"base": "pearson"})
    seed: int = 0
    epochs: int = 80
    patience: int = 12
    min_delta: float = 0.01
    batch: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 2.0
    min_valid: float = metrics.COVERED_MIN_VALID


def make_windows(feature_paths: list[Path], min_valid: float) -> TensorDataset:
    xs, ys, hrs, motions = [], [], [], []
    for path in feature_paths:
        a = evaluate.load_features(path)
        fs = float(a["fs"])
        valid = a["valid"].astype(np.float64)
        for start in range(0, len(a["bvp"]) - WINDOW + 1, HOP):
            stop = start + WINDOW
            if valid[start:stop].mean() < min_valid:
                continue
            hr = refined_bpm(a["bvp"][start:stop], fs)
            if not np.isfinite(hr):
                continue
            xs.append(a["gated_features"][start:stop].T)
            ys.append(a["bvp"][start:stop])
            hrs.append(hr)
            motions.append(a["nose_motion_speed"][start:stop])
    if not xs:
        raise ValueError("no training windows")
    return TensorDataset(
        torch.tensor(np.stack(xs), dtype=torch.float32),
        torch.tensor(np.stack(ys), dtype=torch.float32),
        torch.tensor(np.array(hrs), dtype=torch.float32),
        torch.tensor(np.stack(motions), dtype=torch.float32),
    )


def val_mae(model, device, val_arrays: list[dict], groups: list[str] | None = None) -> tuple[float, dict]:
    """Raw window-HR MAE on the val clips -> (selection score, per-group MAE).

    groups=None: mean over clips (the original metric, used by E1/E2).
    groups (one label per clip): geometric mean of the per-group mean MAEs, so a 2x change
    on clean video counts as much as a 2x change on low light (E3 mixes groups whose MAEs
    differ ~30x; a plain mean would pick the epoch on low light alone).
    """
    model.eval()
    maes = []
    for arrays in val_arrays:
        fs = float(arrays["fs"])
        pred = evaluate.predict(model, device, arrays)
        est, ref = metrics.window_hr(pred, fs), metrics.window_hr(arrays["bvp"], fs)
        maes.append(metrics.hr_errors(est, ref)["mae"])
    if groups is None:
        return float(np.nanmean(maes)), {}
    per_group = {g: float(np.nanmean([m for m, k in zip(maes, groups) if k == g])) for g in sorted(set(groups))}
    logs = np.log(np.maximum(list(per_group.values()), 1e-3))
    return float(np.exp(np.nanmean(logs))), per_group


@torch.no_grad()
def eval_loss(model, device, loss_fn, data: TensorDataset, batch: int = 64) -> float:
    """Mean training loss on a fixed window set, model in eval mode (for loss curves only)."""
    model.eval()
    total = 0.0
    for x, y, hr, motion in DataLoader(data, batch_size=batch):
        loss, _ = loss_fn(model(x.to(device)), y.to(device), hr.to(device), motion.to(device))
        total += float(loss) * len(x)
    return total / len(data)


def train_model(train_paths: list[Path], val_paths: list[Path], cfg: TrainConfig, ckpt: Path,
                val_groups: list[str] | None = None, init: Path | None = None,
                loss_sets: dict[str, list[Path]] | None = None) -> dict:
    """init: warm-start from a saved state dict (strict: architecture must match).
    loss_sets: optional {name: clips}; the loss on each is logged per epoch (never used for selection)."""
    if not val_paths:
        raise ValueError("no val clips: epoch selection is impossible")
    if val_groups is not None and len(val_groups) != len(val_paths):
        raise ValueError(f"{len(val_groups)} val group labels for {len(val_paths)} val clips")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = _device()
    data = make_windows(train_paths, cfg.min_valid)
    loader = DataLoader(data, batch_size=cfg.batch, shuffle=True,
                        generator=torch.Generator().manual_seed(cfg.seed))
    val_arrays = [evaluate.load_features(p) for p in val_paths]
    loss_data = {k: make_windows(v, cfg.min_valid) for k, v in (loss_sets or {}).items()}

    model = PhysicsGroundedTCN()
    if init is not None:
        model.load_state_dict(torch.load(init, map_location="cpu"), strict=True)
    model = model.to(device)
    loss_fn = ComboLoss(cfg.loss).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best, best_state, best_epoch, stale, history = float("inf"), None, 0, 0, []
    start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total = 0.0
        for x, y, hr, motion in loader:
            x, y, hr, motion = x.to(device), y.to(device), hr.to(device), motion.to(device)
            loss, _ = loss_fn(model(x), y, hr, motion)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            total += float(loss.detach()) * len(x)
        scheduler.step()
        score, per_group = val_mae(model, device, val_arrays, val_groups)
        history.append({"epoch": epoch, "train_loss": total / len(data), "val_mae": score,
                        **({"val_groups": per_group} if per_group else {}),
                        **({"val_loss": {k: eval_loss(model, device, loss_fn, d) for k, d in loss_data.items()}}
                           if loss_data else {})})
        if score < best - cfg.min_delta:
            best, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg.patience:
                break

    if best_state is None:
        raise RuntimeError(f"no finite val MAE in {len(history)} epochs (diverged?)")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt)
    return {
        "config": asdict(cfg),
        "device": str(device),
        "train_windows": len(data),
        "train_clips": len(train_paths),
        "val_clips": len(val_paths),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "val_mae": best,
        "val_groups": history[best_epoch - 1].get("val_groups", {}),
        "seconds": round(time.time() - start, 1),
        "checkpoint": str(ckpt),
        "init": str(init) if init else None,
        "history": history,
    }


