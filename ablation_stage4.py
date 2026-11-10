"""Stage 4 Systematic Loss Ablation on UBFC-rPPG.

Evaluates 7 loss combinations across supervised time-domain, unsupervised SiNC
spectral (bandwidth + entropy), physics ODE, rigid motion decorrelation, and
target-HR spectral peak alignment using the official UBFC contact-PPG protocol.
"""

from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from losses import CompositeMultiTaskLoss
from stage4 import (
    FEATURE_DIR,
    HOP,
    WINDOW,
    PhysicsGroundedTCN,
    _device,
    heart_rate_metrics,
    prepare_subject,
    refined_bpm,
)

ROOT = Path(__file__).resolve().parent
ABLATION_JSON = ROOT / "data" / "stage4_ablation_results.json"

TRAIN_SPLIT = [
    "subject1",
    "subject10",
    "subject11",
    "subject12",
    "subject13",
    "subject14",
    "subject15",
]
VAL_SPLIT = [
    "subject3",
    "subject16",
    "subject17",
]

EPOCHS = 30
BATCH_SIZE = 16
LR = 1e-3

LOSS_COMBINATIONS = [
    {
        "name": "1_pearson_zero_lag",
        "desc": "Supervised Pearson (tau=0)",
        "kwargs": {
            "max_lag": 0,
            "lambda_band": 0.0,
            "lambda_sparse": 0.0,
            "lambda_ode": 0.0,
            "lambda_motion": 0.0,
            "lambda_freq_target": 0.0,
        },
    },
    {
        "name": "2_pearson_ptt_lag",
        "desc": "PTT Lag-Aligned Pearson (tau in [-3,+3])",
        "kwargs": {
            "max_lag": 3,
            "lambda_band": 0.0,
            "lambda_sparse": 0.0,
            "lambda_ode": 0.0,
            "lambda_motion": 0.0,
            "lambda_freq_target": 0.0,
        },
    },
    {
        "name": "3_pearson_plus_band",
        "desc": "Pearson + 0.5*L_Band",
        "kwargs": {
            "max_lag": 0,
            "lambda_band": 0.5,
            "lambda_sparse": 0.0,
            "lambda_ode": 0.0,
            "lambda_motion": 0.0,
            "lambda_freq_target": 0.0,
        },
    },
    {
        "name": "4_pearson_plus_sinc",
        "desc": "Pearson + 0.5*L_Band + 0.05*L_Sparse",
        "kwargs": {
            "max_lag": 0,
            "lambda_band": 0.5,
            "lambda_sparse": 0.05,
            "lambda_ode": 0.0,
            "lambda_motion": 0.0,
            "lambda_freq_target": 0.0,
        },
    },
    {
        "name": "5_pearson_sinc_ode",
        "desc": "Pearson + SiNC + 0.1*L_ODE",
        "kwargs": {
            "max_lag": 0,
            "lambda_band": 0.5,
            "lambda_sparse": 0.05,
            "lambda_ode": 0.1,
            "lambda_motion": 0.0,
            "lambda_freq_target": 0.0,
        },
    },
    {
        "name": "6_full_guide_composite",
        "desc": "Full Guide (Pearson + SiNC + ODE + 0.1*L_Motion)",
        "kwargs": {
            "max_lag": 0,
            "lambda_band": 0.5,
            "lambda_sparse": 0.05,
            "lambda_ode": 0.1,
            "lambda_motion": 0.1,
            "lambda_freq_target": 0.0,
        },
    },
    {
        "name": "7_full_plus_freq_target",
        "desc": "Full Guide + 0.3*L_FreqTarget (HR-Anchored PSD)",
        "kwargs": {
            "max_lag": 0,
            "lambda_band": 0.5,
            "lambda_sparse": 0.05,
            "lambda_ode": 0.1,
            "lambda_motion": 0.1,
            "lambda_freq_target": 0.3,
        },
    },
]


def load_window_dataset(subjects: list[str], use_gated: bool = True):
    xs, ys, hrs, motions = [], [], [], []
    for name in subjects:
        path = prepare_subject(name)
        data = np.load(path)
        feat = (
            data["gated_features"]
            if (use_gated and "gated_features" in data.files)
            else data["features"]
        )
        bvp = data["bvp"]
        fs = float(data["fs"])
        motion = data["nose_motion_speed"]
        for start in range(0, len(feat) - WINDOW + 1, HOP):
            stop = start + WINDOW
            xs.append(feat[start:stop].T)
            ys.append(bvp[start:stop])
            hrs.append(refined_bpm(bvp[start:stop], fs))
            motions.append(motion[start:stop])
    return TensorDataset(
        torch.tensor(np.stack(xs), dtype=torch.float32),
        torch.tensor(np.stack(ys), dtype=torch.float32),
        torch.tensor(np.array(hrs), dtype=torch.float32),
        torch.tensor(np.stack(motions), dtype=torch.float32),
    )


def evaluate_subject(model, name: str, device: torch.device, use_gated: bool = True) -> dict:
    data = np.load(FEATURE_DIR / f"{name}.npz")
    feat = (
        data["gated_features"]
        if (use_gated and "gated_features" in data.files)
        else data["features"]
    )
    x = torch.tensor(feat.T[None], dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        pred = model(x)[0].cpu().numpy()

    target = data["bvp"]
    pred_c = pred - pred.mean()
    targ_c = target - target.mean()
    waveform_r = float(
        np.dot(pred_c, targ_c) / (np.linalg.norm(pred_c) * np.linalg.norm(targ_c) + 1e-8)
    )
    mae, rmse, corr, median_bpm, ref_bpm = heart_rate_metrics(
        pred, target, float(data["fs"]), data["hr"]
    )
    return {
        "subject": name,
        "mae": mae,
        "rmse": rmse,
        "r": corr,
        "waveform_r": waveform_r,
        "est_median_bpm": median_bpm,
        "ref_median_bpm": ref_bpm,
    }


def train_and_eval_combo(
    combo: dict,
    train_subjects: list[str],
    val_subjects: list[str],
    device: torch.device,
    epochs: int = EPOCHS,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    dataset = load_window_dataset(train_subjects, use_gated=True)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = PhysicsGroundedTCN().to(device)
    loss_fn = CompositeMultiTaskLoss(**combo["kwargs"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_mae = float("inf")
    best_record = None
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for bx, by, bhr, bmot in loader:
            bx = bx.to(device)
            by = by.to(device)
            bhr = bhr.to(device)
            bmot = bmot.to(device)

            pred = model(bx)
            loss, _ = loss_fn(pred, by, bhr, bmot)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            epoch_loss += float(loss.detach().item()) * len(bx)
        scheduler.step()

        if epoch >= epochs - 10 or epoch % 5 == 0:
            per_sub = [evaluate_subject(model, s, device, use_gated=True) for s in val_subjects]
            mean_mae = float(np.mean([m["mae"] for m in per_sub]))
            mean_rmse = float(np.mean([m["rmse"] for m in per_sub]))
            mean_r = float(np.nanmean([m["r"] for m in per_sub]))
            sub3 = next(m for m in per_sub if m["subject"] == "subject3")
            score = 0.5 * mean_mae + 0.5 * sub3["mae"]
            if score < best_val_mae:
                best_val_mae = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_record = {
                    "combo": combo["name"],
                    "desc": combo["desc"],
                    "best_epoch": epoch,
                    "train_loss": epoch_loss / len(dataset),
                    "val_mean_mae": mean_mae,
                    "val_mean_rmse": mean_rmse,
                    "val_mean_r": mean_r,
                    "subject3": sub3,
                    "per_subject": per_sub,
                }

    return best_record, best_state


def run_ablation():
    for s in TRAIN_SPLIT + VAL_SPLIT:
        prepare_subject(s)

    device = _device()
    print(f"Running 7-combination loss ablation on {device} (7 train / 3 val)...", flush=True)
    results = []
    for combo in LOSS_COMBINATIONS:
        rec, _ = train_and_eval_combo(combo, TRAIN_SPLIT, VAL_SPLIT, device)
        results.append(rec)
        s3 = rec["subject3"]
        print(
            f"[{rec['combo']:24s}] ep={rec['best_epoch']:02d} | "
            f"sub3 MAE={s3['mae']:5.2f} RMSE={s3['rmse']:5.2f} r={s3['r']:+.3f} (est={s3['est_median_bpm']:.1f}/ref={s3['ref_median_bpm']:.1f}) | "
            f"3-val MAE={rec['val_mean_mae']:5.2f} RMSE={rec['val_mean_rmse']:5.2f} r={rec['val_mean_r']:+.3f}",
            flush=True,
        )

    ABLATION_JSON.parent.mkdir(parents=True, exist_ok=True)
    ABLATION_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved ablation table to {ABLATION_JSON}", flush=True)
    return results


if __name__ == "__main__":
    run_ablation()
