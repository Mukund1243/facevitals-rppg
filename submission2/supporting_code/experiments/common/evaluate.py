"""Evaluate a TCN (and the no-learning POS reference) on cached clip features.

Per clip it returns one row per 10 s window with three HR estimates:
  tcn     raw FFT HR of the TCN pulse          (== stage4.evaluate)
  tcn_kf  stage-5 quality-gated Kalman output  (== stage5.evaluate_with_kalman)
  pos     raw FFT HR of the gated POS pulse     (no learning)
"""

from pathlib import Path

import numpy as np
import torch

from experiments.common import metrics, paths
from stage4 import HOP, WINDOW, PhysicsGroundedTCN, _device, refined_bpm
from stage5 import QualityGatedKalmanTracker

METHODS = ("tcn", "tcn_kf", "pos")
# Contact-reference quality gate: stage-5 SQI of the contact PPG window. UBFC/PURE oximeter
# windows are almost never below it (0-1%); UBFC-Phys wrist-BVP during speech/arithmetic is (73%).
REF_SQI_MIN = 0.5


def load_tcn(checkpoint: Path = paths.EXISTING_TCN, device: torch.device | None = None):
    device = device or _device()
    model = PhysicsGroundedTCN().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    return model, device


def load_features(path: Path) -> dict:
    data = np.load(path)
    arrays = {key: data[key] for key in data.files if key != "meta"}
    if "valid" not in arrays:  # original clean cache: every frame had a face
        arrays["valid"] = np.ones(len(arrays["bvp"]), dtype=bool)
    return arrays


def predict(model, device, arrays: dict) -> np.ndarray:
    x = torch.tensor(arrays["gated_features"].T[None], dtype=torch.float32, device=device)
    with torch.no_grad():
        return model(x)[0].cpu().numpy()


def evaluate_clip(model, device, arrays: dict) -> tuple[dict, list[dict]]:
    return evaluate_pulse(predict(model, device, arrays), arrays)


def evaluate_pulse(prediction: np.ndarray, arrays: dict, fallback: np.ndarray | None = None) -> tuple[dict, list[dict]]:
    """Score any 30 Hz pulse signal (TCN output or a training-free method) on one clip.
    The "tcn"/"tcn_kf" keys hold that signal's raw and Kalman HR; fallback (default: gated POS)
    is what the Kalman tracker falls back to on low-quality windows."""
    fs = float(arrays["fs"])
    bvp, gated_pos, valid = arrays["bvp"], arrays["gated_pos"], arrays["valid"]
    fallback = gated_pos if fallback is None else fallback
    tracker = QualityGatedKalmanTracker(fs=fs, dt=HOP / fs)
    reference_quality = QualityGatedKalmanTracker(fs=fs)  # stateless use: SQI of the contact PPG
    valid_frac = metrics.window_valid_fraction(valid)

    rows = []
    for k, start in enumerate(metrics.window_starts(len(prediction))):
        stop = start + WINDOW
        kalman = tracker.update(prediction[start:stop], fallback_pos_window=fallback[start:stop])
        ref = refined_bpm(bvp[start:stop], fs)
        rows.append({
            "window": k,
            "start_s": start / fs,
            "ref": ref,
            "tcn": kalman["raw_meas_hr"],
            "tcn_kf": kalman["filtered_hr"],
            "pos": refined_bpm(gated_pos[start:stop], fs),
            "sqi": kalman["signal_quality"],
            "ref_sqi": reference_quality.extract_refined_hr(bvp[start:stop])[1],
            "snr_tcn": metrics.snr_db(prediction[start:stop], ref, fs),
            "valid_frac": float(valid_frac[k]),
            "covered": bool(valid_frac[k] >= metrics.COVERED_MIN_VALID),
        })

    summary = {"waveform_r": metrics.waveform_r(prediction, bvp), "windows": len(rows)}
    ref = np.array([r["ref"] for r in rows])
    for method in METHODS:
        est = np.array([r[method] for r in rows])
        for key, value in metrics.hr_errors(est, ref).items():
            summary[f"{method}_{key}"] = value
    summary["coverage"] = float(np.mean([r["covered"] for r in rows])) if rows else 0.0
    summary["sqi_mean"] = float(np.mean([r["sqi"] for r in rows])) if rows else 0.0
    summary["snr_tcn"] = float(np.nanmean([r["snr_tcn"] for r in rows])) if rows else float("nan")
    return summary, rows


def summarize_set(clip_summaries: list[dict], window_rows: list[dict], methods: tuple = METHODS) -> dict:
    """Set-level numbers: clip-mean MAE/RMSE/MAPE (as in the original reports) plus
    pooled-window Pearson r and Bland-Altman, for every method."""
    out = {"clips": len(clip_summaries), "windows": len(window_rows)}
    if not clip_summaries:
        return out
    ref = np.array([r["ref"] for r in window_rows])
    covered = np.array([r["covered"] for r in window_rows])
    ref_ok = np.array([r["ref_sqi"] >= REF_SQI_MIN for r in window_rows])
    out["ref_ok_share"] = float(np.mean(ref_ok)) if len(ref_ok) else 0.0
    for method in methods:
        for key in ("mae", "rmse", "mape"):
            out[f"{method}_{key}"] = float(np.nanmean([c[f"{method}_{key}"] for c in clip_summaries]))
        est = np.array([r[method] for r in window_rows])
        pooled = metrics.hr_errors(est, ref)
        for key in ("r", "ba_bias", "ba_loa_low", "ba_loa_high"):
            out[f"{method}_{key}"] = pooled[key]
        out[f"{method}_mae_covered"] = metrics.hr_errors(est[covered], ref[covered])["mae"]
        out[f"{method}_mae_ref_ok"] = metrics.hr_errors(est[ref_ok], ref[ref_ok])["mae"]
    out["waveform_r"] = float(np.nanmean([c["waveform_r"] for c in clip_summaries]))
    out["snr_tcn"] = float(np.nanmean([c["snr_tcn"] for c in clip_summaries]))
    out["coverage"] = float(np.mean(covered)) if len(covered) else 0.0
    return out
