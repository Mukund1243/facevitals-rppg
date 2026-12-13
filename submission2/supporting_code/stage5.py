"""Stage 5: Quality-Gated 2-State Kalman Tracker & Graceful Degradation.

Implements Section 3.5 / Component 5 of the FaceVitals Architecture Guide:
  - 4096-point zero-padded FFT with 3-point parabolic log-spectrum peak interpolation (Eq. 41-43)
  - Instantaneous Spectral Signal Quality Index SQI_t within +/-0.15 Hz of peak (Eq. 46)
  - 2-state linear Kalman filter x_t = [HR_t, dHR_t/dt]^T with CWNA process noise Q (Eq. 44-45)
  - Dynamic measurement noise covariance R_t = R_base * exp(kappa * (1 - SQI_t)) (Eq. 46)
  - Graceful degradation protocol (Section 3.5.4):
      1. If TCN SQI_t < sqi_threshold, fall back to localized POS projection if POS has higher SQI.
      2. If SQI remains < sqi_threshold for > 3 consecutive seconds, coast on state prior and
         assert FLAG_POOR_SIGNAL_ABORT.
"""

import json
from pathlib import Path

import numpy as np
import torch

from stage4 import (
    FEATURE_DIR,
    HOP,
    WINDOW,
    PhysicsGroundedTCN,
    _device,
    refined_bpm,
)

ROOT = Path(__file__).resolve().parent
ALL50_MODEL = ROOT / "data" / "stage4_all50.pt"
ALL50_JSON = ROOT / "data" / "stage4_all50.json"
STAGE5_JSON = ROOT / "data" / "stage5_kalman_results.json"


class QualityGatedKalmanTracker:
    """2-state quality-gated Kalman filter for instantaneous heart-rate tracking."""

    def __init__(
        self,
        fs: float = 30.0,
        dt: float = 1.0,
        r_base: float = 0.05,
        kappa: float = 5.0,
        q_accel: float = 6.0,
        sqi_threshold: float = 0.20,
        degrade_patience_sec: float = 3.0,
    ):
        self.fs = fs
        self.dt = dt
        self.r_base = r_base
        self.kappa = kappa
        self.q_accel = q_accel
        self.sqi_threshold = sqi_threshold
        self.degrade_limit = max(1, int(round(degrade_patience_sec / dt)))
        self.reset()

    def reset(self, init_hr: float | None = None):
        self.initialized = init_hr is not None
        self.x = np.array([init_hr if init_hr is not None else 72.0, 0.0], dtype=np.float64)
        self.P = np.diag([4.0, 1.0]).astype(np.float64)
        # Damped kinematic transition prevents unbounded velocity overshoot on HR reversals
        self.F = np.array([[1.0, 0.25 * self.dt], [0.0, 0.40]], dtype=np.float64)
        self.H = np.array([[1.0, 0.0]], dtype=np.float64)
        self.Q = self.q_accel * np.array(
            [
                [(self.dt**3) / 3.0, (self.dt**2) / 2.0],
                [(self.dt**2) / 2.0, self.dt],
            ],
            dtype=np.float64,
        )
        self.low_sqi_streak = 0

    def _parabolic_refine(self, fft_spec: np.ndarray, freqs: np.ndarray, k_max: int, n_fft: int) -> float:
        if 0 < k_max < len(fft_spec) - 1:
            ln_l = np.log(fft_spec[k_max - 1] + 1e-12)
            ln_c = np.log(fft_spec[k_max] + 1e-12)
            ln_r = np.log(fft_spec[k_max + 1] + 1e-12)
            denom = ln_l - 2.0 * ln_c + ln_r
            delta = 0.0 if abs(denom) < 1e-12 else 0.5 * (ln_l - ln_r) / denom
            delta = float(np.clip(delta, -0.5, 0.5))
        else:
            delta = 0.0
        return float((freqs[k_max] + delta * (self.fs / n_fft)) * 60.0)

    def extract_refined_hr(
        self,
        bvp_window: np.ndarray,
        fallback_pos_window: np.ndarray | None = None,
        prior_hr: float | None = None,
    ) -> tuple[float, float, str]:
        """4096-point zero-padded FFT + 3-point parabolic log-magnitude refinement + SQI."""
        n_fft = 4096
        centered = bvp_window - np.mean(bvp_window)
        if np.std(centered) < 1e-8:
            return float(self.x[0]), 0.0, "coast"

        hann = np.hanning(len(centered))
        sig_norm = centered / (np.std(centered) + 1e-8)
        fft_tcn = np.abs(np.fft.rfft(sig_norm * hann, n=n_fft))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / self.fs)

        band_mask = (freqs >= 0.7) & (freqs <= 3.0)
        band_indices = np.where(band_mask)[0]
        df = self.fs / n_fft
        half_bins = max(3, int(round(0.15 / df)))

        def _peak_and_sqi(spec: np.ndarray) -> tuple[int, float, float]:
            k = int(band_indices[int(np.argmax(spec[band_indices]))])
            hr = self._parabolic_refine(spec, freqs, k, n_fft)
            # Eq. 46: energy within +/- 0.15 Hz around peak divided by total in-band energy
            lo = max(int(band_indices[0]), k - half_bins)
            hi = min(int(band_indices[-1]) + 1, k + half_bins + 1)
            p_energy = float(np.sum(spec[lo:hi] ** 2))
            tot_energy = float(np.sum(spec[band_mask] ** 2)) + 1e-12
            return k, hr, float(np.clip(p_energy / tot_energy, 0.0, 1.0))

        _, hr_tcn, sqi_tcn = _peak_and_sqi(fft_tcn)
        source = "tcn"

        if fallback_pos_window is not None:
            pos_c = fallback_pos_window - np.mean(fallback_pos_window)
            if np.std(pos_c) > 1e-8:
                pos_norm = pos_c / (np.std(pos_c) + 1e-8)
                fft_pos = np.abs(np.fft.rfft(pos_norm * hann, n=n_fft))
                _, hr_pos, sqi_pos = _peak_and_sqi(fft_pos)

                # Section 3.5.4 Graceful degradation:
                # 1) Hard fallback if TCN SQI drops below threshold (0.20) and POS is cleaner
                if sqi_tcn < self.sqi_threshold and sqi_pos > sqi_tcn:
                    if prior_hr is None or abs(hr_pos - prior_hr) <= 18.0:
                        return hr_pos, sqi_pos, "pos_fallback"

                # 2) Kinematic-consistent spectral fusion when TCN & POS disagree on moderate SQI (< 0.70)
                if abs(hr_tcn - hr_pos) > 6.0 and sqi_tcn < 0.70:
                    fft_fused = sqi_tcn * (
                        fft_tcn / (np.max(fft_tcn[band_mask]) + 1e-12)
                    ) + sqi_pos * (
                        fft_pos / (np.max(fft_pos[band_mask]) + 1e-12)
                    )
                    if prior_hr is not None and abs(hr_tcn - prior_hr) > 8.5:
                        near_mask = band_mask & (np.abs(freqs * 60.0 - prior_hr) <= 10.0)
                        near_idx = np.where(near_mask)[0]
                        if len(near_idx) > 0:
                            k_f = int(near_idx[int(np.argmax(fft_fused[near_idx]))])
                            hr_fused = self._parabolic_refine(fft_fused, freqs, k_f, n_fft)
                            return hr_fused, max(sqi_tcn, sqi_pos), "tcn_pos_fused"
                    _, hr_fused, sqi_fused = _peak_and_sqi(fft_fused)
                    if prior_hr is None or abs(hr_fused - prior_hr) <= 10.0:
                        return hr_fused, max(sqi_tcn, sqi_pos, sqi_fused), "tcn_pos_fused"

        return hr_tcn, sqi_tcn, source

    def update(
        self,
        bvp_window: np.ndarray,
        fallback_pos_window: np.ndarray | None = None,
    ) -> dict:
        raw_hr, raw_sqi, _ = self.extract_refined_hr(bvp_window, fallback_pos_window=None)
        prior_hr = float((self.F @ self.x)[0]) if self.initialized else None
        hr_meas, sqi, source = self.extract_refined_hr(
            bvp_window, fallback_pos_window=fallback_pos_window, prior_hr=prior_hr
        )

        if not self.initialized:
            self.x = np.array([hr_meas, 0.0], dtype=np.float64)
            self.initialized = True

        # 1. State prior prediction
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q

        # Track consecutive low-SQI windows for graceful degradation step 3
        if sqi < self.sqi_threshold:
            self.low_sqi_streak += 1
        else:
            self.low_sqi_streak = 0

        flag_abort = self.low_sqi_streak >= self.degrade_limit

        # 2. Dynamic measurement noise covariance (Eq. 46)
        y_residual = hr_meas - (self.H @ x_pred)[0]
        R_t = self.r_base * np.exp(self.kappa * (1.0 - sqi))

        if flag_abort:
            # Coast on kinematic state prior when signal is unrecoverable
            self.x = x_pred
            self.P = P_pred
            kalman_gain = 0.0
            source = "prior_coast"
        else:
            # 3. Measurement update
            S_cov = (self.H @ P_pred @ self.H.T)[0, 0] + R_t
            K = (P_pred @ self.H.T) / S_cov
            self.x = x_pred + K.flatten() * y_residual
            self.P = (np.eye(2) - K @ self.H) @ P_pred
            kalman_gain = float(K[0, 0])

        return {
            "filtered_hr": float(self.x[0]),
            "hr_velocity": float(self.x[1]),
            "raw_meas_hr": float(raw_hr),
            "signal_quality": float(raw_sqi),
            "kalman_gain": kalman_gain,
            "source": source,
            "flag_poor_signal_abort": bool(flag_abort),
        }


def evaluate_with_kalman(model, npz_path: Path, device: torch.device) -> dict:
    data = np.load(npz_path)
    feat = data["gated_features"] if "gated_features" in data.files else data["features"]
    gated_pos = data["gated_pos"] if "gated_pos" in data.files else None
    target_bvp = data["bvp"]
    fs = float(data["fs"])

    x_tensor = torch.tensor(feat.T[None], dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        pred_bvp = model(x_tensor)[0].cpu().numpy()

    tracker = QualityGatedKalmanTracker(fs=fs, dt=HOP / fs)

    raw_ests, kf_ests, ref_hrs, sqis = [], [], [], []
    for start in range(0, len(pred_bvp) - WINDOW + 1, HOP):
        stop = start + WINDOW
        pos_win = gated_pos[start:stop] if gated_pos is not None else None
        out = tracker.update(pred_bvp[start:stop], fallback_pos_window=pos_win)
        raw_ests.append(out["raw_meas_hr"])
        kf_ests.append(out["filtered_hr"])
        sqis.append(out["signal_quality"])
        ref_hrs.append(refined_bpm(target_bvp[start:stop], fs))

    raw_ests = np.asarray(raw_ests)
    kf_ests = np.asarray(kf_ests)
    ref_hrs = np.asarray(ref_hrs)

    def _stats(est, ref):
        err = est - ref
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        r = 0.0 if (np.std(est) < 1e-8 or np.std(ref) < 1e-8) else float(np.corrcoef(est, ref)[0, 1])
        return mae, rmse, r

    raw_mae, raw_rmse, raw_r = _stats(raw_ests, ref_hrs)
    kf_mae, kf_rmse, kf_r = _stats(kf_ests, ref_hrs)

    return {
        "raw_mae": raw_mae,
        "raw_rmse": raw_rmse,
        "raw_r": raw_r,
        "kalman_mae": kf_mae,
        "kalman_rmse": kf_rmse,
        "kalman_r": kf_r,
        "mean_sqi": float(np.mean(sqis)),
        "kalman_median_bpm": float(np.median(kf_ests)),
        "reference_median_bpm": float(np.median(ref_hrs)),
    }


def run_stage5():
    device = _device()
    model = PhysicsGroundedTCN().to(device)
    model.load_state_dict(torch.load(ALL50_MODEL, map_location=device))

    split_info = json.loads(ALL50_JSON.read_text())
    val_labels = split_info["val_labels"]

    per_clip = {}
    print(f"=== Stage 5 Quality-Gated Kalman Tracker on {len(val_labels)} Held-Out Videos ===")
    print(
        f"{'Subject':14s} | {'Raw MAE':>7s} -> {'KF MAE':>7s} | "
        f"{'Raw RMSE':>8s} -> {'KF RMSE':>7s} | {'Raw r':>6s} -> {'KF r':>6s} | {'SQI':>5s} | {'Est / Ref BPM'}"
    )
    print("-" * 96)

    for label in val_labels:
        res = evaluate_with_kalman(model, FEATURE_DIR / f"{label}.npz", device)
        per_clip[label] = res
        print(
            f"{label:14s} | {res['raw_mae']:7.2f} -> {res['kalman_mae']:7.2f} | "
            f"{res['raw_rmse']:8.2f} -> {res['kalman_rmse']:7.2f} | "
            f"{res['raw_r']:+6.3f} -> {res['kalman_r']:+6.3f} | "
            f"{res['mean_sqi']:5.2f} | {res['kalman_median_bpm']:5.1f} / {res['reference_median_bpm']:5.1f}"
        )

    summary = {
        "raw_mean_mae": float(np.mean([m["raw_mae"] for m in per_clip.values()])),
        "raw_mean_rmse": float(np.mean([m["raw_rmse"] for m in per_clip.values()])),
        "raw_mean_r": float(np.mean([m["raw_r"] for m in per_clip.values()])),
        "kalman_mean_mae": float(np.mean([m["kalman_mae"] for m in per_clip.values()])),
        "kalman_mean_rmse": float(np.mean([m["kalman_rmse"] for m in per_clip.values()])),
        "kalman_mean_r": float(np.mean([m["kalman_r"] for m in per_clip.values()])),
        "per_clip": per_clip,
    }
    print("-" * 96)
    print(
        f"{'10-Val Mean':14s} | {summary['raw_mean_mae']:7.2f} -> {summary['kalman_mean_mae']:7.2f} | "
        f"{summary['raw_mean_rmse']:8.2f} -> {summary['kalman_mean_rmse']:7.2f} | "
        f"{summary['raw_mean_r']:+6.3f} -> {summary['kalman_mean_r']:+6.3f}"
    )

    STAGE5_JSON.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_stage5()
