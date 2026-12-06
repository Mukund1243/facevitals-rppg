"""Stages 2-5 for every ready face in one batch.

The POS preprocessor, spectral gate, TCN, and Kalman tracker are the trained
single-face stages. They are imported unchanged so the checkpoint stays
compatible. Each face brings its own 10 s buffer and its own Kalman state.
Nothing is retrained.
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage2 import LocalPOSPreprocessor
from stage4 import WINDOW, PhysicsGroundedTCN, _compute_gated_and_motion, _device
from stage5 import QualityGatedKalmanTracker

FS = 30.0
WARMUP_SEC = WINDOW / FS + 1.6
DEFAULT_CHECKPOINT = (
    ROOT / "experiments" / "_cache" / "checkpoints" / "e04_loss_sweep" / "pair:dpearson+motion__s1.pt"
)
KALMAN = {
    "r_base": 0.05,
    "kappa": 5.0,
    "q_accel": 20.0,
    "sqi_threshold": 0.30,
    "degrade_patience_sec": 3.0,
}


class BatchedMultiFaceEstimator:
    """Turn each track buffer into a heart rate with one joint TCN forward pass."""

    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT, hop_dt: float = 1.0):
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"TCN checkpoint not found: {checkpoint}")
        self.device = _device()
        self.model = PhysicsGroundedTCN().to(self.device)
        self.model.load_state_dict(torch.load(checkpoint, map_location=self.device, weights_only=True))
        self.model.eval()
        self.pre = LocalPOSPreprocessor(target_fs=FS)
        self.hop_dt = hop_dt
        self.checkpoint = checkpoint

    def _window(self, times, rgb, nose):
        if len(times) < 8 or float(times[-1] - times[0]) < WARMUP_SEC:
            return None
        _, rgb_u = self.pre.resample(times, rgb)
        _, nose_u = self.pre.resample(times, nose)
        features, _, pos = self.pre.compute_local_pos(rgb_u, causal=True)
        if len(features) < WINDOW:
            return None
        gated, gated_pos, _, _ = _compute_gated_and_motion(
            {
                "features": features,
                "pos": pos,
                "nose_xy": nose_u,
                "fs": FS,
            }
        )
        return gated[-WINDOW:], gated_pos[-WINDOW:]

    def estimate(self, tracks) -> dict[int, dict]:
        ready = []
        features = []
        pulses = []
        for track in tracks:
            if len(track.buffer) < 8:
                continue
            times, rgb, nose = track.arrays()
            window = self._window(times, rgb, nose)
            if window is None:
                continue
            ready.append(track)
            features.append(np.asarray(window[0], dtype=np.float32).T)
            pulses.append(np.asarray(window[1], dtype=np.float64))
        if not ready:
            return {}

        batch = torch.tensor(np.stack(features), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            predicted = self.model(batch).detach().cpu().numpy()
        if predicted.ndim == 1:
            predicted = predicted[None, :]

        results = {}
        for track, bvp, pos in zip(ready, predicted, pulses):
            if track.hr_tracker is None:
                track.hr_tracker = QualityGatedKalmanTracker(fs=FS, dt=self.hop_dt, **KALMAN)
            update = track.hr_tracker.update(bvp, fallback_pos_window=pos)
            update["track_id"] = track.track_id
            update["is_target"] = track.is_target
            track.last_result = update
            results[track.track_id] = update
        return results
