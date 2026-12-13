"""Training-free rPPG methods on the cached Stage-2 features (no video decode, no learning).

Input: the clip's `features` array, (T, 28) = 7 face regions x [R, G, B, POS], where R, G, B are
already AC/DC normalised (value / 1.6 s rolling mean - 1, stage2.LocalPOSPreprocessor) and a region
Stage 1 muted is all zeros. Every method maps a (T, 3) normalised RGB trace to a (T,) pulse.

Methods (standard formulations; windowed ones use 1.6 s Hann overlap-add, the POS window of stage2):
  GREEN  g                                        (Verkruysse 2008)
  LUMA   0.299 r + 0.587 g + 0.114 b              (BT.601 luma weights on the normalised channels)
  CHROM  X - (sd X / sd Y) Y, X = 3r - 2g, Y = 1.5r + g - 1.5b, band-passed first (de Haan 2013)
  POS    the stage-2 POS channel already in the features (Wang 2017)
  PBV    blood-volume-signature projection (de Haan & van Leest 2014)
  LGI    projection orthogonal to the first singular vector, 2nd channel (Pilz 2018)
  OMIT   projection orthogonal to the first QR basis vector, 2nd channel (Casado 2023)

Region combination:
  gated   each region's pulse, weighted by the Stage-3 spectral-purity gate (as gated_pos is)
  pooled  mean normalised RGB over the unmuted regions first (one large ROI), then the method
"""

import numpy as np
from scipy.signal import butter, filtfilt

from stage4 import _compute_gated_and_motion

REGIONS = 7
WIN_SEC = 1.6
BAND_HZ = (0.7, 3.0)
METHODS = ("GREEN", "LUMA", "CHROM", "POS", "PBV", "LGI", "OMIT")
COMBINES = ("gated", "pooled")
LUMA_W = np.array([0.299, 0.587, 0.114])


def _bandpass(x: np.ndarray, fs: float) -> np.ndarray:
    b, a = butter(3, [BAND_HZ[0] / (fs / 2), BAND_HZ[1] / (fs / 2)], "band")
    return filtfilt(b, a, x, axis=0)


def _overlap_add(rgb: np.ndarray, fs: float, fn) -> np.ndarray:
    """Apply fn((L, 3) window) -> (L,) on 50%-overlapping Hann windows and sum."""
    n, win = len(rgb), max(4, int(round(WIN_SEC * fs)))
    # ponytail: the last < win/2 samples get no window (stay 0); pad the clip if end-of-clip windows matter
    out, taper = np.zeros(n), np.hanning(win)
    for s in range(0, max(1, n - win + 1), win // 2):
        seg = rgb[s:s + win] - rgb[s:s + win].mean(0)
        if np.abs(seg).max() < 1e-9:
            continue
        p = fn(seg)
        out[s:s + win] += taper[:len(p)] * (p - p.mean())
    return out


def _chrom(seg):
    x, y = 3 * seg[:, 0] - 2 * seg[:, 1], 1.5 * seg[:, 0] + seg[:, 1] - 1.5 * seg[:, 2]
    return x - x.std() / max(y.std(), 1e-12) * y


def _pbv(seg):
    pbv = seg.std(0) / max(np.linalg.norm(seg.std(0)), 1e-12)
    q = seg.T @ seg + 1e-9 * np.eye(3)
    w = np.linalg.solve(q, pbv)
    return seg @ w / max(abs(pbv @ w), 1e-12)


def _lgi(seg):
    u = np.linalg.svd(seg.T, full_matrices=False)[0][:, :1]
    return ((np.eye(3) - u @ u.T) @ seg.T)[1]


def _omit(seg):
    q = np.linalg.qr(seg.T)[0][:, :1]
    return ((np.eye(3) - q @ q.T) @ seg.T)[1]


WINDOWED = {"CHROM": _chrom, "PBV": _pbv, "LGI": _lgi, "OMIT": _omit}


def pulse_from_rgb(method: str, rgb: np.ndarray, fs: float) -> np.ndarray:
    """(T, 3) AC/DC-normalised RGB -> (T,) pulse."""
    if method == "GREEN":
        return rgb[:, 1].copy()
    if method == "LUMA":
        return rgb @ LUMA_W
    if method == "CHROM":
        return _overlap_add(_bandpass(rgb, fs), fs, _chrom)
    if method in WINDOWED:
        return _overlap_add(rgb, fs, WINDOWED[method])
    raise ValueError(f"unknown method {method!r}")


def _region_rgb(features: np.ndarray) -> np.ndarray:
    return features.reshape(len(features), REGIONS, 4)[:, :, :3]


def pulse(method: str, combine: str, arrays: dict) -> np.ndarray:
    """30 Hz pulse of one training-free method on one cached clip."""
    features, fs = arrays["features"].astype(np.float64), float(arrays["fs"])
    rgb = _region_rgb(features)
    live = np.abs(rgb).max(axis=(0, 2)) > 1e-9  # regions Stage 1 did not mute
    if not live.any():
        return np.zeros(len(features))
    if combine == "pooled":
        if method == "POS":  # POS of the pooled trace, same formula as stage2
            return _pos(rgb[:, live].mean(1), fs)
        return pulse_from_rgb(method, rgb[:, live].mean(1), fs)
    if combine != "gated":
        raise ValueError(f"unknown combine {combine!r}")
    per_region = np.zeros((len(features), REGIONS))
    for r in np.flatnonzero(live):
        per_region[:, r] = features[:, r * 4 + 3] if method == "POS" else pulse_from_rgb(method, rgb[:, r], fs)
    stage2 = {"features": features, "pos": per_region, "nose_xy": np.zeros((len(features), 2)), "fs": fs}
    return _compute_gated_and_motion(stage2)[1].astype(np.float64)


def _pos(rgb: np.ndarray, fs: float) -> np.ndarray:
    """Stage-2 POS on one normalised trace (rolling 1.6 s alpha)."""
    win = max(1, int(round(WIN_SEC * fs)))
    x, y = rgb[:, 1] - rgb[:, 2], rgb[:, 1] + rgb[:, 2] - 2 * rgb[:, 0]
    box = np.ones(win) / win
    sx, sy = (np.sqrt(np.maximum(np.convolve(v * v, box, "same") - np.convolve(v, box, "same") ** 2, 0.0))
              for v in (x, y))
    return x + np.divide(sx, sy, out=np.zeros_like(sx), where=sy > 1e-8) * y
