"""process_round1.py: SP Cup 2027, Round 1 (heart rate from RGB facial video).

The processing script asked for in the official document (section 1.2, "process_round1.m - MATLAB/Python
script implementing the processing pipeline"). The whole pipeline is in this one file. Every package folder
holds a copy of it; only the CONFIG block below differs between folders.

Run it from anywhere:

    python Round1_Baseline/process_round1.py              # regenerate this folder's files from its own video
    python Round1_Baseline/process_round1.py --source vid.avi --reference ground_truth.txt

It writes, next to itself:
    reference_signal.csv                   contact PPG: time_s, ppg, displayed_hr (UBFC CMS50E)
    processed_output.csv                   one row per 10 s window (1 s hop): our HR, reference HR, SQI
    Round1_<Condition>_<Constraint>.mat    facial_video, roi_data, reference_signal, processed_signal,
                                           metrics, params
    (target_video.mp4 too when --source is given)

Pipeline (single face: Baseline, C4, C5, C7)
    Stage 1  MediaPipe FaceLandmarker (478 landmarks) -> 7 skin ROIs (85% area, YCrCb skin gate) -> mean RGB
    Stage 2  cubic resampling to 30 Hz, AC/DC normalisation, local POS -> 28 channels (7 x [R, G, B, POS])
    Stage 3  spectral-purity gate: one weight per ROI from its pulse spectrum (entropy, softmax tau 0.15)
    Stage 4  1-D temporal convolutional network (TCN, 204,161 parameters) -> pulse wave
    Stage 5  refined FFT peak per 10 s window -> HR, plus a signal-quality index (SQI)
The reference HR is the same estimator applied to the contact PPG waveform.

Pipeline (several faces: C3)
    All faces are detected, each keeps a Kalman box and an identity (Hungarian assignment), the designated
    target is the face inside row 0 of tracks.csv, and Stages 2-5 run on that face's own signal.

Needs: the two model files in supporting_code/ (data/stage4_final.pt, models/face_landmarker.task),
the packages in requirements.txt, and ffprobe/ffmpeg on PATH.
"""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode
from scipy.interpolate import CubicSpline
from scipy.io import savemat
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn.utils import weight_norm

# ============================================================================ this package's settings
# @@CONFIG-START (the only lines that differ between package folders)
CONFIG = {
    "condition": "LowResolution",
    "constraint": "C4",
    "description": "Every frame downsampled 640x480 -> 320x240 (cv2.INTER_AREA), upsampled back to 640x480 (bilinear), H.264 CRF 12. Effective detail 320x240 (C4 QVGA stress case); stored frame 640x480.",
    "params": {
        "effective_resolution": "320x240",
        "stored_resolution": "640x480"
    }
}
# @@CONFIG-END

# ============================================================================ files and constants
HERE = Path(__file__).resolve().parent
_SUPPORT = next((p / "supporting_code" for p in HERE.parents if (p / "supporting_code").is_dir()), None)
if _SUPPORT is None:
    raise SystemExit("supporting_code/ (with the model files) not found above this folder")
CHECKPOINT = _SUPPORT / "data" / "stage4_final.pt"
LANDMARKER = _SUPPORT / "models" / "face_landmarker.task"

FS = 30.0  # common clock of Stages 2-5 (Hz)
WINDOW = 300  # 10 s analysis window (samples)
HOP = 30  # 1 s hop between windows (samples)
BAND_HZ = (0.7, 3.0)  # heart-rate band: 42-180 BPM
NFFT = 4096  # zero-padded FFT length for the HR peak

ROI_INDICES = {  # MediaPipe Face Mesh vertex groups, closed polygons over bare vascular skin
    "forehead": [10, 338, 297, 332, 333, 299, 337, 151, 108, 69, 104, 103, 67, 109],
    "glabella": [151, 337, 336, 168, 107, 108],
    "left_periocular": [111, 228, 229, 230, 231, 232, 128, 121, 120, 119, 118, 117],
    "right_periocular": [340, 448, 449, 450, 451, 452, 357, 350, 349, 348, 347, 346],
    "left_malar": [117, 118, 101, 36, 203, 206, 216, 207, 187, 147, 123],
    "right_malar": [346, 347, 330, 266, 423, 426, 436, 427, 411, 376, 352],
    "mentalis": [200, 421, 428, 396, 175, 171, 208, 201],
}
ROI_LANDMARK_IDS = sorted({i for idx in ROI_INDICES.values() for i in idx})  # the ROI vertices kept in roi_data
SHRINK_FACTOR = 1.0 - np.sqrt(1.0 - 0.15)  # scaling by (1 - SHRINK_FACTOR) cuts polygon area by 15%
SKIN_REFERENCE_DEFAULT = (128.0, 150.0, 105.0)  # Y, Cr, Cb when no forehead/glabella pixel is usable
MAX_FILLED_GAP_S = 0.5  # face-loss gaps up to this length count as valid after interpolation

# Lossless RGB H.264, used only when --source is not already the scored .mp4 (UBFC .avi): RGB->YUV
# rounding alone moves the error, because the pulse is smaller than one grey level.
LOSSLESS_RGB = ["-c:v", "libx264rgb", "-preset", "medium", "-crf", "0", "-pix_fmt", "bgr24"]
# Files that travel with a constrained clip: frame clock, generator record, multi-face ground truth.
EXTRA_FILES = ("timestamps.csv", "sidecar.json", "tracks.csv", "bystander_reference.csv", "target_init.json")
NOT_RECORDED = "not recorded by the dataset (UBFC-rPPG)"


def _device() -> torch.device:
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def _landmarker(num_faces: int) -> FaceLandmarker:
    if not LANDMARKER.is_file():
        raise FileNotFoundError(f"Face landmarker model not found: {LANDMARKER}")
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(LANDMARKER)),
        running_mode=RunningMode.VIDEO,
        num_faces=num_faces,
        min_face_detection_confidence=0.35,
        min_face_presence_confidence=0.40,
        min_tracking_confidence=0.50,
    )
    return FaceLandmarker.create_from_options(options)


def _rasterize_local_roi(points: np.ndarray, h: int, w: int):
    """Shrink a landmark polygon about its centroid and rasterise it inside its own bounding box."""
    centroid = np.mean(points, axis=0)
    shrunk = (centroid + (1.0 - SHRINK_FACTOR) * (points - centroid)).astype(np.int32)
    x_min, y_min = np.clip(np.min(shrunk, axis=0), 0, [w - 1, h - 1])
    x_max, y_max = np.clip(np.max(shrunk, axis=0) + 1, 0, [w, h])
    if x_max <= x_min or y_max <= y_min:
        return None
    mask = np.zeros((y_max - y_min, x_max - x_min), dtype=np.uint8)
    cv2.fillPoly(mask, [shrunk - [x_min, y_min]], 255)
    return x_min, y_min, x_max, y_max, mask


class SkinSampler:
    """Skin colour of the seven ROIs of one face (shared by the single- and multi-face front ends).

    Each face is its own colour reference (median Y, Cr, Cb of its forehead and glabella). Inside a ROI a
    pixel counts as skin when its brightness lies between the 10th and 95th percentile of the ROI and its
    chroma is within 18 of the reference; a ROI with less than 30% skin is muted (returns None).
    """

    def __init__(self, low_percentile=10.0, high_percentile=95.0, max_chroma_dist=18.0, min_skin_ratio=0.30):
        self.low_percentile = low_percentile
        self.high_percentile = high_percentile
        self.max_chroma_dist = max_chroma_dist
        self.min_skin_ratio = min_skin_ratio
        self.rgb = self.y = self.cr = self.cb = None

    def prepare(self, frame_bgr: np.ndarray, frame_rgb: np.ndarray) -> None:
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        self.rgb = frame_rgb
        self.y = ycrcb[:, :, 0]
        self.cr = ycrcb[:, :, 1].astype(np.float32)
        self.cb = ycrcb[:, :, 2].astype(np.float32)

    def reference(self, coords: np.ndarray) -> tuple[float, float, float]:
        h, w = self.y.shape
        ref_y, ref_cr, ref_cb = [], [], []
        for name in ("glabella", "forehead"):
            box = _rasterize_local_roi(coords[ROI_INDICES[name]], h, w)
            if box is None:
                continue
            x0, y0, x1, y1, mask = box
            sel = mask == 255
            if np.any(sel):
                ref_y.append(self.y[y0:y1, x0:x1][sel])
                ref_cr.append(self.cr[y0:y1, x0:x1][sel])
                ref_cb.append(self.cb[y0:y1, x0:x1][sel])
        if not ref_y:
            return SKIN_REFERENCE_DEFAULT
        return (float(np.median(np.concatenate(ref_y))), float(np.median(np.concatenate(ref_cr))),
                float(np.median(np.concatenate(ref_cb))))

    def roi_mean(self, points: np.ndarray, reference: tuple[float, float, float]):
        h, w = self.y.shape
        box = _rasterize_local_roi(points, h, w)
        if box is None:
            return None
        x0, y0, x1, y1, mask = box
        inside = mask == 255
        total = int(np.count_nonzero(inside))
        if total == 0:
            return None
        ref_y, ref_cr, ref_cb = reference
        local_y = self.y[y0:y1, x0:x1]
        low, high = np.percentile(local_y[inside], [self.low_percentile, self.high_percentile])
        luma_ok = (local_y > low) & (local_y < high)
        chroma = np.hypot(self.cr[y0:y1, x0:x1] - ref_cr, self.cb[y0:y1, x0:x1] - ref_cb)
        skin = (chroma < self.max_chroma_dist) & (local_y > 0.70 * ref_y)
        valid = inside & luma_ok & skin
        if int(np.count_nonzero(valid)) < self.min_skin_ratio * total:
            return None
        return list(cv2.mean(self.rgb[y0:y1, x0:x1], mask=valid.astype(np.uint8))[:3])

    def face(self, coords: np.ndarray) -> tuple[np.ndarray, int]:
        """(7 x 3 mean RGB, number of live ROIs); a muted ROI is [0, 0, 0]."""
        reference = self.reference(coords)
        means, live = [], 0
        for idxs in ROI_INDICES.values():
            colour = self.roi_mean(coords[idxs], reference)
            means.append([0.0, 0.0, 0.0] if colour is None else colour)
            live += colour is not None
        return np.array(means, dtype=np.float32), live


# ============================================================================ Stage 1 (single face)
class GeometricOpticalFrontEnd:
    """Stage 1: 478 landmarks, temporal EMA smoothing (alpha 0.8, up to 3 missed frames carried
    forward), seven skin ROIs -> 7 x 3 mean RGB per frame, plus the nose tip for the motion signal."""

    def __init__(self, smooth_alpha: float = 0.80, max_carried_frames: int = 3):
        self.face_landmarker = _landmarker(num_faces=1)
        self.sampler = SkinSampler()
        self.smooth_alpha = smooth_alpha
        self.max_carried_frames = max_carried_frames
        self.prev_coords: np.ndarray | None = None
        self.missed_frames = 0

    def close(self):
        self.face_landmarker.close()

    def _landmarks(self, frame_rgb: np.ndarray, h: int, w: int, timestamp_ms: int):
        result = self.face_landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb),
                                                       int(timestamp_ms))
        if not result.face_landmarks:
            self.missed_frames += 1
            carry = self.prev_coords is not None and self.missed_frames <= self.max_carried_frames
            return self.prev_coords if carry else None
        self.missed_frames = 0
        detected = np.array([[lm.x * w, lm.y * h] for lm in result.face_landmarks[0]], dtype=np.float32)
        if self.prev_coords is not None:
            detected = self.smooth_alpha * detected + (1.0 - self.smooth_alpha) * self.prev_coords
        self.prev_coords = detected
        return detected

    def process_frame(self, frame_bgr: np.ndarray, timestamp_ms: int):
        h, w, _ = frame_bgr.shape
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        coords = self._landmarks(frame_rgb, h, w, timestamp_ms)
        if coords is None:
            return None, None
        self.sampler.prepare(frame_bgr, frame_rgb)
        roi_means, _ = self.sampler.face(coords)
        return roi_means, coords[4]


def frame_timestamps(frame_count: int, fps: float, ground_truth: Path) -> np.ndarray:
    """Frame times of an unmodified UBFC Dataset-2 clip: row 2 of ground_truth.txt, else index / fps."""
    if ground_truth is not None and Path(ground_truth).is_file():
        table = np.loadtxt(ground_truth)
        if table.ndim == 2 and table.shape[1] == frame_count:
            return table[2].astype(np.float64)
        if table.ndim == 2 and table.shape[0] == frame_count:
            return table[:, 2].astype(np.float64)
    step = 1.0 / fps if fps > 0 else 1.0 / 30.0
    return np.arange(frame_count, dtype=np.float64) * step


def constrained_frame_times(folder: Path, ground_truth: Path, n_frames: int, capture_fps: float) -> np.ndarray:
    """Frame times of a constraint clip: each output frame is mapped back to its source frame
    (timestamps.csv for the strided / variable-frame-rate tiers), then onto the contact clock."""
    table = folder / "timestamps.csv"
    if table.is_file():
        with table.open() as fh:
            indices = np.array([int(row["src_frame_index"]) for row in csv.DictReader(fh)], dtype=np.int64)
        if len(indices) < n_frames:
            raise ValueError(f"{table}: {len(indices)} rows for {n_frames} video frames")
        indices = indices[:n_frames]
    else:
        indices = np.arange(n_frames)
    clock = np.loadtxt(ground_truth)[2]
    if indices[-1] < len(clock):
        return clock[indices].astype(np.float64)
    sidecar = folder / "sidecar.json"
    fps = float(json.loads(sidecar.read_text())["fps_in"]["float"]) if sidecar.is_file() else capture_fps
    return indices.astype(np.float64) / fps


def fill_gaps(times: np.ndarray, roi_rgb: np.ndarray, nose_xy: np.ndarray):
    """Interpolate frames without a face (needs a face in at least two frames)."""
    detected = np.isfinite(roi_rgb).all(axis=(1, 2)) & np.isfinite(nose_xy).all(axis=1)
    if detected.sum() < 2:
        raise SystemExit(f"face found in {int(detected.sum())} of {len(times)} frames")
    t_ok = times[detected]
    roi_filled = np.empty_like(roi_rgb, dtype=np.float64)
    for roi in range(roi_rgb.shape[1]):
        for ch in range(roi_rgb.shape[2]):
            roi_filled[:, roi, ch] = np.interp(times, t_ok, roi_rgb[detected, roi, ch])
    nose_filled = np.column_stack([np.interp(times, t_ok, nose_xy[detected, axis]) for axis in range(2)])
    return roi_filled, nose_filled


# ============================================================================ Stage 2
def strictly_increasing(times: np.ndarray) -> np.ndarray:
    """A few UBFC frames share a timestamp; nudge ties forward so a spline can run."""
    times = np.asarray(times, dtype=np.float64).copy()
    for index in range(1, len(times)):
        if times[index] <= times[index - 1]:
            times[index] = times[index - 1] + 1e-4
    return times


class LocalPOSPreprocessor:
    """Stage 2: 30 Hz cubic-spline resampling, AC/DC normalisation (1.6 s rolling mean), local POS.
    Each of the 7 ROIs becomes four channels: normalised R, G, B and the POS pulse -> (T, 28)."""

    def __init__(self, target_fs: float = FS, window_len_sec: float = 1.6):
        self.target_fs = target_fs
        self.window_samples = max(1, int(round(target_fs * window_len_sec)))

    def resample(self, timestamps: np.ndarray, signals: np.ndarray):
        timestamps = strictly_increasing(timestamps)
        signals = np.asarray(signals, dtype=np.float64)
        if len(timestamps) < 2:
            raise ValueError("Need at least two timestamps to resample")
        t_uniform = np.arange(timestamps[0], timestamps[-1], 1.0 / self.target_fs)
        return t_uniform, CubicSpline(timestamps, signals, axis=0)(t_uniform)

    def _rolling_mean(self, values: np.ndarray, causal: bool = False) -> np.ndarray:
        kernel = np.ones(self.window_samples) / self.window_samples
        if not causal:
            return np.convolve(values, kernel, mode="same")
        padded = np.pad(values, (self.window_samples - 1, 0), mode="edge")  # past samples only
        return np.convolve(padded, kernel, mode="valid")

    def _rolling_std(self, values: np.ndarray, causal: bool = False) -> np.ndarray:
        mean = self._rolling_mean(values, causal)
        mean_sq = self._rolling_mean(values * values, causal)
        return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))

    def compute_local_pos(self, signals_uniform: np.ndarray, causal: bool = False):
        """(T, 7, 3) RGB -> features (T, 28) and POS (T, 7). A muted ROI (all zeros) stays zero."""
        frames, num_rois, _ = signals_uniform.shape
        rgb_norm = np.zeros((frames, num_rois, 3), dtype=np.float64)
        pos = np.zeros((frames, num_rois), dtype=np.float64)
        for roi in range(num_rois):
            rgb = signals_uniform[:, roi, :]
            if not np.any(np.abs(rgb) > 1e-6):
                continue
            means = np.column_stack([self._rolling_mean(rgb[:, ch], causal) for ch in range(3)])
            valid = np.abs(means) > 1e-6
            normalized = np.zeros_like(rgb)
            normalized[valid] = rgb[valid] / means[valid] - 1.0
            rgb_norm[:, roi, :] = normalized
            x_signal = normalized[:, 1] - normalized[:, 2]
            y_signal = normalized[:, 1] + normalized[:, 2] - 2.0 * normalized[:, 0]
            sigma_x = self._rolling_std(x_signal, causal)
            sigma_y = self._rolling_std(y_signal, causal)
            alpha = np.divide(sigma_x, sigma_y, out=np.zeros_like(sigma_x), where=sigma_y > 1e-8)
            pos[:, roi] = x_signal + alpha * y_signal
        channels = []
        for roi in range(num_rois):
            channels.extend([rgb_norm[:, roi, 0], rgb_norm[:, roi, 1], rgb_norm[:, roi, 2], pos[:, roi]])
        return np.stack(channels, axis=1), pos


# ============================================================================ Stage 3
class SpectralSpatialGate:
    """Stage 3: weight each ROI by how sharp its pulse spectrum is (10 s Hann periodogram, 0.7-3 Hz).
    Purity = 1 - normalised spectral entropy; softmax with temperature 0.15 turns purities into weights."""

    def __init__(self, fs: float = FS, window_sec: float = 10.0, tau: float = 0.15):
        self.fs = fs
        self.window = int(round(fs * window_sec))
        self.tau = tau

    def purity(self, window: np.ndarray) -> float:
        if np.std(window) < 1e-8:
            return 0.0
        tapered = (window - np.mean(window)) * np.hanning(len(window))
        spectrum = np.abs(np.fft.rfft(tapered)) ** 2
        freqs = np.fft.rfftfreq(len(window), d=1.0 / self.fs)
        band = (freqs >= BAND_HZ[0]) & (freqs <= BAND_HZ[1])
        energy = float(np.sum(spectrum[band]))
        if energy <= 1e-12:
            return 0.0
        probability = spectrum[band] / energy
        entropy = float(-np.sum(probability * np.log(probability + 1e-12)))
        return float(np.clip(1.0 - entropy / np.log(probability.size), 0.0, 1.0))

    def gate_window(self, pos_window: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """pos_window is (window, ROIs). Returns the ROI weights and the gated pulse."""
        scores = np.array([self.purity(pos_window[:, roi]) for roi in range(pos_window.shape[1])])
        scaled = scores / self.tau
        scaled -= np.max(scaled)
        alpha = np.exp(scaled) / np.sum(np.exp(scaled))
        return alpha, pos_window @ alpha


def gate_features(features: np.ndarray, pos: np.ndarray, fs: float):
    """Slide the gate (10 s window, 1 s hop): returns gated features (T, 28), gated POS (T,), weights (T, 7)."""
    features = features.astype(np.float64)
    pos = pos.astype(np.float64)
    gate = SpectralSpatialGate(fs=fs)
    frames, regions = pos.shape
    gated_features = features.copy()
    gated_pos = np.mean(pos, axis=1)
    weights = np.full((frames, regions), 1.0 / regions, dtype=np.float64)
    for start in range(0, max(1, frames - gate.window + 1), int(round(fs))):
        stop = min(frames, start + gate.window)
        alpha, gated_window = gate.gate_window(pos[start:stop])
        gated_pos[start:stop] = gated_window
        weights[start:stop] = alpha
        for roi in range(regions):
            gated_features[start:stop, roi * 4:(roi + 1) * 4] = features[start:stop, roi * 4:(roi + 1) * 4] * alpha[roi]
    return gated_features.astype(np.float32), gated_pos.astype(np.float32), weights.astype(np.float32)


# ============================================================================ Stage 4
class CausalConv1dBlock(nn.Module):
    """Two weight-normalised dilated convolutions (kernel 3), LeakyReLU 0.2, dropout 0.1, residual."""

    def __init__(self, channels, kernel_size, dilation, dropout=0.1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = weight_norm(nn.Conv1d(channels, channels, kernel_size, padding=self.pad, dilation=dilation))
        self.conv2 = weight_norm(nn.Conv1d(channels, channels, kernel_size, padding=self.pad, dilation=dilation))
        self.act = nn.LeakyReLU(0.2)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = self.conv1(x)
        if self.pad > 0:
            out = out[:, :, : -self.pad]
        out = self.drop(self.act(out))
        out = self.conv2(out)
        if self.pad > 0:
            out = out[:, :, : -self.pad]
        return self.drop(self.act(out)) + x


class PhysicsGroundedTCN(nn.Module):
    """Stem (28 -> 64) + 8 blocks with dilations 1..128 + 1x1 head -> one pulse sample per input sample."""

    def __init__(self, in_channels=28, num_blocks=8, base_channels=64):
        super().__init__()
        self.stem = nn.Conv1d(in_channels, base_channels, kernel_size=3, padding=1)
        self.tcn = nn.Sequential(*[CausalConv1dBlock(base_channels, kernel_size=3, dilation=2**i)
                                   for i in range(num_blocks)])
        self.head = nn.Conv1d(base_channels, 1, kernel_size=1)

    def forward(self, x):
        return self.head(self.tcn(self.stem(x))).squeeze(1)


def load_tcn(device: torch.device) -> PhysicsGroundedTCN:
    model = PhysicsGroundedTCN().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    model.eval()
    return model


# ============================================================================ Stage 5
def _parabolic_bpm(spectrum: np.ndarray, freqs: np.ndarray, peak: int, fs: float) -> float:
    """Peak frequency refined by a parabola through the log-magnitudes of the three bins around it."""
    if not 0 < peak < len(spectrum) - 1:
        return float(freqs[peak] * 60.0)
    ln_l, ln_c, ln_r = (np.log(spectrum[peak + k] + 1e-12) for k in (-1, 0, 1))
    denom = ln_l - 2.0 * ln_c + ln_r
    delta = 0.0 if abs(denom) < 1e-12 else 0.5 * (ln_l - ln_r) / denom
    return float((freqs[peak] + float(np.clip(delta, -0.5, 0.5)) * (fs / NFFT)) * 60.0)


def refined_bpm(segment: np.ndarray, fs: float) -> float:
    """HR of one window: Hann window, 4096-point FFT, strongest peak in 0.7-3 Hz, parabolic refinement."""
    segment = segment - np.mean(segment)
    if np.std(segment) < 1e-8:
        return float("nan")
    spectrum = np.abs(np.fft.rfft(segment * np.hanning(len(segment)), n=NFFT))
    freqs = np.fft.rfftfreq(NFFT, d=1.0 / fs)
    band_idx = np.where((freqs >= BAND_HZ[0]) & (freqs <= BAND_HZ[1]))[0]
    return _parabolic_bpm(spectrum, freqs, int(band_idx[int(np.argmax(spectrum[band_idx]))]), fs)


class QualityGatedKalmanTracker:
    """Stage 5 tracker. Per window it measures the raw HR and the SQI (share of in-band spectral energy
    within +/-0.15 Hz of the peak), and filters the HR with a 2-state Kalman filter [HR, dHR/dt] whose
    measurement noise grows as the SQI falls. Low-SQI windows fall back to (or fuse with) the gated POS
    pulse; after 3 s of low SQI the filter coasts on its prior."""

    def __init__(self, fs=FS, dt=1.0, r_base=0.05, kappa=5.0, q_accel=6.0, sqi_threshold=0.20,
                 degrade_patience_sec=3.0):
        self.fs = fs
        self.dt = dt
        self.r_base = r_base
        self.kappa = kappa
        self.q_accel = q_accel
        self.sqi_threshold = sqi_threshold
        self.degrade_limit = max(1, int(round(degrade_patience_sec / dt)))
        self.reset()

    def reset(self):
        self.initialized = False
        self.x = np.array([72.0, 0.0], dtype=np.float64)
        self.P = np.diag([4.0, 1.0]).astype(np.float64)
        self.F = np.array([[1.0, 0.25 * self.dt], [0.0, 0.40]], dtype=np.float64)  # damped velocity
        self.H = np.array([[1.0, 0.0]], dtype=np.float64)
        self.Q = self.q_accel * np.array([[(self.dt**3) / 3.0, (self.dt**2) / 2.0],
                                          [(self.dt**2) / 2.0, self.dt]], dtype=np.float64)
        self.low_sqi_streak = 0

    def _spectrum(self, window: np.ndarray, hann: np.ndarray) -> np.ndarray:
        centered = window - np.mean(window)
        return np.abs(np.fft.rfft(centered / (np.std(centered) + 1e-8) * hann, n=NFFT))

    def extract_refined_hr(self, bvp_window, fallback_pos_window=None, prior_hr=None):
        """(HR, SQI, source) of one window, with POS fallback / fusion when the TCN pulse is weak."""
        centered = bvp_window - np.mean(bvp_window)
        if np.std(centered) < 1e-8:
            return float(self.x[0]), 0.0, "coast"
        hann = np.hanning(len(centered))
        fft_tcn = self._spectrum(bvp_window, hann)
        freqs = np.fft.rfftfreq(NFFT, d=1.0 / self.fs)
        band_mask = (freqs >= BAND_HZ[0]) & (freqs <= BAND_HZ[1])
        band_indices = np.where(band_mask)[0]
        half_bins = max(3, int(round(0.15 / (self.fs / NFFT))))

        def peak_and_sqi(spec: np.ndarray) -> tuple[float, float]:
            k = int(band_indices[int(np.argmax(spec[band_indices]))])
            lo = max(int(band_indices[0]), k - half_bins)
            hi = min(int(band_indices[-1]) + 1, k + half_bins + 1)
            sqi = float(np.sum(spec[lo:hi] ** 2)) / (float(np.sum(spec[band_mask] ** 2)) + 1e-12)
            return _parabolic_bpm(spec, freqs, k, self.fs), float(np.clip(sqi, 0.0, 1.0))

        hr_tcn, sqi_tcn = peak_and_sqi(fft_tcn)
        if fallback_pos_window is None or np.std(fallback_pos_window - np.mean(fallback_pos_window)) <= 1e-8:
            return hr_tcn, sqi_tcn, "tcn"
        fft_pos = self._spectrum(fallback_pos_window, hann)
        hr_pos, sqi_pos = peak_and_sqi(fft_pos)
        if sqi_tcn < self.sqi_threshold and sqi_pos > sqi_tcn and (prior_hr is None or abs(hr_pos - prior_hr) <= 18.0):
            return hr_pos, sqi_pos, "pos_fallback"
        if abs(hr_tcn - hr_pos) > 6.0 and sqi_tcn < 0.70:
            fused = (sqi_tcn * (fft_tcn / (np.max(fft_tcn[band_mask]) + 1e-12))
                     + sqi_pos * (fft_pos / (np.max(fft_pos[band_mask]) + 1e-12)))
            if prior_hr is not None and abs(hr_tcn - prior_hr) > 8.5:
                near_idx = np.where(band_mask & (np.abs(freqs * 60.0 - prior_hr) <= 10.0))[0]
                if len(near_idx) > 0:
                    k_f = int(near_idx[int(np.argmax(fused[near_idx]))])
                    return _parabolic_bpm(fused, freqs, k_f, self.fs), max(sqi_tcn, sqi_pos), "tcn_pos_fused"
            hr_fused, sqi_fused = peak_and_sqi(fused)
            if prior_hr is None or abs(hr_fused - prior_hr) <= 10.0:
                return hr_fused, max(sqi_tcn, sqi_pos, sqi_fused), "tcn_pos_fused"
        return hr_tcn, sqi_tcn, "tcn"

    def update(self, bvp_window: np.ndarray, fallback_pos_window: np.ndarray | None = None) -> dict:
        raw_hr, raw_sqi, _ = self.extract_refined_hr(bvp_window)
        prior_hr = float((self.F @ self.x)[0]) if self.initialized else None
        hr_meas, sqi, _ = self.extract_refined_hr(bvp_window, fallback_pos_window, prior_hr)
        if not self.initialized:
            self.x = np.array([hr_meas, 0.0], dtype=np.float64)
            self.initialized = True
        x_pred = self.F @ self.x
        p_pred = self.F @ self.P @ self.F.T + self.Q
        self.low_sqi_streak = self.low_sqi_streak + 1 if sqi < self.sqi_threshold else 0
        if self.low_sqi_streak >= self.degrade_limit:  # unrecoverable signal: coast on the prior
            self.x, self.P = x_pred, p_pred
        else:
            r_t = self.r_base * np.exp(self.kappa * (1.0 - sqi))
            s_cov = (self.H @ p_pred @ self.H.T)[0, 0] + r_t
            gain = (p_pred @ self.H.T) / s_cov
            self.x = x_pred + gain.flatten() * (hr_meas - (self.H @ x_pred)[0])
            self.P = (np.eye(2) - gain @ self.H) @ p_pred
        return {"filtered_hr": float(self.x[0]), "raw_meas_hr": float(raw_hr), "signal_quality": float(raw_sqi)}


# ============================================================================ metrics
def hr_errors(estimate: np.ndarray, reference: np.ndarray) -> dict:
    """MAE, RMSE, MAPE, Pearson r and Bland-Altman bias / 95% limits over paired HR values (finite pairs)."""
    estimate = np.asarray(estimate, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    ok = np.isfinite(estimate) & np.isfinite(reference)
    est, ref = estimate[ok], reference[ok]
    if len(est) == 0:
        nan = float("nan")
        return {"n": 0, "mae": nan, "rmse": nan, "mape": nan, "r": nan, "ba_bias": nan, "ba_loa_low": nan,
                "ba_loa_high": nan}
    err = est - ref
    sd = float(np.std(err, ddof=1)) if len(err) > 1 else 0.0
    degenerate = len(est) < 3 or np.std(est) < 1e-8 or np.std(ref) < 1e-8
    return {"n": int(len(est)), "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err**2))),
            "mape": float(np.mean(np.abs(err) / ref) * 100.0),
            "r": 0.0 if degenerate else float(np.corrcoef(est, ref)[0, 1]),
            "ba_bias": float(np.mean(err)), "ba_loa_low": float(np.mean(err) - 1.96 * sd),
            "ba_loa_high": float(np.mean(err) + 1.96 * sd)}


def waveform_r(prediction: np.ndarray, target: np.ndarray) -> float:
    p = prediction - prediction.mean()
    t = target - target.mean()
    return float(np.dot(p, t) / (np.linalg.norm(p) * np.linalg.norm(t) + 1e-8))


# ============================================================================ single-face run
def roi_fields(landmarks: np.ndarray, roi_rgb: np.ndarray, nose_xy: np.ndarray) -> dict:
    """roi_data entries shared by every package: per-frame ROI vertex xy, ROI mean RGB, nose tip, live mask."""
    return {"roi_names": np.array(list(ROI_INDICES), dtype=object),
            "roi_landmark_indices": {k: np.array(v) for k, v in ROI_INDICES.items()},
            "landmark_ids": np.array(ROI_LANDMARK_IDS), "landmark_xy_px": landmarks,
            "roi_mean_rgb": roi_rgb, "nose_xy_px": nose_xy,
            "roi_live": np.isfinite(roi_rgb).all(axis=2) & (np.nan_to_num(roi_rgb).sum(axis=2) > 0)}


def stage1_with_landmarks(video: Path, times: np.ndarray) -> dict:
    """Stage 1 on every frame; also keeps the smoothed landmark xy of every ROI vertex (NaN when no face)."""
    front_end = GeometricOpticalFrontEnd()
    used = ROI_LANDMARK_IDS
    n = len(times)
    roi_rgb = np.full((n, 7, 3), np.nan, dtype=np.float32)
    nose_xy = np.full((n, 2), np.nan, dtype=np.float32)
    landmarks = np.full((n, len(used), 2), np.nan, dtype=np.float32)
    capture = cv2.VideoCapture(str(video))
    last_ms = -1
    try:
        for k in range(n):
            ok, frame = capture.read()
            if not ok:
                raise SystemExit(f"{video}: decoded {k} frames, expected {n}")
            last_ms = max(int(round(times[k] * 1000.0)), last_ms + 1)
            means, nose = front_end.process_frame(frame, last_ms)
            if means is not None:
                roi_rgb[k], nose_xy[k] = means, nose
                landmarks[k] = front_end.prev_coords[used]
    finally:
        capture.release()
        front_end.close()
    return {"roi_rgb": roi_rgb, "nose_xy": nose_xy, "landmarks": landmarks, "used": used}


def stages_2_to_5(times: np.ndarray, s1: dict, ground_truth: Path) -> dict:
    """Stages 2-3 on the Stage-1 output, Stage 4 on the whole clip, Stage 5 per 10 s window."""
    roi_filled, nose_filled = fill_gaps(times, s1["roi_rgb"], s1["nose_xy"])
    pre = LocalPOSPreprocessor()
    t30, rgb30 = pre.resample(times, roi_filled)
    features, pos = pre.compute_local_pos(rgb30)
    gated_features, gated_pos, weights = gate_features(features.astype(np.float32), pos.astype(np.float32), FS)
    contact_t, contact_ppg, contact_hr = load_contact(ground_truth)
    contact_t = strictly_increasing(contact_t)
    bvp = CubicSpline(contact_t, contact_ppg)(np.clip(t30, contact_t[0], contact_t[-1])).astype(np.float32)

    device = _device()
    model = load_tcn(device)
    with torch.no_grad():
        x = torch.tensor(gated_features.T[None], dtype=torch.float32, device=device)
        prediction = model(x)[0].cpu().numpy()

    tracker = QualityGatedKalmanTracker(fs=FS, dt=HOP / FS)
    rows = []
    for start in range(0, len(prediction) - WINDOW + 1, HOP):
        stop = start + WINDOW
        kalman = tracker.update(prediction[start:stop], fallback_pos_window=gated_pos[start:stop])
        rows.append({"start_s": start / FS, "ref": refined_bpm(bvp[start:stop], FS), "tcn": kalman["raw_meas_hr"],
                     "sqi": kalman["signal_quality"]})
    return {"t30": t30, "weights": weights, "prediction": prediction, "bvp": bvp, "rows": rows,
            "contact": (contact_t, contact_ppg, contact_hr)}


def load_contact(ground_truth: Path):
    """UBFC Dataset-2 ground_truth.txt: rows are PPG, displayed HR, time (s)."""
    raw = np.loadtxt(ground_truth)
    return raw[2], raw[0], raw[1]


def single_face(cfg: dict, out: Path, ground_truth: Path) -> dict:
    target = out / "target_video.mp4"
    info = probe(target)
    if cfg["constraint"] == "None":
        times = frame_timestamps(info["frames"], info["nominal_fps"], ground_truth)
        if len(np.loadtxt(ground_truth)[2]) != info["frames"]:
            raise SystemExit("target_video.mp4 frame count does not match the reference timestamps")
    else:
        times = constrained_frame_times(out, ground_truth, info["frames"], info["nominal_fps"])
    s1 = stage1_with_landmarks(target, times)
    result = stages_2_to_5(times, s1, ground_truth)
    rows, prediction, weights = result["rows"], result["prediction"], result["weights"]
    contact = load_contact(ground_truth)

    write_csv(out / "reference_signal.csv", ["time_s", "ppg", "displayed_hr"], zip(*contact))
    write_csv(out / "processed_output.csv", ["window_start_s", "window_end_s", "hr_bpm", "ref_hr_bpm", "sqi"],
              [[r["start_s"], r["start_s"] + WINDOW / FS, r["tcn"], r["ref"], r["sqi"]] for r in rows])
    est, ref = np.array([r["tcn"] for r in rows]), np.array([r["ref"] for r in rows])
    return {
        "facial_video": video_entry(out, info, times),
        "roi_data": {**roi_fields(s1["landmarks"], s1["roi_rgb"], s1["nose_xy"]),
                     "note": "ROI polygon = landmark_xy_px at roi_landmark_indices, shrunk 15% in area (Stage 1). "
                             "Seven ROIs: forehead, glabella, left/right malar, left/right periocular, mentalis (chin)."},
        "reference_signal": {"time_s": contact[0], "ppg": contact[1], "displayed_hr_bpm": contact[2],
                             "window_hr_bpm": ref, "device": "CMS50E pulse oximeter (UBFC-rPPG)",
                             "note": "Reference HR = refined FFT peak of the contact PPG per window."},
        "processed_signal": {"time_s": result["t30"], "bvp": prediction, "window_hr_bpm": est,
                             "window_start_s": np.array([r["start_s"] for r in rows]),
                             "sqi": np.array([r["sqi"] for r in rows]), "window_s": WINDOW / FS, "hop_s": HOP / FS,
                             "roi_gate_weight": weights, "roi_gate_weight_mean": weights.mean(axis=0),
                             "note": "roi_gate_weight = Stage-3 spectral-purity weight of each ROI over time "
                                     "(same ROI order as roi_data.roi_names)."},
        "metrics": {**{k: float(v) for k, v in hr_errors(est, ref).items()},
                    "waveform_r": waveform_r(prediction, result["bvp"]), "windows": len(rows),
                    "output": "raw TCN heart rate (the report's headline output)"},
    }


# ============================================================================ C3: identity tracking
SMOOTH_ALPHA = 0.80  # landmark EMA per track
MATCH_GATE = 0.85  # largest assignment cost that still joins a detection to a track
BUFFER_SEC = 13.0  # signal history kept per track
GAP_RESET_SEC = 0.5  # a longer gap in a track's samples restarts its signal
BYSTANDER_TTL_SEC = 1.5  # an unseen bystander track is dropped after this
TARGET_TTL_SEC = 10.0  # an unseen target track is kept this long
MIN_FACE_WIDTH = 60.0  # px; smaller faces give no HR sample
MAX_YAW_RATIO = 2.2  # nose-to-cheek span ratio above which a face counts as turned
MIN_VALID_ROIS = 3  # fewer live ROIs = occluded face, no HR sample
FOREHEAD_HINT = [10, 67, 109, 338, 297, 332]  # landmarks of the appearance patch
HR_WINDOW_SEC = 10.0  # reference HR window (contact PPG)
LEAK_GAP_BPM = 15.0  # a window tests leakage only when target and bystander differ by this much
C3_KALMAN = {"r_base": 0.05, "kappa": 5.0, "q_accel": 20.0, "sqi_threshold": 0.30, "degrade_patience_sec": 3.0}
C3_HOP_FRAMES = 30  # one HR update per 30 frames
C3_WARMUP_SEC = WINDOW / FS + 1.6  # a track needs this much signal before its first HR


@dataclass
class FaceObservation:
    """One detected face on one frame, before it is tied to a track."""

    bbox: tuple
    coords: np.ndarray
    appearance: np.ndarray
    yaw_ratio: float


def iou(a: tuple, b: tuple) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return 0.0 if union <= 1e-6 else float(inter / union)


def center_inside(bbox: tuple, box: tuple) -> bool:
    cx, cy = bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3] / 2.0
    return box[0] <= cx <= box[0] + box[2] and box[1] <= cy <= box[1] + box[3]


def yaw_ratio(coords: np.ndarray) -> float:
    """Profile views collapse one side of the nose-to-cheek span."""
    nose = coords[4]
    left_span = abs(float(nose[0] - 0.5 * (coords[33][0] + coords[234][0])))
    right_span = abs(float(nose[0] - 0.5 * (coords[263][0] + coords[454][0])))
    return max(left_span, right_span) / (min(left_span, right_span) + 1e-3)


def appearance(frame_bgr: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """8 x 8 hue-saturation histogram of a forehead patch (identity cue for the assignment)."""
    h, w = frame_bgr.shape[:2]
    pts = coords[FOREHEAD_HINT].astype(np.int32)
    x0, y0 = np.maximum(pts.min(axis=0), 0)
    x1, y1 = np.minimum(pts.max(axis=0) + 1, [w, h])
    hist = np.zeros(64, dtype=np.float32)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return hist
    hsv = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    raw = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256]).flatten()
    if float(raw.sum()) > 0:
        hist[:] = raw / float(raw.sum())
    return hist


class BoxKalman:
    """Constant-velocity box [cx, cy, w, h, vx, vy], used to predict where a track will be next."""

    def __init__(self, bbox: tuple, t: float):
        x, y, w, h = bbox
        self.x = np.array([x + w / 2.0, y + h / 2.0, w, h, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 25.0, 25.0, 80.0, 80.0])
        self.t = t

    def predict(self, t: float):
        dt = max(1e-3, float(t - self.t))
        F = np.eye(6)
        F[0, 4] = F[1, 5] = dt
        self.x = F @ self.x
        self.x[2], self.x[3] = max(8.0, self.x[2]), max(8.0, self.x[3])
        self.P = F @ self.P @ F.T + np.diag([30.0, 30.0, 20.0, 20.0, 120.0, 120.0])
        self.t = t

    def update(self, bbox: tuple):
        x, y, w, h = bbox
        z = np.array([x + w / 2.0, y + h / 2.0, w, h], dtype=np.float64)
        H = np.eye(4, 6)
        S = H @ self.P @ H.T + np.diag([16.0, 16.0, 25.0, 25.0])
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        self.x[2], self.x[3] = max(8.0, self.x[2]), max(8.0, self.x[3])
        self.P = (np.eye(6) - K @ H) @ self.P

    def bbox(self) -> tuple:
        cx, cy, w, h = self.x[:4]
        return (float(cx - w / 2.0), float(cy - h / 2.0), float(w), float(h))


@dataclass
class FaceTrack:
    track_id: int
    kalman: BoxKalman
    appearance: np.ndarray
    yaw_ratio: float
    is_target: bool = False
    prev_coords: np.ndarray | None = None
    bbox: tuple = (0.0, 0.0, 0.0, 0.0)
    matched: bool = False
    missed_frames: int = 0
    last_seen: float = 0.0
    visible: bool = False
    valid_roi_count: int = 0
    buffer: deque = field(default_factory=deque)
    hr_tracker: QualityGatedKalmanTracker | None = None
    last_result: dict | None = None

    def smooth(self, coords: np.ndarray):
        if self.prev_coords is None or self.prev_coords.shape != coords.shape:
            self.prev_coords = coords.astype(np.float32).copy()
        else:
            self.prev_coords = (SMOOTH_ALPHA * coords + (1.0 - SMOOTH_ALPHA) * self.prev_coords).astype(np.float32)

    def append_sample(self, t: float, roi_rgb: np.ndarray, nose_xy: np.ndarray):
        if self.buffer and t - self.buffer[-1][0] > GAP_RESET_SEC:
            self.buffer.clear()
            if self.hr_tracker is not None:
                self.hr_tracker.reset()
            self.last_result = None
        self.buffer.append((float(t), np.asarray(roi_rgb, dtype=np.float32), np.asarray(nose_xy, dtype=np.float32)))
        while self.buffer and t - self.buffer[0][0] > BUFFER_SEC:
            self.buffer.popleft()

    def update_visibility(self):
        """No HR sample when the face is too small, mostly occluded, or a true profile."""
        self.visible = (self.bbox[2] >= MIN_FACE_WIDTH and self.valid_roi_count >= MIN_VALID_ROIS
                        and not (self.yaw_ratio > MAX_YAW_RATIO and self.valid_roi_count < 5))


def _hist_distance(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.5
    corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    return float(np.clip(1.0 - corr, 0.0, 1.0)) if np.isfinite(corr) else 0.5


def _pair_cost(pred_box: tuple, track_appearance: np.ndarray, det: FaceObservation) -> float:
    """0.55 (1 - IoU) + 0.25 normalised centre distance + 0.20 appearance distance."""
    overlap = iou(pred_box, det.bbox)
    dcx = (pred_box[0] + pred_box[2] / 2.0) - (det.bbox[0] + det.bbox[2] / 2.0)
    dcy = (pred_box[1] + pred_box[3] / 2.0) - (det.bbox[1] + det.bbox[3] / 2.0)
    dist = float(np.hypot(dcx, dcy) / max(1.0, float(np.hypot(pred_box[2], pred_box[3]))))
    if overlap < 0.05 and dist > 0.80:
        return 1e3
    return 0.55 * (1.0 - overlap) + 0.25 * min(dist, 2.0) + 0.20 * _hist_distance(track_appearance, det.appearance)


class MultiFaceTracker:
    """Assigns detections to lasting track ids (Hungarian method) and keeps the designated target."""

    def __init__(self):
        self.tracks: dict[int, FaceTrack] = {}
        self.target_id: int | None = None
        self._next_id = 1

    def update(self, detections: list[FaceObservation], t: float):
        for track in self.tracks.values():
            track.kalman.predict(t)
            track.matched = track.visible = False
        unmatched = set(range(len(detections)))
        if self.tracks and detections:
            ids = list(self.tracks)
            cost = np.array([[_pair_cost(self.tracks[tid].kalman.bbox(), self.tracks[tid].appearance, det)
                              for det in detections] for tid in ids], dtype=np.float64)
            for row, col in zip(*linear_sum_assignment(cost)):
                if cost[row, col] <= MATCH_GATE:
                    self._absorb(self.tracks[ids[row]], detections[col], t)
                    unmatched.discard(col)
        for col in sorted(unmatched):
            self._spawn(detections[col], t)
        expired = []
        for tid, track in self.tracks.items():
            if track.matched:
                continue
            track.missed_frames += 1
            track.bbox = track.kalman.bbox()
            if t - track.last_seen > (TARGET_TTL_SEC if track.is_target else BYSTANDER_TTL_SEC):
                expired.append(tid)
        for tid in expired:
            if tid == self.target_id:
                self.target_id = None
            del self.tracks[tid]

    def _spawn(self, det: FaceObservation, t: float):
        track = FaceTrack(track_id=self._next_id, kalman=BoxKalman(det.bbox, t),
                          appearance=det.appearance.astype(np.float32).copy(), yaw_ratio=float(det.yaw_ratio),
                          last_seen=t, matched=True, bbox=tuple(float(v) for v in det.bbox))
        track.smooth(det.coords)
        self.tracks[self._next_id] = track
        self._next_id += 1

    def _absorb(self, track: FaceTrack, det: FaceObservation, t: float):
        track.kalman.update(det.bbox)
        track.smooth(det.coords)
        track.appearance = (0.90 * track.appearance + 0.10 * det.appearance).astype(np.float32)
        track.yaw_ratio = float(det.yaw_ratio)
        track.bbox = track.kalman.bbox()
        track.matched = True
        track.missed_frames = 0
        track.last_seen = t

    def lock_target_bbox(self, box: tuple) -> None:
        """Lock the face whose centre lies in the designated frame-0 box (size is not a vote)."""
        best, best_score = None, -1.0
        for track in self.tracks.values():
            if not track.matched and track.missed_frames > 0:
                continue
            overlap = iou(track.bbox, box)
            inside = center_inside(track.bbox, box)
            if not inside and overlap < 0.05:
                continue
            score = overlap + (1.0 if inside else 0.0)
            if score > best_score:
                best, best_score = track, score
        if best is None:
            return
        for track in self.tracks.values():
            track.is_target = False
        best.is_target = True
        self.target_id = best.track_id


# ============================================================================ C3: per-face signal
class MultiFaceFrontEnd:
    """Detect up to four faces; each face's skin is measured against its own colour reference."""

    def __init__(self, num_faces: int = 4):
        self.face_landmarker = _landmarker(num_faces=num_faces)
        self.sampler = SkinSampler()

    def close(self):
        self.face_landmarker.close()

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[FaceObservation]:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.sampler.prepare(frame_bgr, frame_rgb)
        h, w = frame_bgr.shape[:2]
        result = self.face_landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb),
                                                       int(timestamp_ms))
        observations = []
        for landmarks in result.face_landmarks:
            if len(landmarks) < 468:
                continue
            coords = np.array([[lm.x * w, lm.y * h] for lm in landmarks], dtype=np.float32)
            x0, y0 = coords.min(axis=0)
            x1, y1 = coords.max(axis=0)
            bbox = (float(x0), float(y0), float(max(1.0, x1 - x0)), float(max(1.0, y1 - y0)))
            observations.append(FaceObservation(bbox, coords, appearance(frame_bgr, coords), yaw_ratio(coords)))
        return observations


class BatchedMultiFaceEstimator:
    """Stages 2-5 for every ready face in one TCN batch (causal normalisation, last 10 s of each buffer)."""

    def __init__(self, hop_dt: float = 1.0):
        self.device = _device()
        self.model = load_tcn(self.device)
        self.pre = LocalPOSPreprocessor(target_fs=FS)
        self.hop_dt = hop_dt

    def _window(self, track: FaceTrack):
        times = np.array([item[0] for item in track.buffer], dtype=np.float64)
        if len(times) < 8 or float(times[-1] - times[0]) < C3_WARMUP_SEC:
            return None
        rgb = np.stack([item[1] for item in track.buffer]).astype(np.float64)
        _, rgb_u = self.pre.resample(times, rgb)
        features, pos = self.pre.compute_local_pos(rgb_u, causal=True)
        if len(features) < WINDOW:
            return None
        gated, gated_pos, _ = gate_features(features, pos, FS)
        return gated[-WINDOW:], gated_pos[-WINDOW:]

    def estimate(self, tracks: list[FaceTrack]) -> dict[int, dict]:
        ready, features, pulses = [], [], []
        for track in tracks:
            window = self._window(track) if len(track.buffer) >= 8 else None
            if window is None:
                continue
            ready.append(track)
            features.append(np.asarray(window[0], dtype=np.float32).T)
            pulses.append(np.asarray(window[1], dtype=np.float64))
        if not ready:
            return {}
        with torch.no_grad():
            predicted = self.model(torch.tensor(np.stack(features), dtype=torch.float32, device=self.device))
        predicted = predicted.detach().cpu().numpy()
        if predicted.ndim == 1:
            predicted = predicted[None, :]
        results = {}
        for track, bvp, pos in zip(ready, predicted, pulses):
            if track.hr_tracker is None:
                track.hr_tracker = QualityGatedKalmanTracker(fs=FS, dt=self.hop_dt, **C3_KALMAN)
            track.last_result = track.hr_tracker.update(bvp, fallback_pos_window=pos)
            results[track.track_id] = track.last_result
        return results


class MultiFaceHRPipeline:
    """Detection -> identity tracking -> per-face skin signal -> batched HR, one designated target."""

    def __init__(self, init_bbox: tuple | None, hop_dt: float):
        self.front = MultiFaceFrontEnd()
        self.tracker = MultiFaceTracker()
        self.estimator = BatchedMultiFaceEstimator(hop_dt=hop_dt)
        self.init_bbox = init_bbox
        self._last_ms = -1

    def close(self):
        self.front.close()

    def process_frame(self, frame_bgr: np.ndarray, t_sec: float, run_model: bool) -> dict[int, dict]:
        self._last_ms = max(int(round(float(t_sec) * 1000.0)), self._last_ms + 1)
        self.tracker.update(self.front.detect(frame_bgr, self._last_ms), float(t_sec))
        if self.tracker.target_id is None and self.init_bbox is not None:
            self.tracker.lock_target_bbox(self.init_bbox)
        for track in self.tracker.tracks.values():
            if not track.matched or track.prev_coords is None:
                continue
            track.yaw_ratio = yaw_ratio(track.prev_coords)
            roi_rgb, track.valid_roi_count = self.front.sampler.face(track.prev_coords)
            track.update_visibility()
            if track.visible:
                track.append_sample(t_sec, roi_rgb, track.prev_coords[4])
        if not run_model:
            return {}
        fresh = [track for track in self.tracker.tracks.values()
                 if track.buffer and (float(t_sec) - track.buffer[-1][0]) <= GAP_RESET_SEC]
        return self.estimator.estimate(fresh)

    def target(self) -> FaceTrack | None:
        return next((track for track in self.tracker.tracks.values() if track.is_target), None)


# ============================================================================ C3 run
def _read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def _num(value) -> float:
    return float("nan") if value is None or value == "" else float(value)


def _box(row: dict, prefix: str, present_key: str):
    if row.get(present_key, "1") in {"0", ""} or row.get(f"{prefix}_x") in (None, ""):
        return None
    return tuple(float(row[f"{prefix}_{k}"]) for k in "xywh")


def window_bpm(times: np.ndarray, values: np.ndarray, t_end: float) -> float:
    """Reference HR over the last 10 s of a contact PPG (needs at least 45 samples)."""
    if len(times) < 2:
        return float("nan")
    chosen = (times >= t_end - HR_WINDOW_SEC) & (times <= t_end + 1e-3) & np.isfinite(values)
    if int(np.count_nonzero(chosen)) < 45:
        return float("nan")
    dt = float(np.median(np.diff(times[chosen])))
    return float("nan") if dt <= 1e-6 else float(refined_bpm(values[chosen], 1.0 / dt))


class C3Scores:
    """Tracking checks for the designated target against the ground-truth boxes in tracks.csv."""

    def __init__(self):
        self.considered = self.inside = self.swaps = self.leak_hit = self.leak_tested = 0
        self.target_ids = []

    def frame(self, target: FaceTrack | None, target_id: int | None, gt_target, gt_slots: dict):
        if target_id is not None:
            self.target_ids.append(target_id)
        if gt_target is None:
            return
        self.considered += 1
        if target is not None:
            in_target = center_inside(target.bbox, gt_target)
            self.inside += int(in_target)
            in_bystander = any(box is not None and center_inside(target.bbox, box) for box in gt_slots.values())
            self.swaps += int(in_bystander and not in_target)

    def leak(self, hr: float, reference: float, others: list[float]):
        """Counts a window as leaked when the estimate is nearer a bystander's HR than the target's."""
        tested = [o for o in others if np.isfinite(reference) and np.isfinite(o) and abs(reference - o) >= LEAK_GAP_BPM]
        if tested:
            self.leak_tested += 1
            self.leak_hit += int(any(abs(hr - o) < abs(hr - reference) for o in tested))

    def summary(self) -> dict:
        out = {"target_id_changes": int(sum(a != b for a, b in zip(self.target_ids, self.target_ids[1:]))),
               "swap_frames": int(self.swaps),
               "center_inside": self.inside / self.considered if self.considered else None,
               "leak_fraction": self.leak_hit / self.leak_tested if self.leak_tested else None,
               "leak_tested": int(self.leak_tested), "track_frames": int(self.considered)}
        return {k: v for k, v in out.items() if v is not None}


def run_c3_clip(out: Path) -> tuple[list[dict], list, dict, dict]:
    """Run the multi-face pipeline over the clip: one HR update per second for the designated target,
    plus the target's per-frame ROI vertices, ROI mean RGB and nose tip (NaN when it is not tracked)."""
    rows = _read_rows(out / "tracks.csv")
    target_box = next((b for b in (_box(r, "target", "target_valid") for r in rows) if b is not None), None)
    contact = _read_rows(out / "reference_signal.csv")
    ref_t = np.array([float(r["time_s"]) for r in contact])
    ref_ppg = np.array([_num(r.get("ppg")) for r in contact])
    bystanders = _read_rows(out / "bystander_reference.csv")
    by_t = np.array([float(r["video_time_s"]) for r in bystanders], dtype=np.float64)
    by_ppg = {slot: np.array([_num(r.get(f"{slot}_ppg")) for r in bystanders]) for slot in ("b1", "b2")}

    capture = cv2.VideoCapture(str(out / "target_video.mp4"))
    if not capture.isOpened():
        raise FileNotFoundError(f"could not open {out / 'target_video.mp4'}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    pipeline = MultiFaceHRPipeline(target_box, hop_dt=C3_HOP_FRAMES / fps)
    scores, trace, target_boxes = C3Scores(), [], []
    no_xy = np.full((len(ROI_LANDMARK_IDS), 2), np.nan, dtype=np.float32)
    no_rgb, no_nose = np.full((len(ROI_INDICES), 3), np.nan, dtype=np.float32), np.full(2, np.nan, dtype=np.float32)
    landmarks, roi_rgb, nose = [], [], []
    try:
        for index, row in enumerate(rows):
            ok, frame = capture.read()
            if not ok:
                break
            t = float(row["video_time_s"])
            estimates = pipeline.process_frame(frame, t, run_model=(index % C3_HOP_FRAMES == 0 and index > 0))
            gt_slots = {"b1": _box(row, "b1", "b1_present"), "b2": _box(row, "b2", "b2_present")}
            target = pipeline.target()
            scores.frame(target, pipeline.tracker.target_id, _box(row, "target", "target_valid"), gt_slots)
            target_boxes.append(target.bbox if target is not None else None)
            on_face = target is not None and target.matched and target.prev_coords is not None
            sample = target.buffer[-1] if on_face and target.buffer and target.buffer[-1][0] == t else None
            landmarks.append(target.prev_coords[ROI_LANDMARK_IDS] if on_face else no_xy)
            roi_rgb.append(sample[1] if sample is not None else no_rgb)  # sampled only while the face is visible
            nose.append(target.prev_coords[4] if on_face else no_nose)
            result = (target.last_result or {}) if target is not None else {}
            if target is None or target.track_id not in estimates or result.get("filtered_hr") is None:
                continue
            reference = window_bpm(ref_t, ref_ppg, t)
            trace.append({"t": t, "raw_hr": result["raw_meas_hr"], "hr": result["filtered_hr"], "ref": reference,
                          "sqi": result["signal_quality"]})
            others = [window_bpm(by_t, by_ppg[slot], t) for slot, box in gt_slots.items() if box is not None]
            scores.leak(result["filtered_hr"], reference, others)
    finally:
        capture.release()
        pipeline.close()
    rois = roi_fields(np.array(landmarks, dtype=np.float32), np.array(roi_rgb, dtype=np.float32),
                      np.array(nose, dtype=np.float32))
    return trace, target_boxes, scores.summary(), rois


def multi_face(out: Path) -> dict:
    target = out / "target_video.mp4"
    info = probe(target)
    trace, boxes, tracking, rois = run_c3_clip(out)
    times = np.array([float(row["video_time_s"]) for row in _read_rows(out / "tracks.csv")])
    contact = np.genfromtxt(out / "reference_signal.csv", delimiter=",", names=True, comments="#")
    t = np.array([w["t"] for w in trace])
    kf, raw = np.array([w["hr"] for w in trace], float), np.array([w["raw_hr"] for w in trace], float)
    ref, sqi = np.array([w["ref"] for w in trace], float), np.array([w["sqi"] or np.nan for w in trace], float)
    write_csv(out / "processed_output.csv", ["window_start_s", "window_end_s", "hr_bpm", "raw_hr_bpm", "ref_hr_bpm", "sqi"],
              [[ti - 10.0, ti, a, b, c, d] for ti, a, b, c, d in zip(t, kf, raw, ref, sqi)])
    box_array = np.array([b if b is not None else (np.nan,) * 4 for b in boxes], dtype=np.float64)
    return {
        "facial_video": video_entry(out, info, times[:info["frames"]]),
        "roi_data": {**rois, "target_bbox_xywh_px": box_array,
                     "ground_truth_boxes_file": "tracks.csv (target_*, b1_*, b2_* columns per frame)",
                     "note": "Per-frame box of the designated target's track (NaN when not locked). "
                             "landmark_xy_px, roi_mean_rgb and nose_xy_px are that track's ROI vertices, ROI mean "
                             "RGB and nose tip per frame (NaN when not tracked or not visible). ROI polygon = "
                             "landmark_xy_px at roi_landmark_indices, shrunk 15% in area (Stage 1). Seven ROIs: "
                             "forehead, glabella, left/right malar, left/right periocular, mentalis (chin)."},
        "reference_signal": {"time_s": contact["time_s"], "ppg": contact["ppg"],
                             "displayed_hr_bpm": contact["displayed_hr"], "window_hr_bpm": ref,
                             "bystanders_file": "bystander_reference.csv",
                             "device": "CMS50E pulse oximeter (UBFC-rPPG)"},
        "processed_signal": {"time_s": t, "window_hr_bpm": kf, "raw_window_hr_bpm": raw, "sqi": sqi,
                             "note": "Designated target only; one update per second over the last ~11.6 s."},
        "metrics": {**{k: float(v) for k, v in hr_errors(kf, ref).items()},
                    "raw": {k: float(v) for k, v in hr_errors(raw, ref).items()},
                    "tracking": tracking, "windows": int(np.isfinite(ref).sum()),
                    "output": "multi-face pipeline output for the designated target (Kalman-filtered)"},
    }


# ============================================================================ package files
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def probe(video: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
         "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_read_frames,pix_fmt:format=duration,bit_rate",
         "-of", "json", str(video)], check=True, capture_output=True, text=True)
    info = json.loads(out.stdout)
    stream, fmt = info["streams"][0], info["format"]
    num, den = (int(x) for x in stream["r_frame_rate"].split("/"))
    avg_num, avg_den = (int(x) for x in stream["avg_frame_rate"].split("/"))
    return {"codec": stream["codec_name"], "width": int(stream["width"]), "height": int(stream["height"]),
            "nominal_fps": num / den, "average_fps": avg_num / avg_den, "frames": int(stream["nb_read_frames"]), "pix_fmt": stream["pix_fmt"],
            "duration_s": float(fmt["duration"]), "bitrate_kbps": float(fmt["bit_rate"]) / 1000.0}


def write_csv(path: Path, header: list[str], rows) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def place_inputs(source: Path, out: Path) -> None:
    """Put the scored video (and the files that travel with it) into the package folder."""
    target = out / "target_video.mp4"
    if source.resolve() == target.resolve():
        return
    if source.suffix.lower() == ".mp4":
        shutil.copyfile(source, target)  # a constrained clip is scored exactly as generated
    else:  # always convert: an old target_video.mp4 must not be scored in place of the new source
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), "-fps_mode", "passthrough", "-an",
                        *LOSSLESS_RGB, str(target)], check=True)
    for name in EXTRA_FILES:
        if (source.parent / name).is_file():
            shutil.copyfile(source.parent / name, out / name)


def ubfc_reference(path: Path, tmp: Path) -> Path:
    """Accept a UBFC Dataset-2 ground_truth.txt, or a package reference_signal.csv."""
    if path.suffix.lower() != ".csv":
        return path
    rows = np.genfromtxt(path, delimiter=",", names=True, comments="#")
    for column in ("time_s", "ppg", "displayed_hr"):
        if column not in rows.dtype.names:
            raise SystemExit(f"{path}: missing column {column}")
    ground_truth = tmp / "ground_truth.txt"
    np.savetxt(ground_truth, np.vstack([rows["ppg"], rows["displayed_hr"], rows["time_s"]]), fmt="%.17g")
    return ground_truth


def video_entry(out: Path, info: dict, times: np.ndarray) -> dict:
    return {"file": "target_video.mp4", "sha256": sha256(out / "target_video.mp4"), "frames": info["frames"],
            "width": info["width"], "height": info["height"], "nominal_fps": info["nominal_fps"],
            "average_fps": info["average_fps"], "codec": info["codec"], "bitrate_kbps": info["bitrate_kbps"], "frame_time_s": times,
            "note": "Frames are target_video.mp4 (hash-linked), not embedded: raw RGB frames of a 1-minute "
                    "VGA clip would make the .mat about 1.7 GB. nominal_fps is the stream's nominal rate "
                    "(ffprobe r_frame_rate); average_fps is frames / duration (avg_frame_rate), which differs "
                    "for variable-frame-rate clips such as C4 LowFrameRate."}


def params_entry(cfg: dict, mat: dict, subject: str, generation: str) -> dict:
    video = mat["facial_video"]
    times = np.asarray(video["frame_time_s"])
    return {"subject": subject, "dataset": "UBFC-rPPG Dataset 2, held-out test subject",
            "condition": cfg["condition"], "constraints": cfg["constraint"], "description": cfg["description"],
            "resolution": f"{video['width']}x{video['height']}",
            "frame_rate_fps": float((len(times) - 1) / (times[-1] - times[0])),
            "video_bitrate_kbps": video["bitrate_kbps"], "codec": video["codec"],
            "illuminance_lux": NOT_RECORDED, "camera_distance": NOT_RECORDED,
            "fitzpatrick_skin_type": NOT_RECORDED, "age": NOT_RECORDED,
            "checkpoint": CHECKPOINT.name, "checkpoint_sha256": sha256(CHECKPOINT),
            "generation_sidecar": generation, **cfg.get("params", {})}


def fix_mat_header(path: Path) -> None:
    """scipy writes the current time into the 116-byte MAT v5 text header; a fixed text makes reruns
    byte-identical (the header is free text in the MAT format)."""
    with path.open("r+b") as fh:
        fh.write(b"MATLAB 5.0 MAT-file, Platform: posix, written by process_round1.py (SP Cup 2027)".ljust(116, b" "))


def run(cfg: dict, out: Path, source: Path | None, reference: Path | None, subject: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if source is not None:
        place_inputs(source, out)
    sidecar = out / "sidecar.json"
    generation = sidecar.read_text() if sidecar.is_file() else "none (unmodified source video)"
    if cfg.get("multi_face"):
        if reference is not None and reference.resolve() != (out / "reference_signal.csv").resolve():
            raise SystemExit("C3 reads reference_signal.csv from its own folder; pass --source only")
        mat = multi_face(out)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            mat = single_face(cfg, out, ubfc_reference(reference or out / "reference_signal.csv", Path(tmp)))
    mat["params"] = params_entry(cfg, mat, subject, generation)
    name = f"Round1_{cfg['condition']}_{cfg['constraint']}.mat"
    savemat(out / name, mat, do_compression=True, long_field_names=True)
    fix_mat_header(out / name)
    return {"mat": name, "metrics": {k: v for k, v in mat["metrics"].items() if isinstance(v, (int, float))}}


def main() -> None:
    parser = argparse.ArgumentParser(description=f"SP Cup 2027 Round 1: {CONFIG['condition']} ({CONFIG['constraint']})")
    parser.add_argument("--source", type=Path, help="original video (default: this folder's target_video.mp4)")
    parser.add_argument("--reference", type=Path,
                        help="UBFC Dataset-2 ground_truth.txt (default: this folder's reference_signal.csv)")
    parser.add_argument("--subject", default="subject3")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    print(json.dumps(run(CONFIG, args.out, args.source, args.reference, args.subject), indent=1, default=float))


if __name__ == "__main__":
    main()
