from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parent
DEFAULT_STAGE1 = ROOT / "subject3" / "stage1_roi.npz"
DEFAULT_GROUND_TRUTH = ROOT / "subject3" / "ground_truth.txt"
DEFAULT_OUTPUT = ROOT / "subject3" / "stage2_pos.npz"


class LocalPOSPreprocessor:
    """Stage 2: 30 Hz cubic-spline resampling, AC/DC normalization, local POS.

    Each of the 7 ROIs becomes four channels: normalized R, G, B, and the
    Plane-Orthogonal-to-Skin pulse. The stacked result is (T, 28).
    """

    def __init__(self, target_fs: float = 30.0, window_len_sec: float = 1.6):
        self.target_fs = target_fs
        self.window_samples = max(1, int(round(target_fs * window_len_sec)))

    def resample(self, timestamps: np.ndarray, signals: np.ndarray):
        """Resample a non-uniform series onto a uniform target_fs grid.

        signals is shaped (T, ...) and interpolated independently along time.
        """
        timestamps = np.asarray(timestamps, dtype=np.float64).copy()
        signals = np.asarray(signals, dtype=np.float64)
        if len(timestamps) < 2:
            raise ValueError("Need at least two timestamps to resample")
        # A few UBFC frames share a timestamp. Nudge those ties forward so the
        # cubic spline still has a strictly increasing time axis.
        for index in range(1, len(timestamps)):
            if timestamps[index] <= timestamps[index - 1]:
                timestamps[index] = timestamps[index - 1] + 1e-4

        t_uniform = np.arange(timestamps[0], timestamps[-1], 1.0 / self.target_fs)
        spline = CubicSpline(timestamps, signals, axis=0)
        return t_uniform, spline(t_uniform)

    def _rolling_mean(self, values: np.ndarray, causal: bool = False) -> np.ndarray:
        kernel = np.ones(self.window_samples) / self.window_samples
        if not causal:
            return np.convolve(values, kernel, mode="same")
        # Past only. The newest sample no longer depends on frames that have not arrived.
        padded = np.pad(values, (self.window_samples - 1, 0), mode="edge")
        return np.convolve(padded, kernel, mode="valid")

    def _rolling_std(self, values: np.ndarray, causal: bool = False) -> np.ndarray:
        mean = self._rolling_mean(values, causal)
        mean_sq = self._rolling_mean(values * values, causal)
        variance = np.maximum(mean_sq - mean * mean, 0.0)
        return np.sqrt(variance)

    def compute_local_pos(self, signals_uniform: np.ndarray, causal: bool = False):
        """Map (T, 7, 3) RGB into (T, 28) = 7 x [R, G, B, POS].

        A region that Stage 1 muted (all zeros, such as a bearded chin) stays
        zero so the division in AC/DC normalization cannot explode.
        """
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
            channels.extend(
                [
                    rgb_norm[:, roi, 0],
                    rgb_norm[:, roi, 1],
                    rgb_norm[:, roi, 2],
                    pos[:, roi],
                ]
            )
        features = np.stack(channels, axis=1)
        return features, rgb_norm, pos


def _ground_truth_hr(path: Path, sample_count: int):
    if not path.is_file():
        return None
    ground_truth = np.loadtxt(path)
    if ground_truth.ndim != 2:
        return None
    heart_rate = ground_truth[1] if ground_truth.shape[0] >= 2 else None
    if heart_rate is None or len(heart_rate) != sample_count:
        return float(np.median(ground_truth[1])) if ground_truth.shape[0] >= 2 else None
    return heart_rate


def _peak_bpm(signal: np.ndarray, fs: float) -> float:
    if not np.any(np.abs(signal) > 1e-8):
        return float("nan")
    window = signal - np.mean(signal)
    window = window * np.hanning(len(window))
    spectrum = np.abs(np.fft.rfft(window))
    freqs = np.fft.rfftfreq(len(window), d=1.0 / fs)
    band = (freqs >= 0.7) & (freqs <= 3.0)
    if not np.any(band):
        return float("nan")
    return float(freqs[band][np.argmax(spectrum[band])] * 60.0)


def run_stage2(
    stage1_path: Path = DEFAULT_STAGE1,
    output_path: Path = DEFAULT_OUTPUT,
    ground_truth_path: Path = DEFAULT_GROUND_TRUTH,
):
    stage1 = np.load(stage1_path)
    preprocessor = LocalPOSPreprocessor()
    timestamps, rgb_uniform = preprocessor.resample(stage1["timestamps"], stage1["roi_rgb"])
    _, nose_uniform = preprocessor.resample(stage1["timestamps"], stage1["nose_xy"])
    features, rgb_norm, pos = preprocessor.compute_local_pos(rgb_uniform)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        features=features.astype(np.float32),
        rgb_norm=rgb_norm.astype(np.float32),
        pos=pos.astype(np.float32),
        timestamps=timestamps,
        nose_xy=nose_uniform.astype(np.float32),
        roi_names=stage1["roi_names"],
        fs=np.array(preprocessor.target_fs),
    )

    peaks = {
        str(name): _peak_bpm(pos[:, index], preprocessor.target_fs)
        for index, name in enumerate(stage1["roi_names"])
    }
    reference = _ground_truth_hr(ground_truth_path, len(stage1["timestamps"]))
    reference_bpm = float(np.median(reference)) if reference is not None else None
    return {
        "frames": int(features.shape[0]),
        "channels": int(features.shape[1]),
        "output": str(output_path),
        "peaks_bpm": peaks,
        "reference_bpm": reference_bpm,
    }


if __name__ == "__main__":
    summary = run_stage2()
    print(
        f"Stage 2 saved {summary['frames']} frames x {summary['channels']} channels "
        f"to {summary['output']}"
    )
    if summary["reference_bpm"] is not None:
        print(f"Ground-truth heart rate (median): {summary['reference_bpm']:.1f} BPM")
    for name, bpm in summary["peaks_bpm"].items():
        print(f"  {name:18} POS peak {bpm:.1f} BPM")
