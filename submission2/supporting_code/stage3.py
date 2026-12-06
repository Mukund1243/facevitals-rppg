from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_STAGE2 = ROOT / "subject3" / "stage2_pos.npz"
DEFAULT_GROUND_TRUTH = ROOT / "subject3" / "ground_truth.txt"
DEFAULT_OUTPUT = ROOT / "subject3" / "stage3_gated.npz"


class SpectralSpatialGate:
    """Stage 3: weight each region by how sharp its pulse spectrum is.

    A 10 s Hann periodogram is scored inside 0.7–3.0 Hz. One sharp peak gets
    a purity near 1; spread-out noise gets a purity near 0. Softmax with
    temperature 0.15 turns those scores into weights that down-rank masked,
    bearded, or motion-corrupted regions.
    """

    def __init__(
        self,
        fs: float = 30.0,
        window_sec: float = 10.0,
        tau: float = 0.15,
        f_low: float = 0.7,
        f_high: float = 3.0,
    ):
        self.fs = fs
        self.window = int(round(fs * window_sec))
        self.tau = tau
        self.f_low = f_low
        self.f_high = f_high

    def purity(self, window: np.ndarray) -> float:
        if np.std(window) < 1e-8:
            return 0.0
        tapered = (window - np.mean(window)) * np.hanning(len(window))
        spectrum = np.abs(np.fft.rfft(tapered)) ** 2
        freqs = np.fft.rfftfreq(len(window), d=1.0 / self.fs)
        band = (freqs >= self.f_low) & (freqs <= self.f_high)
        energy = float(np.sum(spectrum[band]))
        if energy <= 1e-12:
            return 0.0
        probability = spectrum[band] / energy
        entropy = float(-np.sum(probability * np.log(probability + 1e-12)))
        return float(np.clip(1.0 - entropy / np.log(probability.size), 0.0, 1.0))

    def weights(self, purity_scores: np.ndarray) -> np.ndarray:
        scaled = np.asarray(purity_scores, dtype=np.float64) / self.tau
        scaled -= np.max(scaled)
        exponential = np.exp(scaled)
        return exponential / np.sum(exponential)

    def gate_window(self, pos_window: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """pos_window is (window, regions). Returns weights, purity, gated pulse."""
        scores = np.array([self.purity(pos_window[:, roi]) for roi in range(pos_window.shape[1])])
        alpha = self.weights(scores)
        gated = pos_window @ alpha
        return alpha, scores, gated


def _refined_bpm(segment: np.ndarray, fs: float, nfft: int = 4096) -> float:
    segment = segment - np.mean(segment)
    if np.std(segment) < 1e-8:
        return float("nan")
    segment = segment * np.hanning(len(segment))
    spectrum = np.abs(np.fft.rfft(segment, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    band_idx = np.where((freqs >= 0.7) & (freqs <= 3.0))[0]
    peak = int(band_idx[int(np.argmax(spectrum[band_idx]))])
    if peak <= 0 or peak >= len(spectrum) - 1:
        return float(freqs[peak] * 60.0)
    ln_l = np.log(spectrum[peak - 1] + 1e-12)
    ln_c = np.log(spectrum[peak] + 1e-12)
    ln_r = np.log(spectrum[peak + 1] + 1e-12)
    denom = ln_l - 2.0 * ln_c + ln_r
    delta = 0.0 if abs(denom) < 1e-12 else 0.5 * (ln_l - ln_r) / denom
    delta = float(np.clip(delta, -0.5, 0.5))
    return float((freqs[peak] + delta * (fs / nfft)) * 60.0)


def _metrics(estimate: np.ndarray, reference: np.ndarray):
    valid = np.isfinite(estimate) & np.isfinite(reference)
    estimate = estimate[valid]
    reference = reference[valid]
    error = estimate - reference
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error ** 2)))
    if len(estimate) < 3 or np.std(estimate) < 1e-8 or np.std(reference) < 1e-8:
        correlation = float("nan")
    else:
        correlation = float(np.corrcoef(estimate, reference)[0, 1])
    return mae, rmse, correlation, len(estimate)


def run_stage3(
    stage2_path: Path = DEFAULT_STAGE2,
    output_path: Path = DEFAULT_OUTPUT,
    ground_truth_path: Path = DEFAULT_GROUND_TRUTH,
    hop_sec: float = 1.0,
):
    stage2 = np.load(stage2_path)
    pos = stage2["pos"].astype(np.float64)
    features = stage2["features"].astype(np.float64)
    timestamps = stage2["timestamps"].astype(np.float64)
    names = [str(name) for name in stage2["roi_names"]]
    fs = float(stage2["fs"])
    gate = SpectralSpatialGate(fs=fs)
    hop = int(round(fs * hop_sec))
    frames, regions = pos.shape

    gated_pos = np.full(frames, np.nan, dtype=np.float64)
    gated_features = np.full_like(features, np.nan)
    weight_trace = np.full((frames, regions), np.nan, dtype=np.float64)

    estimates = []
    references = []
    window_weights = []
    ground_truth = np.loadtxt(ground_truth_path)
    reference_hr = np.interp(timestamps, ground_truth[2], ground_truth[1])

    for start in range(0, frames - gate.window + 1, hop):
        stop = start + gate.window
        alpha, _, gated_window = gate.gate_window(pos[start:stop])
        center = start + gate.window // 2
        gated_pos[start:stop] = gated_window
        weight_trace[start:stop] = alpha
        for roi in range(regions):
            gated_features[start:stop, roi * 4:(roi + 1) * 4] = (
                features[start:stop, roi * 4:(roi + 1) * 4] * alpha[roi]
            )
        estimates.append(_refined_bpm(gated_window, fs))
        references.append(reference_hr[center])
        window_weights.append(alpha)

    estimates = np.asarray(estimates)
    references = np.asarray(references)
    mae, rmse, correlation, count = _metrics(estimates, references)
    mean_weights = np.mean(window_weights, axis=0)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        gated_pos=gated_pos.astype(np.float32),
        gated_features=gated_features.astype(np.float32),
        weights=weight_trace.astype(np.float32),
        timestamps=timestamps,
        roi_names=np.array(names),
        hr_estimate=estimates.astype(np.float32),
        hr_reference=references.astype(np.float32),
        fs=np.array(fs),
    )
    return {
        "output": str(output_path),
        "windows": count,
        "mae": mae,
        "rmse": rmse,
        "correlation": correlation,
        "names": names,
        "mean_weights": mean_weights,
        "reference_bpm": float(np.median(references)),
        "estimate_bpm": float(np.nanmedian(estimates)),
    }


if __name__ == "__main__":
    summary = run_stage3()
    print(
        f"Stage 3 saved {summary['windows']} windows to {summary['output']}"
    )
    print(f"Reference median {summary['reference_bpm']:.1f} BPM")
    print(f"Gated estimate median {summary['estimate_bpm']:.1f} BPM")
    print(f"MAE  {summary['mae']:.2f} BPM")
    print(f"RMSE {summary['rmse']:.2f} BPM")
    print(f"r    {summary['correlation']:.3f}")
    print("Mean region weights:")
    for name, weight in zip(summary["names"], summary["mean_weights"]):
        print(f"  {name:18} {weight:.3f}")
