"""Heart-rate metrics used in every experiment.

Protocol (unchanged from the original pipeline): 10 s windows, 1 s hop on the
30 Hz clock; HR = refined FFT peak (stage4.refined_bpm) of the predicted pulse,
reference = the same estimator on the contact PPG (not the oximeter display).
"""

import math

import numpy as np

from stage4 import HOP, WINDOW, refined_bpm

COVERED_MIN_VALID = 0.9  # a window counts as "covered" when >= 90% of it had a face
SNR_BAND_HZ = (0.6, 3.3)  # rPPG-Toolbox SNR convention
SNR_HALF_WIDTH_HZ = 0.1  # +/- 6 bpm around HR and its 2nd harmonic


def window_starts(n_samples: int) -> range:
    return range(0, n_samples - WINDOW + 1, HOP)


def window_hr(signal: np.ndarray, fs: float) -> np.ndarray:
    return np.array([refined_bpm(signal[s : s + WINDOW], fs) for s in window_starts(len(signal))])


def window_valid_fraction(valid: np.ndarray) -> np.ndarray:
    v = valid.astype(np.float64)
    return np.array([v[s : s + WINDOW].mean() for s in window_starts(len(v))])


def snr_db(segment: np.ndarray, hr_bpm: float, fs: float, nfft: int = 4096) -> float:
    """Power near HR and 2*HR over the rest of the 0.6-3.3 Hz band (dB)."""
    if not np.isfinite(hr_bpm) or np.std(segment) < 1e-8:
        return float("nan")
    seg = (segment - segment.mean()) * np.hanning(len(segment))
    power = np.abs(np.fft.rfft(seg, n=nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    band = (freqs >= SNR_BAND_HZ[0]) & (freqs <= SNR_BAND_HZ[1])
    f0 = hr_bpm / 60.0
    near = (np.abs(freqs - f0) <= SNR_HALF_WIDTH_HZ) | (np.abs(freqs - 2 * f0) <= SNR_HALF_WIDTH_HZ)
    signal = power[band & near].sum()
    noise = power[band & ~near].sum()
    if signal <= 0 or noise <= 0:
        return float("nan")
    return float(10.0 * math.log10(signal / noise))


def waveform_r(prediction: np.ndarray, target: np.ndarray) -> float:
    p = prediction - prediction.mean()
    t = target - target.mean()
    return float(np.dot(p, t) / (np.linalg.norm(p) * np.linalg.norm(t) + 1e-8))


def hr_errors(estimate: np.ndarray, reference: np.ndarray) -> dict:
    """MAE, RMSE, MAPE, Pearson r and Bland-Altman over paired HR values (finite pairs only)."""
    estimate = np.asarray(estimate, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    ok = np.isfinite(estimate) & np.isfinite(reference)
    est, ref = estimate[ok], reference[ok]
    if len(est) == 0:
        nan = float("nan")
        return {"n": 0, "mae": nan, "rmse": nan, "mape": nan, "r": nan,
                "ba_bias": nan, "ba_loa_low": nan, "ba_loa_high": nan}
    err = est - ref
    sd = float(np.std(err, ddof=1)) if len(err) > 1 else 0.0
    degenerate = len(est) < 3 or np.std(est) < 1e-8 or np.std(ref) < 1e-8
    return {
        "n": int(len(est)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape": float(np.mean(np.abs(err) / ref) * 100.0),
        "r": 0.0 if degenerate else float(np.corrcoef(est, ref)[0, 1]),
        "ba_bias": float(np.mean(err)),
        "ba_loa_low": float(np.mean(err) - 1.96 * sd),
        "ba_loa_high": float(np.mean(err) + 1.96 * sd),
    }


def demo() -> None:
    est = np.array([60.0, 62.0, 70.0, np.nan])
    ref = np.array([61.0, 60.0, 70.0, 75.0])
    m = hr_errors(est, ref)
    assert m["n"] == 3
    assert abs(m["mae"] - 1.0) < 1e-9  # |-1| + |2| + 0 over 3
    assert abs(m["rmse"] - math.sqrt(5.0 / 3.0)) < 1e-9
    assert abs(m["ba_bias"] - 1.0 / 3.0) < 1e-9
    fs = 30.0
    t = np.arange(WINDOW) / fs
    clean = np.sin(2 * np.pi * 1.2 * t)
    noisy = clean + 0.8 * np.random.default_rng(0).standard_normal(WINDOW)
    assert abs(refined_bpm(clean, fs) - 72.0) < 0.5
    assert snr_db(clean, 72.0, fs) > snr_db(noisy, 72.0, fs)
    assert waveform_r(clean, 2 * clean + 1) > 0.999
    print("metrics demo ok")


if __name__ == "__main__":
    demo()
