"""Loss combinations for the TCN.

ComboLoss wraps the original CompositeMultiTaskLoss (Pearson, band, sparse, ODE,
motion, freq_target, lag) and adds four literature terms:
  psd_l1   L1 between normalised in-band power spectra of prediction and contact PPG
           (spectral loss in the PHASE-Net code base)
  freq_ce  cross-entropy between a Gaussian label around the true HR and the
           normalised in-band spectrum of the prediction (PhysFormer-style
           label-distribution frequency loss)
  mse_z    MSE between z-scored prediction and z-scored contact PPG
  mcc      1 - max cross-correlation over lags, band-passed (Gideon & Stent, ICCV 2021);
           with base="mcc" it replaces Pearson as the primary term
  soft_hr  |soft-argmax HR of the prediction - true HR| / 10 BPM (differentiable HR error)
  dpearson 1 - Pearson of the first differences (rewards matching the pulse slope/velocity)

A spec is a plain dict, e.g. {"base": "pearson", "band": 0.5, "psd_l1": 0.1}.
"""

import math

import torch
from torch import nn

from losses import CompositeMultiTaskLoss

BAND_HZ = (0.7, 3.0)
MCC_BAND_HZ = (40 / 60, 250 / 60)
FREQ_CE_SIGMA_HZ = 0.05  # ~3 bpm label spread
NFFT = 1024
# soft-argmax weights = p ** (1 / T): T=0.05 makes a 2nd harmonic at half the power weigh ~1e-6,
# so the soft HR follows the fundamental, not the harmonic inside the 0.7-3 Hz band
SOFT_HR_TEMPERATURE = 0.05
SOFT_HR_SCALE_BPM = 10.0  # a 10 BPM error costs 1.0

LOSS_SHORTLIST = {
    "L0_pearson": {"base": "pearson"},
    "L1_deployed": {"base": "pearson", "band": 0.5, "sparse": 0.05, "ode": 0.1, "motion": 0.1},
    "L2_psd_l1": {"base": "pearson", "psd_l1": 0.1},
    "L3_freq_ce": {"base": "pearson", "freq_ce": 0.5},
    "L4_mse_z": {"base": "pearson", "mse_z": 0.5},
    "L5_mcc": {"base": "mcc"},
}

# No supervised waveform term (user request, 2026-11-16). NP_A = the deployed loss minus
# Pearson (band/sparse/motion are unsupervised; ODE uses the true HR). NP_B = HR-level
# supervision only (frequency cross-entropy around the true HR).
NO_PEARSON_LOSSES = {
    "NP_A_deployed_minus_pearson": {"base": "none", "band": 0.5, "sparse": 0.05, "ode": 0.1, "motion": 0.1},
    "NP_B_freq_ce_only": {"base": "none", "freq_ce": 1.0},
}


def _zscore(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-6)


def band_spectrum(x: torch.Tensor, fs: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalised in-band power spectrum (rows sum to 1) and its frequencies."""
    T = x.shape[1]
    hann = torch.hann_window(T, device=x.device, dtype=x.dtype).unsqueeze(0)
    power = torch.abs(torch.fft.rfft(_zscore(x) * hann, n=NFFT, dim=1)) ** 2
    freqs = torch.fft.rfftfreq(NFFT, d=1.0 / fs).to(x.device)
    band = (freqs >= BAND_HZ[0]) & (freqs <= BAND_HZ[1])
    p = power[:, band]
    return p / (p.sum(dim=1, keepdim=True) + 1e-8), freqs[band]


def psd_l1_loss(pred, target, fs):
    p_pred, _ = band_spectrum(pred, fs)
    p_true, _ = band_spectrum(target, fs)
    return torch.mean(torch.sum(torch.abs(p_pred - p_true), dim=1))


def freq_ce_loss(pred, hr_bpm, fs):
    p_pred, freqs = band_spectrum(pred, fs)
    label = torch.exp(-0.5 * ((freqs.unsqueeze(0) - (hr_bpm / 60.0).unsqueeze(1)) / FREQ_CE_SIGMA_HZ) ** 2)
    label = label / (label.sum(dim=1, keepdim=True) + 1e-8)
    return torch.mean(-torch.sum(label * torch.log(p_pred + 1e-8), dim=1))


def mse_z_loss(pred, target):
    return torch.mean((_zscore(pred) - _zscore(target)) ** 2)


def soft_hr_bpm(pred, fs):
    p, freqs = band_spectrum(pred, fs)
    weights = torch.softmax(torch.log(p + 1e-12) / SOFT_HR_TEMPERATURE, dim=1)
    return 60.0 * torch.sum(weights * freqs.unsqueeze(0), dim=1)


def soft_hr_loss(pred, hr_bpm, fs):
    return torch.mean(torch.abs(soft_hr_bpm(pred, fs) - hr_bpm)) / SOFT_HR_SCALE_BPM


def dpearson_loss(pred, target):
    corr = CompositeMultiTaskLoss._pearson_corr(torch.diff(pred, dim=1), torch.diff(target, dim=1))
    return torch.mean(1.0 - corr)


def mcc_loss(pred, target, fs):
    """1 - band-passed maximum normalised cross-correlation over all lags."""
    T = pred.shape[1]
    p, t = _zscore(pred), _zscore(target)
    n = 2 * T
    cross = torch.fft.rfft(t, n=n, dim=1) * torch.conj(torch.fft.rfft(p, n=n, dim=1))
    freqs = torch.fft.rfftfreq(n, d=1.0 / fs).to(pred.device)
    keep = ((freqs >= MCC_BAND_HZ[0]) & (freqs <= MCC_BAND_HZ[1])).to(cross.dtype)
    xcorr = torch.fft.irfft(cross * keep, n=n, dim=1) / T
    return torch.mean(1.0 - xcorr.max(dim=1).values)


class ComboLoss(nn.Module):
    def __init__(self, spec: dict, fs: float = 30.0):
        super().__init__()
        unknown = set(spec) - {"base", "lag", "band", "sparse", "ode", "motion", "freq_target",
                               "psd_l1", "freq_ce", "mse_z", "mcc", "soft_hr", "dpearson"}
        if unknown:
            raise ValueError(f"unknown loss terms: {sorted(unknown)}")
        self.spec = dict(spec)
        self.fs = fs
        self.base = spec.get("base", "pearson")
        if self.base not in ("pearson", "mcc", "none"):
            raise ValueError(f"base must be pearson, mcc or none, got {self.base!r}")
        self.core = CompositeMultiTaskLoss(
            fs=fs,
            max_lag=spec.get("lag", 0),
            lambda_band=spec.get("band", 0.0),
            lambda_sparse=spec.get("sparse", 0.0),
            lambda_ode=spec.get("ode", 0.0),
            lambda_motion=spec.get("motion", 0.0),
            lambda_freq_target=spec.get("freq_target", 0.0),
        )

    def forward(self, pred, target, hr_bpm, motion):
        core_total, terms = self.core(pred, target, hr_bpm, motion)
        total = core_total
        if self.base != "pearson":  # core always adds Pearson; take it back out
            total = total - self.core.negative_pearson_loss(pred, target)
            terms.pop("pearson", None)
        if self.base == "mcc":
            l_mcc = mcc_loss(pred, target, self.fs)
            total = total + l_mcc
            terms["mcc"] = float(l_mcc.detach())
        extras = (
            ("psd_l1", lambda: psd_l1_loss(pred, target, self.fs)),
            ("freq_ce", lambda: freq_ce_loss(pred, hr_bpm, self.fs)),
            ("mse_z", lambda: mse_z_loss(pred, target)),
            ("mcc", lambda: mcc_loss(pred, target, self.fs)),
            ("soft_hr", lambda: soft_hr_loss(pred, hr_bpm, self.fs)),
            ("dpearson", lambda: dpearson_loss(pred, target)),
        )
        for name, fn in extras:
            weight = float(self.spec.get(name, 0.0))
            if weight > 0 and not (name == "mcc" and self.base == "mcc"):
                value = fn()
                total = total + weight * value
                terms[name] = float(value.detach())
        terms["total"] = float(total.detach())
        return total, terms


def demo() -> None:
    fs, T = 30.0, 300
    t = torch.arange(T) / fs
    hr = torch.tensor([72.0, 90.0])
    target = torch.stack([torch.sin(2 * math.pi * h / 60 * t) for h in hr])
    noise = torch.randn(2, T, generator=torch.Generator().manual_seed(0))
    new_terms = {"soft_hr": {"base": "pearson", "soft_hr": 0.1}, "dpearson": {"base": "pearson", "dpearson": 0.5},
                 "lag": {"base": "pearson", "lag": 3}}
    for name, spec in {**LOSS_SHORTLIST, **NO_PEARSON_LOSSES, **new_terms}.items():
        loss = ComboLoss(spec, fs)
        good, terms = loss(target + 0.01 * noise, target, hr, torch.zeros(2, T))
        bad, _ = loss(noise, target, hr, torch.zeros(2, T))
        assert torch.isfinite(good) and torch.isfinite(bad), name
        assert good < bad, (name, float(good), float(bad))
        if spec.get("base") == "none":
            assert "pearson" not in terms, name
    # with base "none" and no other term the loss is exactly zero: Pearson really is removed
    zero, _ = ComboLoss({"base": "none"}, fs)(noise, target, hr, torch.zeros(2, T))
    assert float(zero) == 0.0
    # soft HR follows the fundamental of a clean sine, also when its 2nd harmonic is in band
    harmonic = target + 0.5 * torch.stack([torch.sin(2 * math.pi * 2 * h / 60 * t) for h in hr])
    for signal in (target, harmonic):
        assert torch.all(torch.abs(soft_hr_bpm(signal, fs) - hr) < 1.0), soft_hr_bpm(signal, fs)
    pred_hr = (target + 0.3 * noise).requires_grad_(True)
    ComboLoss({"base": "pearson", "soft_hr": 0.1, "dpearson": 0.5}, fs)(pred_hr, target, hr, torch.zeros(2, T))[0].backward()
    assert torch.isfinite(pred_hr.grad).all()
    shifted = torch.roll(target, 5, dims=1)
    assert mcc_loss(shifted, target, fs) < 0.1  # lag-invariant
    pred = (target + 0.3 * noise).requires_grad_(True)
    total, _ = ComboLoss(LOSS_SHORTLIST["L3_freq_ce"], fs)(pred, target, hr, torch.zeros(2, T))
    total.backward()
    assert torch.isfinite(pred.grad).all()
    print("losses demo ok")


if __name__ == "__main__":
    demo()
