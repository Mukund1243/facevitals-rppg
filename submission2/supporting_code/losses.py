"""Stage 4 modular multi-task loss functions for PhysicsGroundedTCN.

Implements Section 3.4.2 of the FaceVitals Architecture Guide plus HR-anchored
spectral peak alignment:
  1. Lag-tolerant / Zero-lag Negative Pearson correlation (Eq. 31-32)
  2. Unsupervised SiNC Bandwidth loss (Eq. 33)
  3. Unsupervised SiNC Spectral Sparsity / Entropy loss (Eq. 34)
  4. Decoupled Hemodynamic Damped Harmonic Oscillator ODE residual loss (Eq. 35-37)
  5. Rigid Head-Motion Velocity Decorrelation loss (Eq. 38-39)
  6. Target Cardiac Frequency Spectral Peak loss (locks dominant PSD harmonic to GT HR)
"""

import math
import torch
from torch import nn


class CompositeMultiTaskLoss(nn.Module):
    def __init__(
        self,
        fs: float = 30.0,
        zeta: float = 0.15,
        f_low: float = 0.7,
        f_high: float = 3.0,
        max_lag: int = 0,
        lambda_band: float = 0.0,
        lambda_sparse: float = 0.0,
        lambda_ode: float = 0.0,
        lambda_motion: float = 0.0,
        lambda_freq_target: float = 0.0,
    ):
        super().__init__()
        self.fs = fs
        self.dt = 1.0 / fs
        self.zeta = zeta
        self.f_low = f_low
        self.f_high = f_high
        self.max_lag = int(max_lag)
        self.lambda_band = float(lambda_band)
        self.lambda_sparse = float(lambda_sparse)
        self.lambda_ode = float(lambda_ode)
        self.lambda_motion = float(lambda_motion)
        self.lambda_freq_target = float(lambda_freq_target)

    @staticmethod
    def _pearson_corr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        vx = x - torch.mean(x, dim=1, keepdim=True)
        vy = y - torch.mean(y, dim=1, keepdim=True)
        denom = torch.sqrt(torch.sum(vx * vx, dim=1) * torch.sum(vy * vy, dim=1) + 1e-6)
        return torch.sum(vx * vy, dim=1) / denom

    def negative_pearson_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        if self.max_lag <= 0:
            corr = self._pearson_corr(y_pred, y_true)
            return torch.mean(1.0 - corr)

        corrs = []
        T = y_pred.shape[1]
        for lag in range(-self.max_lag, self.max_lag + 1):
            if lag == 0:
                px, py = y_pred, y_true
            elif lag > 0:
                px, py = y_pred[:, :-lag], y_true[:, lag:]
            else:
                k = -lag
                px, py = y_pred[:, k:], y_true[:, : T - k]
            corrs.append(self._pearson_corr(px, py))

        stacked = torch.stack(corrs, dim=1)  # (B, 2*max_lag + 1)
        best_corr, _ = torch.max(stacked, dim=1)
        return torch.mean(1.0 - best_corr)

    def spectral_losses(
        self, y_pred: torch.Tensor, gt_hr_bpm: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = y_pred.shape
        centered = y_pred - torch.mean(y_pred, dim=1, keepdim=True)
        hann = torch.hann_window(T, device=y_pred.device, dtype=y_pred.dtype).unsqueeze(0)
        tapered = centered * hann

        n_fft = 1024
        fft_vals = torch.abs(torch.fft.rfft(tapered, n=n_fft, dim=1))
        psd = fft_vals * fft_vals
        freqs = torch.fft.rfftfreq(n_fft, d=self.dt).to(y_pred.device)

        in_band_mask = (freqs >= self.f_low) & (freqs <= self.f_high)
        psd_in = psd[:, in_band_mask]
        power_in = torch.sum(psd_in, dim=1)
        power_tot = torch.sum(psd, dim=1) + 1e-6

        # 2. SiNC Bandwidth loss (Eq. 33)
        loss_band = torch.mean(1.0 - (power_in / power_tot))

        # 3. SiNC Spectral Sparsity / Normalized Shannon Entropy (Eq. 34 & Eq. 25)
        p_band = psd_in / (power_in.unsqueeze(1) + 1e-6)
        num_bins = max(2, int(in_band_mask.sum().item()))
        entropy = -torch.sum(p_band * torch.log(p_band + 1e-8), dim=1) / math.log(num_bins)
        loss_sparse = torch.mean(entropy)

        # 6. Target Cardiac Frequency Spectral Peak loss
        band_freqs = freqs[in_band_mask].unsqueeze(0)  # (1, N_band)
        target_freq = (gt_hr_bpm.detach() / 60.0).unsqueeze(1)  # (B, 1)
        # Concentration of in-band energy within +/- 0.12 Hz (+/- 7.2 BPM) of true HR (plus 2nd harmonic)
        target_mask = (torch.abs(band_freqs - target_freq) <= 0.12).to(y_pred.dtype)
        power_target = torch.sum(p_band * target_mask, dim=1)
        loss_freq_target = torch.mean(1.0 - power_target)

        return loss_band, loss_sparse, loss_freq_target

    def ode_loss(self, y_pred: torch.Tensor, gt_hr_bpm: torch.Tensor) -> torch.Tensor:
        """Normalized 2nd-order damped harmonic oscillator residual (Eq. 35-37)."""
        std = torch.std(y_pred, dim=1, keepdim=True) + 1e-6
        y_norm = (y_pred - torch.mean(y_pred, dim=1, keepdim=True)) / std

        omega_0 = (2.0 * math.pi * (gt_hr_bpm.detach() / 60.0)).view(-1, 1)
        # Scale derivatives by discrete step (omega_0 * dt) and normalize by Nyquist ratio
        # so high-frequency initialization noise remains O(1) instead of O((fs/f_0)^4).
        d_y = (y_norm[:, 2:] - y_norm[:, :-2]) / (2.0 * self.dt)
        dd_y = (y_norm[:, 2:] - 2.0 * y_norm[:, 1:-1] + y_norm[:, :-2]) / (self.dt * self.dt)

        omega_nyq = math.pi * self.fs
        residual = (
            dd_y + 2.0 * self.zeta * omega_0 * d_y + (omega_0 * omega_0) * y_norm[:, 1:-1]
        ) / (omega_nyq * omega_nyq)
        return torch.mean(residual * residual)

    @staticmethod
    def motion_loss(y_pred: torch.Tensor, nose_motion_speed: torch.Tensor) -> torch.Tensor:
        """Squared Pearson correlation with rigid nasal velocity (Eq. 38-39)."""
        vx = y_pred - torch.mean(y_pred, dim=1, keepdim=True)
        vm = nose_motion_speed - torch.mean(nose_motion_speed, dim=1, keepdim=True)
        denom = torch.sqrt(torch.sum(vx * vx, dim=1) * torch.sum(vm * vm, dim=1) + 1e-6)
        corr = torch.sum(vx * vm, dim=1) / denom
        return torch.mean(corr * corr)

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        gt_hr_bpm: torch.Tensor,
        nose_motion_speed: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        l_pearson = self.negative_pearson_loss(y_pred, y_true)
        total = l_pearson
        terms = {"pearson": float(l_pearson.detach().item())}

        if (
            self.lambda_band > 0.0
            or self.lambda_sparse > 0.0
            or self.lambda_freq_target > 0.0
        ):
            l_band, l_sparse, l_freq = self.spectral_losses(y_pred, gt_hr_bpm)
            if self.lambda_band > 0.0:
                total = total + self.lambda_band * l_band
                terms["band"] = float(l_band.detach().item())
            if self.lambda_sparse > 0.0:
                total = total + self.lambda_sparse * l_sparse
                terms["sparse"] = float(l_sparse.detach().item())
            if self.lambda_freq_target > 0.0:
                total = total + self.lambda_freq_target * l_freq
                terms["freq_target"] = float(l_freq.detach().item())

        if self.lambda_ode > 0.0:
            l_ode = self.ode_loss(y_pred, gt_hr_bpm)
            total = total + self.lambda_ode * l_ode
            terms["ode"] = float(l_ode.detach().item())

        if self.lambda_motion > 0.0:
            l_motion = self.motion_loss(y_pred, nose_motion_speed)
            total = total + self.lambda_motion * l_motion
            terms["motion"] = float(l_motion.detach().item())

        terms["total"] = float(total.detach().item())
        return total, terms
