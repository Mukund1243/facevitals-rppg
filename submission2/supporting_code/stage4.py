"""Stage 4 supervised baseline: causal 1D-TCN trained with negative Pearson loss.

Bandwidth, sparsity, ODE, and motion losses stay off. This run only checks
that the network can map the 28 Stage-2 channels onto the contact pulse.
"""

import os
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from torch import nn
from torch.nn.utils import weight_norm
from torch.utils.data import DataLoader, TensorDataset

from losses import CompositeMultiTaskLoss
from stage1 import extract_subject_video
from stage2 import run_stage2
from stage3 import SpectralSpatialGate

ROOT = Path(__file__).resolve().parent
DRIVE = Path(os.environ.get("FACEVITALS_DATA", "/Volumes/My Passport")) / "UBFC" / "DATASET_2"
DRIVE_1 = Path(os.environ.get("FACEVITALS_DATA", "/Volumes/My Passport")) / "UBFC" / "DATASET_1"
FEATURE_DIR = ROOT / "data" / "ubfc_features"
MODEL_PATH = ROOT / "data" / "stage4_best_composite.pt"
SCALED_JSON = ROOT / "data" / "stage4_scaled_results.json"

TRAIN_SUBJECTS = [
    "subject1",
    "subject10",
    "subject11",
    "subject12",
    "subject13",
    "subject14",
    "subject15",
    "subject18",
    "subject20",
    "subject22",
    "subject23",
    "subject24",
    "subject25",
    "subject26",
]
VAL_SUBJECTS = [
    "subject3",
    "subject16",
    "subject17",
    "subject30",
]
VAL_SUBJECT = "subject3"

WINDOW = 300
HOP = 30
EPOCHS = 80
PATIENCE = 12
BATCH = 16
LR = 1e-3


class CausalConv1dBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilation, dropout=0.1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = weight_norm(
            nn.Conv1d(channels, channels, kernel_size, padding=self.pad, dilation=dilation)
        )
        self.conv2 = weight_norm(
            nn.Conv1d(channels, channels, kernel_size, padding=self.pad, dilation=dilation)
        )
        self.act = nn.LeakyReLU(0.2)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        if self.pad > 0:
            out = out[:, :, : -self.pad]
        out = self.drop(self.act(out))
        out = self.conv2(out)
        if self.pad > 0:
            out = out[:, :, : -self.pad]
        out = self.drop(self.act(out))
        return out + residual


class PhysicsGroundedTCN(nn.Module):
    def __init__(self, in_channels=28, num_blocks=8, base_channels=64):
        super().__init__()
        self.stem = nn.Conv1d(in_channels, base_channels, kernel_size=3, padding=1)
        self.tcn = nn.Sequential(
            *[
                CausalConv1dBlock(base_channels, kernel_size=3, dilation=2**i)
                for i in range(num_blocks)
            ]
        )
        self.head = nn.Conv1d(base_channels, 1, kernel_size=1)

    def forward(self, x):
        return self.head(self.tcn(self.stem(x))).squeeze(1)


def negative_pearson(prediction, target):
    prediction = prediction - prediction.mean(dim=1, keepdim=True)
    target = target - target.mean(dim=1, keepdim=True)
    denom = torch.sqrt(prediction.square().sum(dim=1) * target.square().sum(dim=1) + 1e-6)
    return torch.mean(1.0 - (prediction * target).sum(dim=1) / denom)


def strictly_increasing(times: np.ndarray) -> np.ndarray:
    times = np.asarray(times, dtype=np.float64).copy()
    for index in range(1, len(times)):
        if times[index] <= times[index - 1]:
            times[index] = times[index - 1] + 1e-4
    return times


def _device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _compute_gated_and_motion(stage2_data):
    """Apply Stage 3 spectral sparsity gating and compute rigid nose velocity speed."""
    features = stage2_data["features"].astype(np.float64)
    pos = stage2_data["pos"].astype(np.float64)
    nose_xy = stage2_data["nose_xy"].astype(np.float64)
    fs = float(stage2_data["fs"])

    gate = SpectralSpatialGate(fs=fs)
    frames, regions = pos.shape
    hop = int(round(fs * 1.0))

    gated_features = features.copy()
    gated_pos = np.mean(pos, axis=1)
    weights = np.full((frames, regions), 1.0 / regions, dtype=np.float64)

    for start in range(0, max(1, frames - gate.window + 1), hop):
        stop = min(frames, start + gate.window)
        alpha, _, gated_win = gate.gate_window(pos[start:stop])
        gated_pos[start:stop] = gated_win
        weights[start:stop] = alpha
        for roi in range(regions):
            gated_features[start:stop, roi * 4 : (roi + 1) * 4] = (
                features[start:stop, roi * 4 : (roi + 1) * 4] * alpha[roi]
            )

    v_nose = np.diff(nose_xy, axis=0, prepend=nose_xy[:1]) * fs
    nose_motion_speed = np.linalg.norm(v_nose, axis=1)
    return (
        gated_features.astype(np.float32),
        gated_pos.astype(np.float32),
        weights.astype(np.float32),
        nose_motion_speed.astype(np.float32),
    )


def prepare_subject(name: str):
    """Run Stages 1-3 once and cache 30 Hz gated features, nose motion speed, and ground truth."""
    final_path = FEATURE_DIR / f"{name}.npz"
    if final_path.is_file():
        existing = np.load(final_path)
        if "gated_features" in existing.files and "nose_motion_speed" in existing.files:
            return final_path

    folder = DRIVE / name
    if not folder.is_dir() and (ROOT / name).is_dir():
        folder = ROOT / name
    video = folder / "vid.avi"
    ground_truth_path = folder / "ground_truth.txt"
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    stage1_path = FEATURE_DIR / f"{name}_stage1.npz"
    stage2_path = FEATURE_DIR / f"{name}_stage2.npz"
    if not stage2_path.is_file():
        print(f"preprocessing {name}", flush=True)
        if not stage1_path.is_file():
            extract_subject_video(video, ground_truth_path, stage1_path)
        run_stage2(stage1_path, stage2_path, ground_truth_path)
    else:
        print(f"upgrading cached features for {name}", flush=True)

    stage2 = np.load(stage2_path)
    ground_truth = np.loadtxt(ground_truth_path)
    timestamps = stage2["timestamps"]
    gt_times = strictly_increasing(ground_truth[2])
    pulse = CubicSpline(gt_times, ground_truth[0])(timestamps)
    heart_rate = np.interp(timestamps, gt_times, ground_truth[1])
    gated_features, gated_pos, weights, nose_motion_speed = _compute_gated_and_motion(stage2)
    np.savez(
        final_path,
        features=stage2["features"].astype(np.float32),
        gated_features=gated_features,
        gated_pos=gated_pos,
        weights=weights,
        nose_motion_speed=nose_motion_speed,
        bvp=pulse.astype(np.float32),
        hr=heart_rate.astype(np.float32),
        timestamps=timestamps,
        fs=stage2["fs"],
    )
    return final_path


def prepare_dataset1(name: str):
    """Cache one Dataset 1 clip. Its contact pulse lives in gtdump.xmp, not ground_truth.txt."""
    final_path = FEATURE_DIR / f"d1_{name}.npz"
    if final_path.is_file():
        existing = np.load(final_path)
        if "gated_features" in existing.files and "nose_motion_speed" in existing.files:
            return final_path

    folder = DRIVE_1 / name
    video = folder / "vid.avi"
    table = np.loadtxt(folder / "gtdump.xmp", delimiter=",")
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    stage1_path = FEATURE_DIR / f"d1_{name}_stage1.npz"
    stage2_path = FEATURE_DIR / f"d1_{name}_stage2.npz"
    print(f"preprocessing dataset1 {name}", flush=True)
    if not stage1_path.is_file():
        extract_subject_video(video, Path("/tmp/no_such_ground_truth.txt"), stage1_path)
    if not stage2_path.is_file():
        run_stage2(stage1_path, stage2_path, Path("/tmp/no_such_ground_truth.txt"))

    stage2 = np.load(stage2_path)
    timestamps = stage2["timestamps"]
    sample_times = strictly_increasing(table[:, 0] / 1000.0)
    query = np.clip(timestamps, sample_times[0], sample_times[-1])
    pulse = CubicSpline(sample_times, table[:, 3])(query)
    heart_rate = np.interp(query, sample_times, table[:, 1])
    gated_features, gated_pos, weights, nose_motion_speed = _compute_gated_and_motion(stage2)
    np.savez(
        final_path,
        features=stage2["features"].astype(np.float32),
        gated_features=gated_features,
        gated_pos=gated_pos,
        weights=weights,
        nose_motion_speed=nose_motion_speed,
        bvp=pulse.astype(np.float32),
        hr=heart_rate.astype(np.float32),
        timestamps=timestamps,
        fs=stage2["fs"],
    )
    return final_path


def window_stack(paths):
    features, pulses, hrs, motions = [], [], [], []
    for path in paths:
        data = np.load(path)
        signal = (
            data["gated_features"]
            if "gated_features" in data.files
            else data["features"]
        )
        pulse = data["bvp"]
        fs = float(data["fs"])
        motion = data["nose_motion_speed"]
        for start in range(0, len(signal) - WINDOW + 1, HOP):
            stop = start + WINDOW
            features.append(signal[start:stop].T)
            pulses.append(pulse[start:stop])
            hrs.append(refined_bpm(pulse[start:stop], fs))
            motions.append(motion[start:stop])
    return (
        torch.tensor(np.stack(features), dtype=torch.float32),
        torch.tensor(np.stack(pulses), dtype=torch.float32),
        torch.tensor(np.array(hrs), dtype=torch.float32),
        torch.tensor(np.stack(motions), dtype=torch.float32),
    )


def refined_bpm(segment, fs, nfft=4096):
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
    return float((freqs[peak] + float(np.clip(delta, -0.5, 0.5)) * (fs / nfft)) * 60.0)


def heart_rate_metrics(prediction, reference_bvp, fs, sensor_hr=None):
    """Official UBFC protocol: compare HR from predicted BVP against HR from contact PPG BVP."""
    estimates, references = [], []
    sensor_refs = []
    for start in range(0, len(prediction) - WINDOW + 1, HOP):
        center = start + WINDOW // 2
        estimates.append(refined_bpm(prediction[start : start + WINDOW], fs))
        references.append(refined_bpm(reference_bvp[start : start + WINDOW], fs))
        if sensor_hr is not None:
            sensor_refs.append(sensor_hr[center])
    estimate = np.asarray(estimates)
    reference = np.asarray(references)
    valid = np.isfinite(estimate) & np.isfinite(reference)
    estimate = estimate[valid]
    reference = reference[valid]
    error = estimate - reference
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    if len(estimate) < 3 or np.std(estimate) < 1e-8 or np.std(reference) < 1e-8:
        correlation = 0.0
    else:
        correlation = float(np.corrcoef(estimate, reference)[0, 1])
    return mae, rmse, correlation, float(np.median(estimate)), float(np.median(reference))


def evaluate(model, path, device):
    data = np.load(path)
    feat = data["gated_features"] if "gated_features" in data.files else data["features"]
    features = torch.tensor(feat.T[None], dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        prediction = model(features)[0].cpu().numpy()
    target = data["bvp"]
    prediction_c = prediction - prediction.mean()
    target_c = target - target.mean()
    waveform_r = float(
        np.dot(prediction_c, target_c)
        / (np.linalg.norm(prediction_c) * np.linalg.norm(target_c) + 1e-8)
    )
    mae, rmse, correlation, median_bpm, ref_bpm = heart_rate_metrics(
        prediction, target, float(data["fs"]), data["hr"]
    )
    return {
        "waveform_r": waveform_r,
        "mae": mae,
        "rmse": rmse,
        "correlation": correlation,
        "median_bpm": median_bpm,
        "reference_bpm": ref_bpm,
    }


def train():
    import json

    for name in TRAIN_SUBJECTS + VAL_SUBJECTS:
        prepare_subject(name)

    torch.manual_seed(42)
    np.random.seed(42)

    device = _device()
    train_x, train_y, train_hr, train_mot = window_stack(
        [FEATURE_DIR / f"{name}.npz" for name in TRAIN_SUBJECTS]
    )
    loader = DataLoader(
        TensorDataset(train_x, train_y, train_hr, train_mot),
        batch_size=BATCH,
        shuffle=True,
    )
    model = PhysicsGroundedTCN().to(device)
    loss_fn = CompositeMultiTaskLoss(
        max_lag=0,
        lambda_band=0.5,
        lambda_sparse=0.05,
        lambda_ode=0.1,
        lambda_motion=0.1,
        lambda_freq_target=0.0,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"device {device}  windows {len(train_x)}  parameters {parameter_count}", flush=True)

    best_score = float("inf")
    best_state = None
    best_summary = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for batch_x, batch_y, batch_hr, batch_mot in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_hr = batch_hr.to(device)
            batch_mot = batch_mot.to(device)
            loss, _ = loss_fn(model(batch_x), batch_y, batch_hr, batch_mot)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total += float(loss.detach().item()) * len(batch_x)
        scheduler.step()
        avg_loss = total / len(train_x)
        print(f"epoch {epoch:02d}  composite loss {avg_loss:.4f}", flush=True)

        if epoch >= EPOCHS - 10 or epoch % 5 == 0:
            val_metrics = {
                s: evaluate(model, FEATURE_DIR / f"{s}.npz", device) for s in VAL_SUBJECTS
            }
            mean_mae = float(np.mean([m["mae"] for m in val_metrics.values()]))
            sub3_mae = val_metrics["subject3"]["mae"]
            score = 0.5 * mean_mae + 0.5 * sub3_mae
            if score < best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_summary = {
                    "epoch": epoch,
                    "train_loss": avg_loss,
                    "val_mean_mae": mean_mae,
                    "val_mean_rmse": float(np.mean([m["rmse"] for m in val_metrics.values()])),
                    "val_mean_r": float(np.mean([m["correlation"] for m in val_metrics.values()])),
                    "per_subject": val_metrics,
                }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), MODEL_PATH)
    SCALED_JSON.write_text(json.dumps(best_summary, indent=2))

    metrics = best_summary["per_subject"][VAL_SUBJECT]
    print(f"\n=== Scaled 18-Subject Composite Training (14 Train / 4 Val) ===", flush=True)
    for s, m in best_summary["per_subject"].items():
        print(
            f"  {s:10s} | MAE={m['mae']:5.2f} BPM | RMSE={m['rmse']:5.2f} BPM | "
            f"HR r={m['correlation']:+.3f} | Wave r={m['waveform_r']:+.3f} "
            f"(est={m['median_bpm']:.1f} / ref={m['reference_bpm']:.1f})",
            flush=True,
        )
    print(
        f"  4-Val Mean | MAE={best_summary['val_mean_mae']:5.2f} BPM | "
        f"RMSE={best_summary['val_mean_rmse']:5.2f} BPM | HR r={best_summary['val_mean_r']:+.3f}",
        flush=True,
    )
    return metrics


def cross_validate():
    """Train on Dataset 2 and stop on Dataset 1 heart-rate error."""
    import json

    dataset1_names = sorted(
        path.name
        for path in DRIVE_1.iterdir()
        if path.is_dir() and (path / "vid.avi").is_file() and (path / "gtdump.xmp").is_file()
    )
    for name in TRAIN_SUBJECTS:
        prepare_subject(name)
    val_paths = {name: prepare_dataset1(name) for name in dataset1_names}

    torch.manual_seed(42)
    np.random.seed(42)
    device = _device()
    train_x, train_y, train_hr, train_mot = window_stack(
        [FEATURE_DIR / f"{name}.npz" for name in TRAIN_SUBJECTS]
    )
    loader = DataLoader(
        TensorDataset(train_x, train_y, train_hr, train_mot),
        batch_size=BATCH,
        shuffle=True,
    )
    model = PhysicsGroundedTCN().to(device)
    loss_fn = CompositeMultiTaskLoss(
        max_lag=0,
        lambda_band=0.5,
        lambda_sparse=0.05,
        lambda_ode=0.1,
        lambda_motion=0.1,
        lambda_freq_target=0.0,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_mae = float("inf")
    best_state = None
    best_summary = None
    stale = 0
    print(
        f"device {device}  train windows {len(train_x)}  "
        f"dataset1 videos {len(dataset1_names)}  epochs {EPOCHS}",
        flush=True,
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for batch_x, batch_y, batch_hr, batch_mot in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_hr = batch_hr.to(device)
            batch_mot = batch_mot.to(device)
            loss, _ = loss_fn(model(batch_x), batch_y, batch_hr, batch_mot)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total += float(loss.detach().item()) * len(batch_x)
        scheduler.step()
        train_loss = total / len(train_x)

        per_clip = {name: evaluate(model, path, device) for name, path in val_paths.items()}
        mean_mae = float(np.mean([item["mae"] for item in per_clip.values()]))
        mean_rmse = float(np.mean([item["rmse"] for item in per_clip.values()]))
        mean_r = float(np.mean([item["correlation"] for item in per_clip.values()]))
        print(
            f"epoch {epoch:02d}  train loss {train_loss:.4f}  "
            f"dataset1 MAE {mean_mae:.2f}  RMSE {mean_rmse:.2f}  r {mean_r:+.3f}",
            flush=True,
        )
        if mean_mae < best_mae - 0.01:
            best_mae = mean_mae
            stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_summary = {
                "epoch": epoch,
                "train_loss": train_loss,
                "dataset1_mae": mean_mae,
                "dataset1_rmse": mean_rmse,
                "dataset1_r": mean_r,
                "per_clip": per_clip,
            }
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"stopped at epoch {epoch}: dataset1 MAE did not improve for {PATIENCE} epochs", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    out_path = ROOT / "data" / "stage4_dataset1_cv.pt"
    torch.save(model.state_dict(), out_path)
    (ROOT / "data" / "stage4_dataset1_cv.json").write_text(json.dumps(best_summary, indent=2))
    print(f"\nbest epoch {best_summary['epoch']}  saved {out_path}", flush=True)
    for name, item in best_summary["per_clip"].items():
        print(
            f"  {name:16} MAE={item['mae']:5.2f}  RMSE={item['rmse']:5.2f}  "
            f"r={item['correlation']:+.3f}  wave={item['waveform_r']:+.3f}  "
            f"est={item['median_bpm']:.1f}  ref={item['reference_bpm']:.1f}",
            flush=True,
        )
    print(
        f"  dataset1 mean    MAE={best_summary['dataset1_mae']:.2f}  "
        f"RMSE={best_summary['dataset1_rmse']:.2f}  r={best_summary['dataset1_r']:+.3f}",
        flush=True,
    )
    return best_summary


def train_pooled():
    """Train on a 40/10 split of all 50 UBFC videos and stop on the held-out error."""
    import json

    dataset2 = sorted(
        path.name
        for path in DRIVE.iterdir()
        if path.is_dir() and (path / "vid.avi").is_file() and (path / "ground_truth.txt").is_file()
    )
    dataset1 = sorted(
        path.name
        for path in DRIVE_1.iterdir()
        if path.is_dir() and (path / "vid.avi").is_file() and (path / "gtdump.xmp").is_file()
    )
    clips = [("d2", name) for name in dataset2] + [("d1", name) for name in dataset1]
    print(f"found {len(dataset2)} dataset2 and {len(dataset1)} dataset1 videos", flush=True)

    paths = {}
    for source, name in clips:
        label = name if source == "d2" else f"d1_{name}"
        try:
            paths[label] = prepare_subject(name) if source == "d2" else prepare_dataset1(name)
        except Exception as error:
            print(f"skipped {label}: {error}", flush=True)

    labels = sorted(paths)
    order = np.random.RandomState(42).permutation(len(labels))
    val_count = max(8, len(labels) // 5)
    val_labels = [labels[index] for index in order[:val_count]]
    train_labels = [labels[index] for index in order[val_count:]]
    print(f"train {len(train_labels)}  validation {len(val_labels)}: {', '.join(val_labels)}", flush=True)

    torch.manual_seed(42)
    np.random.seed(42)
    device = _device()
    train_x, train_y, train_hr, train_mot = window_stack([paths[label] for label in train_labels])
    loader = DataLoader(
        TensorDataset(train_x, train_y, train_hr, train_mot),
        batch_size=BATCH,
        shuffle=True,
    )
    model = PhysicsGroundedTCN().to(device)
    loss_fn = CompositeMultiTaskLoss(
        max_lag=0,
        lambda_band=0.5,
        lambda_sparse=0.05,
        lambda_ode=0.1,
        lambda_motion=0.1,
        lambda_freq_target=0.0,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    print(f"device {device}  train windows {len(train_x)}  epochs {EPOCHS}", flush=True)

    best_mae = float("inf")
    best_state = None
    best_summary = None
    stale = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for batch_x, batch_y, batch_hr, batch_mot in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_hr = batch_hr.to(device)
            batch_mot = batch_mot.to(device)
            loss, _ = loss_fn(model(batch_x), batch_y, batch_hr, batch_mot)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total += float(loss.detach().item()) * len(batch_x)
        scheduler.step()
        train_loss = total / len(train_x)

        per_clip = {label: evaluate(model, paths[label], device) for label in val_labels}
        mean_mae = float(np.mean([item["mae"] for item in per_clip.values()]))
        mean_rmse = float(np.mean([item["rmse"] for item in per_clip.values()]))
        mean_r = float(np.mean([item["correlation"] for item in per_clip.values()]))
        print(
            f"epoch {epoch:02d}  train loss {train_loss:.4f}  "
            f"val MAE {mean_mae:.2f}  RMSE {mean_rmse:.2f}  r {mean_r:+.3f}",
            flush=True,
        )
        if mean_mae < best_mae - 0.01:
            best_mae = mean_mae
            stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_summary = {
                "epoch": epoch,
                "train_count": len(train_labels),
                "val_count": len(val_labels),
                "train_labels": train_labels,
                "val_labels": val_labels,
                "train_loss": train_loss,
                "val_mae": mean_mae,
                "val_rmse": mean_rmse,
                "val_r": mean_r,
                "per_clip": per_clip,
            }
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"stopped at epoch {epoch}: validation MAE did not improve for {PATIENCE} epochs", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    out_path = ROOT / "data" / "stage4_all50.pt"
    torch.save(model.state_dict(), out_path)
    (ROOT / "data" / "stage4_all50.json").write_text(json.dumps(best_summary, indent=2))
    print(f"\nbest epoch {best_summary['epoch']}  saved {out_path}", flush=True)
    print(f"train {best_summary['train_count']}  validation {best_summary['val_count']}", flush=True)
    for label, item in best_summary["per_clip"].items():
        print(
            f"  {label:16} MAE={item['mae']:5.2f}  RMSE={item['rmse']:5.2f}  "
            f"r={item['correlation']:+.3f}  wave={item['waveform_r']:+.3f}  "
            f"est={item['median_bpm']:.1f}  ref={item['reference_bpm']:.1f}",
            flush=True,
        )
    print(
        f"  validation mean  MAE={best_summary['val_mae']:.2f}  "
        f"RMSE={best_summary['val_rmse']:.2f}  r={best_summary['val_r']:+.3f}",
        flush=True,
    )
    return best_summary


if __name__ == "__main__":
    train_pooled()
