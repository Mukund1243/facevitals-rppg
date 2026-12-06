"""Video -> Stage 1 ROIs -> Stage 2 POS features -> Stage 3 gating -> one cached npz per clip.

Reuses the original stage code unchanged and adds what constraint clips need:
  * namespaced cache paths (a C1 clip can never load the clean subject3.npz),
  * frame clocks from timestamps.csv for the VFR low-fps tier,
  * face-loss gaps: short gaps (<= 0.5 s) are interpolated, longer gaps are
    interpolated too (so the spline runs) but marked invalid in `valid`.

CLI (run from the repo root, one drive job at a time):
  caffeinate -i .venv/bin/python -m experiments.common.extract --conditions C1_lowlight C7_masked
"""

import argparse
import json
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from experiments.common import datasets, paths
from stage1 import GeometricOpticalFrontEnd
from stage2 import LocalPOSPreprocessor
from stage4 import _compute_gated_and_motion, strictly_increasing

MAX_FILLED_GAP_S = 0.5
EXTRACT_LOG = paths.CACHE / "extract_log.jsonl"


class NoFaceError(RuntimeError):
    """Raised when fewer than two frames of a clip contain a usable face."""


def feature_path(clip: datasets.Clip) -> Path:
    """Clean UBFC clips reuse the original cache; everything else is namespaced."""
    if isinstance(clip, datasets.PureLayoutClip):  # read as UBFC layout, cached with the PURE features
        return paths.FEATURES / "pure" / clip.condition / f"{clip.clip_id}.npz"
    if clip.dataset == "ubfc" and clip.condition == "clean":
        return paths.CLEAN_UBFC_FEATURES / f"{clip.legacy_label}.npz"
    return paths.FEATURES / clip.dataset / clip.condition / f"{clip.clip_id}.npz"


def stage1_rois(clip):
    """Per-frame ROI means and nose position; NaN rows where no face was found."""
    frames, times, fps = datasets.open_frames(clip)
    n_frames = len(times)
    roi_rgb = np.full((n_frames, 7, 3), np.nan, dtype=np.float32)
    nose_xy = np.full((n_frames, 2), np.nan, dtype=np.float32)
    front_end = GeometricOpticalFrontEnd(model_path=paths.LANDMARKER)
    last_ms = -1
    n_read = 0
    try:
        for index, frame in zip(range(n_frames), frames):
            n_read += 1
            timestamp_ms = max(int(round(times[index] * 1000.0)), last_ms + 1)
            last_ms = timestamp_ms
            means, nose = front_end.process_frame(frame, timestamp_ms)
            if means is not None:
                roi_rgb[index] = means
                nose_xy[index] = nose
    finally:
        frames.close()
        front_end.close()
    if n_read < n_frames - 1:  # a decode that stops early (USB read stall); 1 frame slack for header miscounts
        raise RuntimeError(f"{clip.video}: decoded {n_read} of {n_frames} frames")
    return times[:n_read], roi_rgb[:n_read], nose_xy[:n_read], fps


def fill_gaps(times: np.ndarray, roi_rgb: np.ndarray, nose_xy: np.ndarray, max_gap_s: float = MAX_FILLED_GAP_S):
    """Interpolate missing-face frames; return (roi, nose, valid) with valid=False inside long gaps."""
    detected = np.isfinite(roi_rgb).all(axis=(1, 2)) & np.isfinite(nose_xy).all(axis=1)
    if detected.sum() < 2:
        raise NoFaceError(f"face found in {int(detected.sum())} of {len(times)} frames")

    t_ok = times[detected]
    roi_filled = np.empty_like(roi_rgb, dtype=np.float64)
    for roi in range(roi_rgb.shape[1]):
        for ch in range(roi_rgb.shape[2]):
            roi_filled[:, roi, ch] = np.interp(times, t_ok, roi_rgb[detected, roi, ch])
    nose_filled = np.column_stack(
        [np.interp(times, t_ok, nose_xy[detected, axis]) for axis in range(2)]
    )

    valid = detected.copy()
    missing = np.flatnonzero(~detected)
    if len(missing):
        # Group consecutive missing frames into runs and keep the short ones as valid.
        breaks = np.flatnonzero(np.diff(missing) > 1)
        for run in np.split(missing, breaks + 1):
            before = times[run[0] - 1] if run[0] > 0 else times[run[0]]
            after = times[run[-1] + 1] if run[-1] + 1 < len(times) else times[run[-1]]
            inside = run[0] > 0 and run[-1] + 1 < len(times)
            if inside and after - before <= max_gap_s:
                valid[run] = True
    return roi_filled, nose_filled, valid


def contact_on_grid(clip: datasets.Clip, t_grid: np.ndarray):
    """Contact PPG and displayed HR resampled onto the 30 Hz feature clock."""
    t_contact, ppg, hr = datasets.load_contact(clip)
    t_contact = strictly_increasing(t_contact)
    query = np.clip(t_grid, t_contact[0], t_contact[-1])
    bvp = CubicSpline(t_contact, ppg)(query)
    heart_rate = np.interp(query, t_contact, hr)
    return bvp.astype(np.float32), heart_rate.astype(np.float32)


def build_features(times, roi_filled, nose_filled, valid, clip: datasets.Clip) -> dict:
    pre = LocalPOSPreprocessor()
    t30, rgb30 = pre.resample(times, roi_filled)
    _, nose30 = pre.resample(times, nose_filled)
    valid30 = np.interp(t30, strictly_increasing(times), valid.astype(np.float64)) > 0.5
    features, _, pos = pre.compute_local_pos(rgb30)
    stage2 = {
        "features": features.astype(np.float32),
        "pos": pos.astype(np.float32),
        "nose_xy": nose30.astype(np.float32),
        "fs": np.array(pre.target_fs),
    }
    gated_features, gated_pos, weights, motion = _compute_gated_and_motion(stage2)
    bvp, hr = contact_on_grid(clip, t30)
    return {
        "features": stage2["features"],
        "gated_features": gated_features,
        "gated_pos": gated_pos,
        "weights": weights,
        "nose_motion_speed": motion,
        "bvp": bvp,
        "hr": hr,
        "timestamps": t30,
        "fs": stage2["fs"],
        "valid": valid30,
    }


def extract_clip(clip: datasets.Clip, out_path: Path, stage1_out: Path | None = None) -> dict:
    """Extract one clip and write its npz. Returns a log record with timing and coverage.

    stage1_out, if given, also keeps the per-frame Stage-1 output (times, roi_rgb, nose_xy; NaN rows
    where no face was found), which the real-time replay needs."""
    start = time.time()
    times, roi_rgb, nose_xy, capture_fps = stage1_rois(clip)
    stage1_s = time.time() - start
    if stage1_out is not None:
        stage1_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(stage1_out, timestamps=times, roi_rgb=roi_rgb, nose_xy=nose_xy)
    roi_filled, nose_filled, valid = fill_gaps(times, roi_rgb, nose_xy)
    arrays = build_features(times, roi_filled, nose_filled, valid, clip)
    detected = int(np.isfinite(roi_rgb).all(axis=(1, 2)).sum())
    meta = {
        "dataset": clip.dataset,
        "condition": clip.condition,
        "clip_id": clip.clip_id,
        "subject": clip.subject,
        "video": str(clip.video),
        "frames": int(len(times)),
        "detected_frames": detected,
        "valid_fraction_30hz": float(np.mean(arrays["valid"])),
        "duration_s": float(times[-1] - times[0]) if len(times) > 1 else 0.0,
        "capture_fps": capture_fps,
        "stage1_seconds": round(stage1_s, 2),
        "total_seconds": round(time.time() - start, 2),
    }
    meta["stage1_fps"] = round(meta["frames"] / max(stage1_s, 1e-6), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
    tmp.replace(out_path)
    return meta


def _log(record: dict) -> None:
    EXTRACT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with EXTRACT_LOG.open("a") as fh:
        fh.write(json.dumps(record) + "\n")


def backup_to_drive() -> None:
    """Copy the local feature cache to the drive (small; run after a batch, never concurrently)."""
    # copyfile, not the default copy2: exFAT rejects the metadata copy with EINVAL.
    shutil.copytree(paths.FEATURES, paths.DRIVE_BACKUP / "features", dirs_exist_ok=True,
                    copy_function=shutil.copyfile)


def _clip_groups(dataset: str, conditions: list[str]) -> list[tuple[str, list]]:
    if dataset == "ubfc":
        return [(condition, datasets.ubfc_clips(condition)) for condition in conditions]
    if dataset == "pure":
        return [("pure", datasets.pure_clips())]
    if dataset == "pure_layout":  # converted PURE sessions / their constraint clips, by condition
        return [(condition, datasets.pure_layout_clips(condition)) for condition in conditions]
    if dataset == "ubfc_phys":
        return [("ubfc_phys", datasets.phys_clips())]
    raise ValueError(f"unknown dataset {dataset!r}")


def complete_marker(dataset: str, condition: str) -> Path:
    return paths.FEATURES / dataset / condition / "_complete.json"


def failed_clips(dataset: str, condition: str) -> list[str]:
    """Clip ids whose extraction failed (e.g. no face) and that still have no npz."""
    if not EXTRACT_LOG.is_file():
        return []
    failed = set()
    for line in EXTRACT_LOG.read_text().splitlines():
        rec = json.loads(line)
        # PURE-layout clips reuse UBFC condition names, so the dataset must match too (old records: ubfc)
        if rec.get("status") == "failed" and rec.get("condition") == condition and rec.get("dataset", "ubfc") == dataset:
            failed.add(rec["clip_id"])
    folder = paths.FEATURES / ("pure" if dataset == "pure_layout" else dataset) / condition
    return sorted(c for c in failed if not (folder / f"{c}.npz").is_file())


def require_complete(conditions) -> None:
    """Refuse to train/evaluate on a condition whose extraction has not finished."""
    missing = [c for c in conditions if c != "clean" and not complete_marker("ubfc", c).is_file()]
    if missing:
        raise SystemExit(f"extraction not finished for {missing}; run experiments.common.extract first")


def run(dataset: str, conditions: list[str], only: set[str] | None, limit: int | None) -> dict:
    counts = {"done": 0, "skipped": 0, "failed": 0}
    for condition, clips in _clip_groups(dataset, conditions):
        if only:
            clips = [c for c in clips if c.clip_id in only]
        if limit:
            clips = clips[:limit]
        print(f"[{condition}] {len(clips)} clips", flush=True)
        group_failed = []
        for number, clip in enumerate(clips, 1):
            out = feature_path(clip)
            if out.is_file():
                counts["skipped"] += 1
                continue
            try:
                meta = extract_clip(clip, out)
                counts["done"] += 1
                _log({"status": "ok", **meta, "dataset": dataset})  # the run's dataset, e.g. pure_layout
                print(
                    f"  [{number}/{len(clips)}] {clip.clip_id}: {meta['frames']} frames, "
                    f"face {meta['detected_frames']}, valid {meta['valid_fraction_30hz']:.2f}, "
                    f"{meta['stage1_fps']:.1f} fps, {meta['total_seconds']:.0f}s",
                    flush=True,
                )
            except Exception as error:  # one bad clip must not stop a long batch; it is logged
                counts["failed"] += 1
                group_failed.append(clip.clip_id)
                _log({"status": "failed", "dataset": dataset, "condition": condition, "clip_id": clip.clip_id,
                      "error": repr(error), "trace": traceback.format_exc(limit=3)})
                print(f"  [{number}/{len(clips)}] {clip.clip_id}: FAILED {error!r}", flush=True)
        if dataset == "pure_layout" and condition != datasets.PURE_CONVERTED:
            missing = ({c.name for c in datasets.pure_layout_clips(datasets.PURE_CONVERTED)}
                       - {c.name for c in clips})
            if missing:  # an interrupted generator run lacks the last (09-10) sessions; never test on it
                print(f"  [{condition}] NOT marked complete: {len(missing)} converted sessions missing, "
                      f"e.g. {sorted(missing)[:5]}", flush=True)
                continue
        if not only and not limit and clips:
            # Marks the condition as fully attempted; training refuses conditions without it.
            marker_condition = condition if dataset in ("ubfc", "pure_layout") else "clean"
            marker = complete_marker("pure" if dataset == "pure_layout" else dataset, marker_condition)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps({"clips": sorted(c.clip_id for c in clips),
                                          "failed": sorted(group_failed)}, indent=1))
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="ubfc", choices=["ubfc", "pure", "pure_layout", "ubfc_phys"])
    parser.add_argument("--conditions", nargs="+", default=list(datasets.UBFC_CONDITIONS))
    parser.add_argument("--only", nargs="*", help="clip ids such as d2_subject3")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--backup", action="store_true", help="copy features to the drive at the end")
    args = parser.parse_args()
    counts = run(args.dataset, args.conditions, set(args.only) if args.only else None, args.limit)
    print(f"finished: {counts}", flush=True)
    if args.backup:
        backup_to_drive()
        print(f"backed up to {paths.DRIVE_BACKUP / 'features'}", flush=True)


if __name__ == "__main__":
    main()
