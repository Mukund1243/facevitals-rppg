#!/usr/bin/env python3
"""Generate deterministic, landmark-aligned C7 masked-face videos for UBFC rPPG.

Reads clean UBFC source videos (DATASET_1 + DATASET_2), detects facial landmarks
on unmasked frames with MediaPipe FaceLandmarker, overlays a randomized black (0)
or white (255) lower-face occlusion mask with cheek/nose boundary randomness,
encodes to MP4 (libx264 CRF 12, yuv420p) via ffmpeg, copies ground truth
untouched, and records metadata in sidecar.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "face_landmarker.task"
DEFAULT_SOURCE_ROOT = Path(os.environ.get("FACEVITALS_DATA", "/Volumes/My Passport")) / "UBFC"

GLOBAL_SEED = 202707

# Clockwise contour: nose bridge, malar cheeks, jawline, chin.
# Forehead, glabella, and infraorbital periocular ROIs stay outside the polygon.
UPPER_MASK_INDICES = [137, 123, 50, 101, 36, 198, 197, 420, 266, 330, 280, 352, 361]
LOWER_MASK_INDICES = [288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132]
FULL_MASK_INDICES = UPPER_MASK_INDICES + LOWER_MASK_INDICES

LEFT_CHEEK_UPPER = [123, 50, 101, 36]
RIGHT_CHEEK_UPPER = [266, 330, 280, 352]
NOSE_BRIDGE_FLANKS = [198, 420]
JITTER_CONTROL_INDICES = [50, 101, 36, 198, 197, 420, 266, 330, 280]
LOWER_FACE_REF_INDICES = [
    137, 123, 50, 101, 36, 198, 6, 420, 266, 330, 280, 352, 361,
    288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132,
]

INDEX_POS = {lm_idx: pos for pos, lm_idx in enumerate(FULL_MASK_INDICES)}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate,avg_frame_rate,nb_frames,width,height,duration",
        "-show_entries",
        "format=duration,size,bit_rate",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    payload = json.loads(result.stdout)
    stream = payload["streams"][0]
    fmt = payload.get("format", {})

    def _parse_fps(rate_str: str | None) -> tuple[str, float]:
        if not rate_str or rate_str == "0/0":
            return "30/1", 30.0
        return rate_str, float(Fraction(rate_str))

    r_str, r_float = _parse_fps(stream.get("r_frame_rate"))
    avg_str, avg_float = _parse_fps(stream.get("avg_frame_rate"))
    return {
        "r_frame_rate": r_str,
        "r_fps": r_float,
        "avg_frame_rate": avg_str,
        "avg_fps": avg_float,
        "nb_frames": int(stream["nb_frames"]) if stream.get("nb_frames") else None,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "duration_s": float(stream.get("duration") or fmt.get("duration") or 0.0),
        "size_bytes": int(fmt["size"]) if fmt.get("size") else path.stat().st_size,
        "bit_rate_bps": int(fmt["bit_rate"]) if fmt.get("bit_rate") else None,
    }


def discover_clips(source_root: Path) -> list[dict]:
    clips: list[dict] = []
    dataset1 = source_root / "DATASET_1"
    if dataset1.is_dir():
        for entry in sorted(dataset1.iterdir(), key=lambda p: p.name):
            if entry.is_dir() and (entry / "vid.avi").is_file() and (entry / "gtdump.xmp").is_file():
                clips.append(
                    {
                        "dataset": "DATASET_1",
                        "subject": entry.name,
                        "video": entry / "vid.avi",
                        "gt_file": entry / "gtdump.xmp",
                        "gt_name": "gtdump.xmp",
                    }
                )

    for name in ("DATASET_2", "PURE"):  # PURE: sessions converted to UBFC-D2 layout (pure_to_ubfc_layout.py)
        dataset2 = source_root / name
        if not dataset2.is_dir():
            continue
        for entry in sorted(dataset2.iterdir(), key=lambda p: p.name):
            if entry.is_dir() and (entry / "vid.avi").is_file() and (entry / "ground_truth.txt").is_file():
                clips.append(
                    {
                        "dataset": name,
                        "subject": entry.name,
                        "video": entry / "vid.avi",
                        "gt_file": entry / "ground_truth.txt",
                        "gt_name": "ground_truth.txt",
                    }
                )
    return clips


def assign_clip_configs(clips: list[dict], seed: int = GLOBAL_SEED) -> dict[tuple[str, str], dict]:
    """Balanced black (0) / white (255) fill plus per-clip geometry, all seeded."""
    count = len(clips)
    master_rng = np.random.default_rng(np.random.SeedSequence(seed))
    fill_pool = np.array(([0] * (count // 2)) + ([255] * (count - count // 2)), dtype=np.int32)
    master_rng.shuffle(fill_pool)

    configs: dict[tuple[str, str], dict] = {}
    for index, clip in enumerate(clips):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        fill_val = int(fill_pool[index])
        configs[(clip["dataset"], clip["subject"])] = {
            "clip_index": index,
            "seed_tuple": [seed, index],
            "fill_value": fill_val,
            "fill_mode": "black_0" if fill_val == 0 else "white_255",
            "nose_fit_t": float(rng.uniform(-0.45, 0.55)),
            "cheek_offset_frac": float(rng.uniform(-0.040, 0.040)),
            "asymmetry_frac": float(rng.uniform(-0.025, 0.025)),
            "jaw_pad_frac": float(rng.uniform(0.030, 0.055)),
            "edge_noise_prob": float(rng.uniform(0.18, 0.32)),
            "scatter_prob": float(rng.uniform(0.02, 0.06)),
        }
    return configs


def build_mask_polygon(
    coords: np.ndarray,
    clip_cfg: dict,
    frame_rng: np.random.Generator,
) -> np.ndarray:
    """Lower-face mask polygon with nose/cheek fit variation and small edge jitter."""
    face_h = max(float(np.linalg.norm(coords[10] - coords[152])), 20.0)
    poly = coords[FULL_MASK_INDICES].astype(np.float64).copy()

    t = clip_cfg["nose_fit_t"]
    if t < 0:
        nose_pt = coords[197] + (-t) * (coords[6] - coords[197])
    else:
        nose_pt = coords[197] + t * (coords[195] - coords[197])
    delta_nose_y = float(nose_pt[1] - coords[197, 1])
    poly[INDEX_POS[197], 1] = nose_pt[1]
    for flank in NOSE_BRIDGE_FLANKS:
        poly[INDEX_POS[flank], 1] += 0.55 * delta_nose_y

    base_cheek_dy = clip_cfg["cheek_offset_frac"] * face_h
    asym_dy = clip_cfg["asymmetry_frac"] * face_h
    for landmark in LEFT_CHEEK_UPPER:
        poly[INDEX_POS[landmark], 1] += base_cheek_dy + asym_dy
    for landmark in RIGHT_CHEEK_UPPER:
        poly[INDEX_POS[landmark], 1] += base_cheek_dy - asym_dy

    jaw_center = np.mean(coords[LOWER_MASK_INDICES], axis=0)
    jaw_pad = clip_cfg["jaw_pad_frac"] * face_h
    for landmark in LOWER_MASK_INDICES:
        pos = INDEX_POS[landmark]
        vec = poly[pos] - jaw_center
        norm = float(np.linalg.norm(vec))
        if norm > 1e-3:
            poly[pos] += (vec / norm) * jaw_pad
        poly[pos, 1] += 0.35 * jaw_pad

    jitter_sigma = min(2.0, 0.008 * face_h)
    for landmark in JITTER_CONTROL_INDICES:
        pos = INDEX_POS[landmark]
        dx, dy = np.clip(frame_rng.normal(0.0, jitter_sigma, size=2), -3.0, 3.0)
        poly[pos, 0] += dx
        poly[pos, 1] += dy

    return poly


def apply_mask_to_frame(
    frame_bgr: np.ndarray,
    coords: np.ndarray,
    clip_cfg: dict,
    frame_rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Solid 0 or 255 interior, with dropout and scatter only near the boundary."""
    height, width, _ = frame_bgr.shape
    poly = build_mask_polygon(coords, clip_cfg, frame_rng)
    poly_i32 = np.round(poly).astype(np.int32)

    x_min = max(0, int(np.min(poly_i32[:, 0])) - 6)
    y_min = max(0, int(np.min(poly_i32[:, 1])) - 6)
    x_max = min(width, int(np.max(poly_i32[:, 0])) + 7)
    y_max = min(height, int(np.max(poly_i32[:, 1])) + 7)
    if x_max <= x_min or y_max <= y_min:
        return frame_bgr, 0.0

    local_h, local_w = y_max - y_min, x_max - x_min
    local_poly = poly_i32 - [x_min, y_min]
    base_mask = np.zeros((local_h, local_w), dtype=np.uint8)
    cv2.fillPoly(base_mask, [local_poly], 255)

    kernel = np.ones((3, 3), dtype=np.uint8)
    core_mask = cv2.erode(base_mask, kernel, iterations=1)
    edge_band = (base_mask > 0) & (core_mask == 0)
    outer_band = (cv2.dilate(base_mask, kernel, iterations=2) > 0) & (base_mask == 0)

    keep_edge = frame_rng.random((local_h, local_w)) >= clip_cfg["edge_noise_prob"]
    add_scatter = frame_rng.random((local_h, local_w)) < clip_cfg["scatter_prob"]
    final_local_mask = (core_mask > 0) | (edge_band & keep_edge) | (outer_band & add_scatter)

    out_frame = frame_bgr.copy()
    fill_val = int(clip_cfg["fill_value"])
    roi_view = out_frame[y_min:y_max, x_min:x_max]
    roi_view[final_local_mask] = (fill_val, fill_val, fill_val)

    lower_pts = np.round(coords[LOWER_FACE_REF_INDICES]).astype(np.int32) - [x_min, y_min]
    lower_ref = np.zeros((local_h, local_w), dtype=np.uint8)
    cv2.fillPoly(lower_ref, [lower_pts], 255)
    lower_area = int(np.count_nonzero(lower_ref))
    if lower_area == 0:
        return out_frame, 0.0
    occ_area = int(np.count_nonzero((lower_ref > 0) & final_local_mask))
    return out_frame, float(occ_area / lower_area)


def process_clip(
    clip: dict,
    clip_cfg: dict,
    output_root: Path,
    model_path: Path,
    overwrite: bool = False,
    preview_dir: Path | None = None,
) -> dict:
    out_dir = output_root / clip["dataset"] / clip["subject"]
    out_video = out_dir / "vid.mp4"
    out_gt = out_dir / clip["gt_name"]
    out_sidecar = out_dir / "sidecar.json"

    if not overwrite and out_video.is_file() and out_sidecar.is_file() and out_gt.is_file():
        try:
            meta = json.loads(out_sidecar.read_text())
        except (OSError, ValueError):
            meta = {}
        if meta.get("frames_in") == meta.get("source_frames_ffprobe"):  # a truncated earlier read is redone
            return {"status": "skipped", "clip": f"{clip['dataset']}/{clip['subject']}"}

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_video = out_dir / "vid.tmp.mp4"
    if tmp_video.exists():
        tmp_video.unlink()

    src_info = probe_video(clip["video"])
    capture = cv2.VideoCapture(str(clip["video"]))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {clip['video']}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_float = float(capture.get(cv2.CAP_PROP_FPS)) or src_info["r_fps"]
    fps_rational = src_info["r_frame_rate"] if src_info["r_frame_rate"] != "0/0" else f"{fps_float:.6f}"
    frame_count_cap = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    landmarker = FaceLandmarker.create_from_options(
        FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.40,
            min_tracking_confidence=0.50,
        )
    )

    encoder_args = ["-c:v", "libx264", "-preset", "fast", "-crf", "12", "-pix_fmt", "yuv420p"]
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        fps_rational,
        "-i",
        "-",
        *encoder_args,
        str(tmp_video),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    frame_rng = np.random.default_rng(np.random.SeedSequence(clip_cfg["seed_tuple"] + [999]))
    prev_coords: np.ndarray | None = None
    smooth_alpha = 0.80
    frames_in = 0
    face_missing_frames = 0
    occ_ratios: list[float] = []
    last_ts_ms = -1
    preview_indices = {
        0,
        max(1, frame_count_cap // 4),
        max(2, frame_count_cap // 2),
        max(3, (3 * frame_count_cap) // 4),
    }

    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break

            ts_ms = int(round((frames_in * 1000.0) / fps_float))
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb),
                ts_ms,
            )
            if result.face_landmarks:
                detected = np.array(
                    [[lm.x * width, lm.y * height] for lm in result.face_landmarks[0]],
                    dtype=np.float32,
                )
                coords = detected if prev_coords is None else (
                    smooth_alpha * detected + (1.0 - smooth_alpha) * prev_coords
                )
                prev_coords = coords
            else:
                face_missing_frames += 1
                coords = prev_coords

            if coords is not None:
                masked_bgr, occ_ratio = apply_mask_to_frame(frame_bgr, coords, clip_cfg, frame_rng)
                occ_ratios.append(occ_ratio)
            else:
                masked_bgr = frame_bgr

            if preview_dir is not None and frames_in in preview_indices:
                preview_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(
                    str(preview_dir / f"{clip['dataset']}_{clip['subject']}_frame_{frames_in:04d}.png"),
                    masked_bgr,
                )

            assert proc.stdin is not None
            proc.stdin.write(masked_bgr.tobytes())
            frames_in += 1
    finally:
        capture.release()
        landmarker.close()
        if proc.stdin is not None:
            proc.stdin.close()
        stderr_data = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        return_code = proc.wait()
        if return_code != 0:
            raise RuntimeError(f"ffmpeg failed ({return_code}) for {clip['video']}: {stderr_data}")

    if frames_in != src_info["nb_frames"]:  # a decode that stops early (USB read stall) must not pass as a short clip
        tmp_video.unlink(missing_ok=True)
        raise RuntimeError(f"read {frames_in} of {src_info['nb_frames']} source frames: {clip['video']}")
    tmp_video.replace(out_video)
    shutil.copy2(clip["gt_file"], out_gt)
    gt_src_sha = sha256_file(clip["gt_file"])
    if sha256_file(out_gt) != gt_src_sha:
        raise RuntimeError(f"Ground truth checksum mismatch for {out_gt}")

    out_info = probe_video(out_video)
    frames_out = out_info["nb_frames"] or frames_in
    if frames_out != frames_in:
        raise RuntimeError(f"Frame count mismatch on {out_video}: in={frames_in} vs out={frames_out}")

    sidecar = {
        "constraint_id": "C7_masked",
        "label": clip_cfg["fill_mode"],
        "source_video": str(clip["video"]),
        "output_video": str(out_video),
        "ground_truth_source": str(clip["gt_file"]),
        "ground_truth_copy": str(out_gt),
        "ground_truth_sha256": gt_src_sha,
        "ground_truth_unchanged": True,
        "frames_in": frames_in,
        "frames_out": frames_out,
        "source_frames_ffprobe": src_info["nb_frames"],
        "fps_in": {"rational": src_info["r_frame_rate"], "float": round(src_info["r_fps"], 6)},
        "fps_out": {"avg_frame_rate": out_info["avg_frame_rate"], "float": round(out_info["avg_fps"], 6)},
        "width": out_info["width"],
        "height": out_info["height"],
        "duration_out_s": round(out_info["duration_s"], 6),
        "size_bytes": out_info["size_bytes"],
        "bit_rate_bps": out_info["bit_rate_bps"],
        "params": {
            "fill_value": clip_cfg["fill_value"],
            "fill_mode": clip_cfg["fill_mode"],
            "nose_fit_t": round(clip_cfg["nose_fit_t"], 4),
            "cheek_offset_frac": round(clip_cfg["cheek_offset_frac"], 4),
            "asymmetry_frac": round(clip_cfg["asymmetry_frac"], 4),
            "jaw_pad_frac": round(clip_cfg["jaw_pad_frac"], 4),
            "edge_noise_prob": round(clip_cfg["edge_noise_prob"], 4),
            "scatter_prob": round(clip_cfg["scatter_prob"], 4),
            "smooth_alpha": smooth_alpha,
            "random_seed": clip_cfg["seed_tuple"],
            "occlusion_ratio_mean": round(float(np.mean(occ_ratios)) if occ_ratios else 0.0, 4),
        },
        "random_seed": clip_cfg["seed_tuple"],
        "encoder": {"args": encoder_args, "container": "mp4"},
        "face_missing_frames": face_missing_frames,
        "hr_reference_note": "Heart-rate reference is unchanged from original UBFC contact PPG ground truth.",
        "occlusion_note": (
            "Simulated C7 lower-face mask aligned to MediaPipe landmarks with randomized "
            "nose/cheek contour perturbation and solid 0 (black) or 255 (white) occlusion."
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_sidecar.write_text(json.dumps(sidecar, indent=2) + "\n")
    return {
        "status": "done",
        "clip": f"{clip['dataset']}/{clip['subject']}",
        "fill_mode": clip_cfg["fill_mode"],
        "frames": frames_out,
        "missing_face_frames": face_missing_frames,
        "occlusion_mean": sidecar["params"]["occlusion_ratio_mean"],
        "size_mb": round(out_info["size_bytes"] / (1024 * 1024), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Generate C7 masked-face UBFC dataset.")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=None, help="default <source-root>/CONSTRAINTS/C7_masked")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--log-path", type=Path, default=None, help="default <source-root>/CONSTRAINTS/_logs/...")
    parser.add_argument("--preview-subject", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--preview-dir", type=Path, default=None)
    args = parser.parse_args()
    # Outputs follow --source-root, so a PURE run (<PURE>/AS_UBFC) never writes into the UBFC tree.
    args.output_root = args.output_root or args.source_root / "CONSTRAINTS" / "C7_masked"
    args.log_path = args.log_path or args.source_root / "CONSTRAINTS" / "_logs" / "c7_masked_run.log"

    if not args.model_path.is_file():
        raise FileNotFoundError(f"FaceLandmarker model not found: {args.model_path}")

    all_clips = discover_clips(args.source_root)
    if not all_clips:
        raise RuntimeError(f"No source clips found under {args.source_root}")

    configs = assign_clip_configs(all_clips)
    selected = all_clips
    if args.preview_subject:
        selected = [clip for clip in all_clips if clip["subject"] == args.preview_subject]
        if not selected:
            raise ValueError(f"Subject '{args.preview_subject}' not found in {args.source_root}")
    if args.limit is not None:
        selected = selected[: args.limit]

    args.log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    def _log(message: str):
        print(message, flush=True)
        with args.log_path.open("a") as handle:
            handle.write(message + "\n")

    _log(
        f"START {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
        f"selected={len(selected)}/{len(all_clips)} | output={args.output_root}"
    )

    done_count = 0
    skip_count = 0
    for index, clip in enumerate(selected, 1):
        cfg = configs[(clip["dataset"], clip["subject"])]
        t0 = time.perf_counter()
        result = process_clip(
            clip,
            cfg,
            args.output_root,
            args.model_path,
            overwrite=args.overwrite,
            preview_dir=args.preview_dir,
        )
        elapsed = time.perf_counter() - t0
        if result["status"] == "skipped":
            skip_count += 1
            _log(f"[{index:02d}/{len(selected):02d}] SKIP {result['clip']}")
        else:
            done_count += 1
            _log(
                f"[{index:02d}/{len(selected):02d}] DONE {result['clip']} | "
                f"{result['fill_mode']} | frames={result['frames']} | "
                f"occ={result['occlusion_mean']:.2f} | missing={result['missing_face_frames']} | "
                f"{result['size_mb']} MB | {elapsed:.1f}s"
            )

    _log(
        f"FINISH done={done_count} skipped={skip_count} "
        f"elapsed={time.perf_counter() - started:.1f}s"
    )


if __name__ == "__main__":
    main()
