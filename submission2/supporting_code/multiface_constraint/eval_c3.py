"""Benchmark the multi-face pipeline on the exported C3 clips.

Heart rate is scored from the contact PPG waveform, never the oximeter display
column. The designated target box is row 0 of tracks.csv (the composited
crop), not the un-composited box stored in target_init.json.

    .venv/bin/python multiface_constraint/eval_c3.py
    .venv/bin/python multiface_constraint/eval_c3.py --smoke-only
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import MultiFaceHRPipeline
from signal_pipeline import DEFAULT_CHECKPOINT, BatchedMultiFaceEstimator
from stage1_multi import MultiFaceFrontEnd
from stage4 import refined_bpm
from tracker import center_inside, iou, smoke_identity_swap

DEFAULT_ROOT = Path(os.environ.get("FACEVITALS_DATA", "/Volumes/My Passport")) / "UBFC/CONSTRAINTS/OFFICIAL_EXPORT/Dataset/MultiPerson"
LAYOUTS = ("C3_side_by_side", "C3_moving_bystander", "C3_three_face")
RESULTS = HERE / "results"
HR_WINDOW_SEC = 10.0
MIN_BYSTANDER_SEC = 12.0
LEAK_GAP_BPM = 15.0


def _blank(value):
    return value is None or value == ""


def _num(value):
    if _blank(value):
        return float("nan")
    return float(value)


def _read_rows(path: Path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def _series(path: Path, time_key: str, value_key: str):
    times, values = [], []
    for row in _read_rows(path):
        times.append(float(row[time_key]))
        values.append(_num(row.get(value_key)))
    return np.asarray(times, dtype=np.float64), np.asarray(values, dtype=np.float64)


def _box(row: dict, prefix: str, present_key: str):
    if row.get(present_key, "1") in {"0", ""} or _blank(row.get(f"{prefix}_x")):
        return None
    return (
        float(row[f"{prefix}_x"]),
        float(row[f"{prefix}_y"]),
        float(row[f"{prefix}_w"]),
        float(row[f"{prefix}_h"]),
    )


def discover(root: Path, source: str = "DATASET_1"):
    clips = []
    for video in sorted(root.glob(f"C3_*/{source}/*/target_video.mp4")):
        folder = video.parent
        clips.append(
            {
                "layout": video.parents[2].name,
                "subject": folder.name,
                "video": video,
                "tracks": folder / "tracks.csv",
                "reference": folder / "reference_signal.csv",
                "bystanders": folder / "bystander_reference.csv",
                "init": folder / "target_init.json",
            }
        )
    return clips


def window_bpm(times: np.ndarray, values: np.ndarray, t_end: float, win: float = HR_WINDOW_SEC):
    if len(times) < 2:
        return float("nan")
    chosen = (times >= t_end - win) & (times <= t_end + 1e-3) & np.isfinite(values)
    if int(np.count_nonzero(chosen)) < 45:
        return float("nan")
    seg_t = times[chosen]
    seg = values[chosen]
    dt = float(np.median(np.diff(seg_t)))
    if dt <= 1e-6:
        return float("nan")
    return float(refined_bpm(seg, 1.0 / dt))


def _stats(estimate, reference):
    estimate = np.asarray(estimate, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    ok = np.isfinite(estimate) & np.isfinite(reference)
    estimate, reference = estimate[ok], reference[ok]
    if len(estimate) == 0:
        return {"mae": None, "rmse": None, "r": None, "n": 0}
    error = estimate - reference
    correlation = None
    if len(estimate) >= 3 and np.std(estimate) > 1e-8 and np.std(reference) > 1e-8:
        correlation = float(np.corrcoef(estimate, reference)[0, 1])
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "r": correlation,
        "n": int(len(estimate)),
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (np.floating, np.integer)):
        number = value.item()
        if isinstance(number, float) and not np.isfinite(number):
            return None
        return number
    return value


def smoke(root: Path, checkpoint: Path) -> BatchedMultiFaceEstimator:
    smoke_identity_swap()
    print("smoke: swapped MediaPipe order kept both track ids")
    clip = next(item for item in discover(root) if item["layout"] == "C3_side_by_side" and item["subject"] == "5-gt")
    rows = _read_rows(clip["tracks"])
    target = _box(rows[0], "target", "target_valid")
    bystander = _box(rows[0], "b1", "b1_present")
    if target is None or bystander is None:
        raise AssertionError("5-gt side-by-side frame 0 is missing a target or bystander box")
    if target[2] * target[3] >= bystander[2] * bystander[3]:
        raise AssertionError("expected the designated target crop to be smaller than the bystander")

    capture = cv2.VideoCapture(str(clip["video"]))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise AssertionError(f"could not read {clip['video']}")
    front = MultiFaceFrontEnd(num_faces=4)
    from tracker import MultiFaceTracker

    tracker = MultiFaceTracker()
    try:
        observations = front.detect(frame, 1)
    finally:
        front.close()
    if len(observations) < 2:
        raise AssertionError(f"expected both faces on frame 0, found {len(observations)}")
    tracker.update(observations, 0.0)
    if not tracker.lock_target_bbox(target):
        raise AssertionError("failed to lock the designated target")
    locked = tracker.target()
    if not center_inside(locked.bbox, target) or center_inside(locked.bbox, bystander):
        raise AssertionError(
            f"locked the wrong face: bbox={tuple(round(v, 1) for v in locked.bbox)} "
            f"target={target} bystander={bystander}"
        )
    print(
        f"smoke: locked the smaller designated face "
        f"({locked.bbox[2]:.0f}x{locked.bbox[3]:.0f}) rather than the larger bystander"
    )
    estimator = BatchedMultiFaceEstimator(checkpoint)
    print(f"smoke: loaded {estimator.checkpoint.name} on {estimator.device}")
    return estimator


def evaluate_clip(pipeline: MultiFaceHRPipeline, clip: dict, hop: int) -> dict:
    rows = _read_rows(clip["tracks"])
    target_box = _box(rows[0], "target", "target_valid")
    if target_box is None:
        for row in rows:
            target_box = _box(row, "target", "target_valid")
            if target_box is not None:
                break
    ref_t, ref_ppg = _series(clip["reference"], "time_s", "ppg")
    by_rows = _read_rows(clip["bystanders"])
    by_t = np.array([float(row["video_time_s"]) for row in by_rows], dtype=np.float64)
    by_ppg = {
        "b1": np.array([_num(row.get("b1_ppg")) for row in by_rows], dtype=np.float64),
        "b2": np.array([_num(row.get("b2_ppg")) for row in by_rows], dtype=np.float64),
    }
    meta = json.loads(clip["init"].read_text()) if clip["init"].is_file() else {}

    capture = cv2.VideoCapture(str(clip["video"]))
    if not capture.isOpened():
        raise FileNotFoundError(f"could not open {clip['video']}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    pipeline.reset(target_box, hop_dt=hop / fps)

    raw_est, kf_est, ref_est = [], [], []
    sqi, aborts = [], 0
    iou_values = []
    hit50 = hit30 = inside = considered = swaps = 0
    leak_hit = leak_tested = 0
    present = {"b1": 0, "b2": 0}
    slot_est = {"b1": [], "b2": []}
    slot_raw = {"b1": [], "b2": []}
    slot_ref = {"b1": [], "b2": []}
    target_ids = []
    trace, target_boxes = [], []  # per HR update / per frame, for the Round-1 package (.mat)
    started = time.perf_counter()
    index = 0
    try:
        while index < len(rows):
            ok, frame = capture.read()
            if not ok:
                break
            t = float(rows[index]["video_time_s"])
            state = pipeline.process_frame(frame, t, run_model=(index % hop == 0 and index > 0))
            row = rows[index]
            gt_target = _box(row, "target", "target_valid")
            gt_slots = {
                "b1": _box(row, "b1", "b1_present"),
                "b2": _box(row, "b2", "b2_present"),
            }
            for slot, box in gt_slots.items():
                if box is not None:
                    present[slot] += 1
            person = next((item for item in state["people"] if item["is_target"]), None)
            if state["target_id"] is not None:
                target_ids.append(state["target_id"])
            target_boxes.append(person["bbox"] if person is not None else None)
            if gt_target is not None:
                considered += 1
                if person is not None:
                    overlap = iou(person["bbox"], gt_target)
                    iou_values.append(overlap)
                    hit50 += int(overlap >= 0.50)
                    hit30 += int(overlap >= 0.30)
                    in_target = center_inside(person["bbox"], gt_target)
                    inside += int(in_target)
                    in_bystander = any(box is not None and center_inside(person["bbox"], box) for box in gt_slots.values())
                    swaps += int(in_bystander and not in_target)
                else:
                    iou_values.append(0.0)
            if person is not None and person["updated"] and person["hr"] is not None:
                reference = window_bpm(ref_t, ref_ppg, t)
                raw_est.append(person["raw_hr"])
                kf_est.append(person["hr"])
                ref_est.append(reference)
                trace.append({"t": t, "raw_hr": person["raw_hr"], "hr": person["hr"], "ref": reference,
                              "sqi": person["sqi"]})
                if person["sqi"] is not None:
                    sqi.append(person["sqi"])
                aborts += int(bool(person["flag_poor_signal_abort"]))
                qualified = False
                leaked = False
                for slot, box in gt_slots.items():
                    if box is None:
                        continue
                    other = window_bpm(by_t, by_ppg[slot], t)
                    if not np.isfinite(reference) or not np.isfinite(other):
                        continue
                    if abs(reference - other) < LEAK_GAP_BPM:
                        continue
                    qualified = True
                    if abs(person["hr"] - other) < abs(person["hr"] - reference):
                        leaked = True
                if qualified:
                    leak_tested += 1
                    leak_hit += int(leaked)
            for other in state["people"]:
                if other["is_target"] or not other["updated"] or other["hr"] is None:
                    continue
                best_slot, best_score = None, 0.0
                for slot, box in gt_slots.items():
                    if box is None:
                        continue
                    score = iou(other["bbox"], box) + (1.0 if center_inside(other["bbox"], box) else 0.0)
                    if score > best_score:
                        best_slot, best_score = slot, score
                if best_slot is None or best_score < 0.25:
                    continue
                slot_est[best_slot].append(other["hr"])
                slot_raw[best_slot].append(other["raw_hr"])
                slot_ref[best_slot].append(window_bpm(by_t, by_ppg[best_slot], t))
            index += 1
            if index % 300 == 0:
                print(f"  {clip['layout']}/{clip['subject']}: frame {index}/{len(rows)}", flush=True)
    finally:
        capture.release()
    elapsed = time.perf_counter() - started
    dt = float(np.median(np.diff([float(row["video_time_s"]) for row in rows[: min(len(rows), max(index, 2))]])))
    raw = _stats(raw_est, ref_est)
    kalman = _stats(kf_est, ref_est)
    bystander_scores = {}
    for slot in ("b1", "b2"):
        present_s = present[slot] * dt
        score = _stats(slot_est[slot], slot_ref[slot])
        raw_score = _stats(slot_raw[slot], slot_ref[slot])
        long_enough = present_s >= MIN_BYSTANDER_SEC and score["n"] > 0
        bystander_scores[slot] = {
            "present_s": round(present_s, 2),
            "scored": long_enough,
            "mae": score["mae"] if long_enough else None,
            "rmse": score["rmse"] if long_enough else None,
            "r": score["r"] if long_enough else None,
            "raw_mae": raw_score["mae"] if long_enough else None,
            "n": score["n"],
            "note": (
                None
                if long_enough
                else "on screen less than 12s"
                if present_s < MIN_BYSTANDER_SEC
                else "no single visit lasted the 11.6s analysis window"
            ),
        }
    id_changes = sum(a != b for a, b in zip(target_ids, target_ids[1:]))
    return {
        "layout": clip["layout"],
        "subject": clip["subject"],
        "frames": index,
        "fps_file": round(fps, 3),
        "process_fps": round(index / max(elapsed, 1e-6), 2),
        "elapsed_s": round(elapsed, 1),
        "target_subject": meta.get("target_subject"),
        "target_ref_bpm": meta.get("target_ref_bpm"),
        "bystander_ids": meta.get("bystanders", []),
        "init_source": "tracks.csv row 0",
        "target_locked": bool(target_ids),
        "target_id_changes": int(id_changes),
        "raw_mae": raw["mae"],
        "raw_rmse": raw["rmse"],
        "raw_r": raw["r"],
        "kalman_mae": kalman["mae"],
        "kalman_rmse": kalman["rmse"],
        "kalman_r": kalman["r"],
        "hr_windows": kalman["n"],
        "mean_sqi": float(np.mean(sqi)) if sqi else None,
        "abort_windows": int(aborts),
        "track_frames": int(considered),
        "mean_iou": float(np.mean(iou_values)) if iou_values else None,
        "recall_iou_0.5": hit50 / considered if considered else None,
        "recall_iou_0.3": hit30 / considered if considered else None,
        "center_inside": inside / considered if considered else None,
        "swap_frames": int(swaps),
        "leak_windows": int(leak_hit),
        "leak_tested": int(leak_tested),
        "leak_fraction": (leak_hit / leak_tested) if leak_tested else None,
        "skipped_visibility": int(pipeline.skipped_visibility),
        "detections": int(pipeline.detections),
        "bystanders": bystander_scores,
        "_trace": trace,
        "_target_boxes": target_boxes,
    }


def _mean(rows, key):
    values = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
    if not values:
        return None
    return float(np.mean(values))


def _write_csv(path: Path, rows: list[dict]):
    fields = [
        "layout", "subject", "frames", "process_fps", "hr_windows",
        "raw_mae", "raw_rmse", "raw_r", "kalman_mae", "kalman_rmse", "kalman_r",
        "mean_sqi", "abort_windows", "mean_iou", "recall_iou_0.5", "recall_iou_0.3",
        "center_inside", "target_id_changes", "swap_frames", "leak_fraction",
        "leak_windows", "leak_tested", "skipped_visibility",
        "b1_present_s", "b1_mae", "b1_n", "b2_present_s", "b2_mae", "b2_n",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = {key: row.get(key) for key in fields}
            for slot in ("b1", "b2"):
                info = row["bystanders"][slot]
                flat[f"{slot}_present_s"] = info["present_s"]
                flat[f"{slot}_mae"] = info["mae"]
                flat[f"{slot}_n"] = info["n"]
            writer.writerow({key: "" if flat[key] is None else flat[key] for key in fields})


def _fmt(value, digits=2):
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


TRAINING_CAVEAT = ("All nine exported clips use UBFC Dataset 1 subjects 5-gt, 10-gt, and 11-gt.\n"
                   "Those identities are in the training split of this checkpoint, so the BPM errors\n"
                   "below are not a held-out subject test. Tracking, identity switches, and bystander\n"
                   "leakage do not depend on that split. Bystander faces can still be held-out people;\n"
                   "their ids are listed per clip in `c3_summary.json`.")
HELDOUT_NOTE = ("Targets are the 10 UBFC Dataset 2 test subjects, never used to train the checkpoint or to\n"
                "choose its epoch, loss or output. Bystanders come from the privacy-safe UBFC pool and may\n"
                "include training subjects; only the target's heart rate is scored as the result.")


def _write_summary(path: Path, rows: list[dict], checkpoint: Path, note: str = TRAINING_CAVEAT):
    lines = [
        "# Multi-face C3 evaluation",
        "",
        f"Checkpoint: `{checkpoint}`",
        "",
        *note.split("\n"),
        "",
        "The target box is taken from `tracks.csv` frame 0. `target_init.json` stores the",
        "pre-composite box and is wrong for the side-by-side and three-face layouts.",
        "Reference BPM is the FFT of the contact PPG, not the oximeter display column.",
        "",
        "| Layout | Subject | KF MAE | Raw MAE | r | Center | ID changes | Swaps | Leak | B1 MAE | B2 MAE | FPS |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {layout} | {subject} | {kf} | {raw} | {corr} | {center} | {changes} | {swaps} | {leak} | {b1} | {b2} | {fps} |".format(
                layout=row["layout"].replace("C3_", ""),
                subject=row["subject"],
                kf=_fmt(row["kalman_mae"]),
                raw=_fmt(row["raw_mae"]),
                corr=_fmt(row["kalman_r"], 3),
                center=_fmt(row["center_inside"], 3),
                changes=row["target_id_changes"],
                swaps=row["swap_frames"],
                leak=_fmt(row["leak_fraction"], 3),
                b1=_fmt(row["bystanders"]["b1"]["mae"]),
                b2=_fmt(row["bystanders"]["b2"]["mae"]),
                fps=_fmt(row["process_fps"], 1),
            )
        )
    lines.extend(["", "## By layout", ""])
    for layout in LAYOUTS:
        group = [row for row in rows if row["layout"] == layout]
        if not group:
            continue
        lines.append(
            f"- `{layout}`: Kalman MAE {_fmt(_mean(group, 'kalman_mae'))} BPM, "
            f"raw MAE {_fmt(_mean(group, 'raw_mae'))} BPM, "
            f"center-inside {_fmt(_mean(group, 'center_inside'), 3)}, "
            f"IoU@0.5 {_fmt(_mean(group, 'recall_iou_0.5'), 3)}, "
            f"ID changes {sum(row['target_id_changes'] for row in group)}, "
            f"swap frames {sum(row['swap_frames'] for row in group)}, "
            f"leak {_fmt(_mean(group, 'leak_fraction'), 3)}"
        )
    lines.extend(
        [
            "",
            "## Overall",
            "",
            f"- Clips: {len(rows)}",
            f"- Mean Kalman MAE: {_fmt(_mean(rows, 'kalman_mae'))} BPM",
            f"- Mean raw TCN MAE: {_fmt(_mean(rows, 'raw_mae'))} BPM",
            f"- Mean Kalman Pearson r: {_fmt(_mean(rows, 'kalman_r'), 3)}",
            f"- Mean center-inside: {_fmt(_mean(rows, 'center_inside'), 3)}",
            f"- Mean IoU@0.5 recall: {_fmt(_mean(rows, 'recall_iou_0.5'), 3)}",
            f"- Total target ID changes: {sum(row['target_id_changes'] for row in rows)}",
            f"- Total swap frames: {sum(row['swap_frames'] for row in rows)}",
            f"- Mean leak fraction: {_fmt(_mean(rows, 'leak_fraction'), 3)}",
            "",
            "Center-inside is the fair tracking score: the ground-truth box is the pasted",
            "face crop, while the tracker box is the tighter landmark hull inside that crop.",
            "A hull that sits fully inside a larger crop tops out near 0.4 IoU, so IoU@0.5",
            "stays low even when the correct person is tracked on every frame.",
            "",
            "A bystander heart rate is emitted only after one track has 11.6 uninterrupted",
            "seconds. Time on screen can add up across several short visits; those visits are",
            "skipped instead of stitching the pulse across the gap.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Evaluate multi-face C3 clips")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--hop", type=int, default=30)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="write results here instead of results/ or results/heldout/ (e.g. another checkpoint)")
    parser.add_argument("--source", default="DATASET_1", choices=["DATASET_1", "DATASET_2"],
                        help="DATASET_2 = held-out test targets, written to results/heldout/")
    args = parser.parse_args()
    held_out = args.source == "DATASET_2"
    out_dir = args.out_dir or (RESULTS / "heldout" if held_out else RESULTS)
    if not args.dataset_root.is_dir():
        raise SystemExit(f"dataset root not found: {args.dataset_root}")
    estimator = smoke(args.dataset_root, args.checkpoint)
    if args.smoke_only:
        print("smoke OK")
        return
    clips = discover(args.dataset_root, args.source)
    if args.limit:
        clips = clips[: args.limit]
    expected = 30 if held_out else 9
    if len(clips) != expected and not args.limit:
        print(f"warning: expected {expected} clips, found {len(clips)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = MultiFaceHRPipeline(estimator=estimator, autolock=False)
    rows, windows = [], []
    try:
        for clip in clips:
            print(f"evaluating {clip['layout']}/{clip['subject']}", flush=True)
            row = evaluate_clip(pipeline, clip, args.hop)
            windows += [{"layout": clip["layout"], "subject": clip["subject"], **w} for w in row.get("_trace", [])]
            row = {k: v for k, v in row.items() if not k.startswith("_")}
            rows.append(row)
            print(
                f"  KF MAE {row['kalman_mae']}  center {row['center_inside']}  "
                f"id changes {row['target_id_changes']}  leak {row['leak_fraction']}  "
                f"{row['process_fps']} fps",
                flush=True,
            )
            (out_dir / "c3_summary.json").write_text(json.dumps(_jsonable({"clips": rows, "checkpoint": str(args.checkpoint)}), indent=2))
    finally:
        pipeline.close()
    if not rows:
        raise SystemExit("no clips evaluated")
    _write_csv(out_dir / "c3_per_clip.csv", rows)
    if windows:  # one row per target HR update: pooled r and Bland-Altman need these
        with (out_dir / "c3_windows.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["layout", "subject", "t", "raw_hr", "hr", "ref", "sqi"])
            writer.writeheader()
            writer.writerows(windows)
    _write_summary(out_dir / "summary.md", rows, args.checkpoint, HELDOUT_NOTE if held_out else TRAINING_CAVEAT)
    payload = {
        "checkpoint": str(args.checkpoint),
        "dataset_root": str(args.dataset_root),
        "caveat": HELDOUT_NOTE.replace("\n", " ") if held_out else (
            "Dataset 1 subjects 5-gt, 10-gt, and 11-gt are in the training split. "
            "BPM error is not a held-out subject result. Tracking and leakage are."
        ),
        "mean_kalman_mae": _mean(rows, "kalman_mae"),
        "mean_raw_mae": _mean(rows, "raw_mae"),
        "mean_kalman_r": _mean(rows, "kalman_r"),
        "mean_center_inside": _mean(rows, "center_inside"),
        "mean_recall_iou_0.5": _mean(rows, "recall_iou_0.5"),
        "total_id_changes": int(sum(row["target_id_changes"] for row in rows)),
        "total_swap_frames": int(sum(row["swap_frames"] for row in rows)),
        "mean_leak_fraction": _mean(rows, "leak_fraction"),
        "clips": rows,
    }
    (out_dir / "c3_summary.json").write_text(json.dumps(_jsonable(payload), indent=2) + "\n")
    print(f"wrote {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
