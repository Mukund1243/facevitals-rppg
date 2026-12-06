"""Run multi-face detection, identity tracking, and batched heart-rate estimation.

    python multiface_constraint/pipeline.py --video clip.mp4 --init-bbox 48,53,224,374
    python multiface_constraint/pipeline.py --webcam
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from signal_pipeline import DEFAULT_CHECKPOINT, BatchedMultiFaceEstimator
from stage1_multi import MultiFaceFrontEnd
from tracker import GAP_RESET_SEC, MultiFaceTracker, apply_visibility, yaw_ratio


class MultiFaceHRPipeline:
    """One designated target plus a heart rate for every other visible face."""

    def __init__(
        self,
        checkpoint: Path = DEFAULT_CHECKPOINT,
        num_faces: int = 4,
        init_bbox: tuple | None = None,
        hop_dt: float = 1.0,
        autolock: bool = True,
        estimator: BatchedMultiFaceEstimator | None = None,
    ):
        self.num_faces = num_faces
        self.checkpoint = checkpoint
        self.front = MultiFaceFrontEnd(num_faces=num_faces)
        self.tracker = MultiFaceTracker()
        self.estimator = estimator or BatchedMultiFaceEstimator(checkpoint, hop_dt=hop_dt)
        self.init_bbox = tuple(init_bbox) if init_bbox is not None else None
        self.autolock = autolock
        self._clear_counts()

    def close(self):
        self.front.close()

    def set_hop_dt(self, hop_dt: float):
        self.estimator.hop_dt = float(hop_dt)

    def _clear_counts(self):
        self._last_ms = -1
        self.frames = 0
        self.detections = 0
        self.skipped_visibility = 0
        self.model_seconds = 0.0
        self.model_calls = 0

    def reset(self, init_bbox: tuple | None, hop_dt: float):
        """New landmarker and tracks for the next clip. The TCN stays loaded."""
        self.front.close()
        self.front = MultiFaceFrontEnd(num_faces=self.num_faces)
        self.tracker = MultiFaceTracker()
        self.init_bbox = tuple(init_bbox) if init_bbox is not None else None
        self.set_hop_dt(hop_dt)
        self._clear_counts()

    def process_frame(self, frame_bgr: np.ndarray, t_sec: float, run_model: bool = False) -> dict:
        timestamp_ms = int(round(float(t_sec) * 1000.0))
        if timestamp_ms <= self._last_ms:
            timestamp_ms = self._last_ms + 1
        self._last_ms = timestamp_ms

        observations = self.front.detect(frame_bgr, timestamp_ms)
        self.frames += 1
        self.detections += len(observations)
        self.tracker.update(observations, float(t_sec))
        self._lock_if_needed(frame_bgr.shape)

        for track in self.tracker.tracks.values():
            if not track.matched or track.smoothed_coords is None:
                continue
            track.yaw_ratio = yaw_ratio(track.smoothed_coords)
            signal = self.front.extract_rois(track.smoothed_coords)
            track.valid_roi_count = signal.valid_roi_count
            apply_visibility(track)
            if not track.visible:
                self.skipped_visibility += 1
                continue
            track.append_sample(t_sec, signal.roi_rgb, signal.nose_xy)

        estimates = {}
        if run_model:
            fresh = [
                track
                for track in self.tracker.tracks.values()
                if track.buffer and (float(t_sec) - track.buffer[-1][0]) <= GAP_RESET_SEC
            ]
            started = time.perf_counter()
            estimates = self.estimator.estimate(fresh)
            self.model_seconds += time.perf_counter() - started
            self.model_calls += 1

        people = []
        for track in self.tracker.tracks.values():
            result = track.last_result or {}
            people.append(
                {
                    "track_id": track.track_id,
                    "bbox": track.bbox,
                    "is_target": track.is_target,
                    "matched": track.matched,
                    "visible": track.visible,
                    "skip_reason": track.skip_reason,
                    "valid_roi_count": track.valid_roi_count,
                    "yaw_ratio": track.yaw_ratio,
                    "hr": result.get("filtered_hr"),
                    "raw_hr": result.get("raw_meas_hr"),
                    "sqi": result.get("signal_quality"),
                    "source": result.get("source"),
                    "flag_poor_signal_abort": result.get("flag_poor_signal_abort"),
                    "updated": track.track_id in estimates,
                }
            )
        return {
            "t": float(t_sec),
            "target_id": self.tracker.target_id,
            "people": people,
            "estimates": estimates,
        }

    def _lock_if_needed(self, shape):
        if self.tracker.target_id is not None:
            return
        if self.init_bbox is not None:
            self.tracker.lock_target_bbox(self.init_bbox)
        elif self.autolock:
            self.tracker.lock_frontal(shape[1], shape[0])

    def draw(self, frame_bgr: np.ndarray) -> np.ndarray:
        canvas = frame_bgr.copy()
        for track in self.tracker.tracks.values():
            x, y, w, h = [int(round(v)) for v in track.bbox]
            if track.is_target:
                colour = (0, 220, 0)
                label = "TARGET"
            elif track.visible:
                colour = (255, 180, 0)
                label = f"id {track.track_id}"
            else:
                colour = (0, 140, 255)
                label = track.skip_reason or "skipped"
            cv2.rectangle(canvas, (x, y), (x + w, y + h), colour, 2)
            result = track.last_result
            if result is None or not track.visible:
                text = label if track.is_target or result is None else f"{label}  poor visibility"
            else:
                text = f"{label}  {result['filtered_hr']:.1f} BPM"
            cv2.putText(canvas, text, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
        return canvas


def _parse_bbox(text: str | None):
    if not text:
        return None
    parts = [float(piece) for piece in text.split(",")]
    if len(parts) != 4:
        raise SystemExit("--init-bbox needs x,y,w,h")
    return tuple(parts)


def run_video(pipeline: MultiFaceHRPipeline, source, headless: bool, hop: int):
    is_file = isinstance(source, Path)
    capture = cv2.VideoCapture(str(source) if is_file else int(source))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    pipeline.set_hop_dt(hop / fps)
    index = 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            t = index / fps
            state = pipeline.process_frame(frame, t, run_model=(index % hop == 0 and index > 0))
            if not headless:
                view = pipeline.draw(frame)
                cv2.imshow("multiface", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            target = next((person for person in state["people"] if person["is_target"]), None)
            if target and target["updated"] and target["hr"] is not None:
                print(f"t={t:6.1f}s  target {target['hr']:5.1f} BPM  sqi={target['sqi']:.2f}  faces={len(state['people'])}")
            index += 1
    finally:
        capture.release()
        pipeline.close()
        if not headless:
            cv2.destroyAllWindows()
    elapsed = time.perf_counter() - started
    print(f"processed {index} frames in {elapsed:.1f}s ({index / max(elapsed, 1e-6):.1f} fps)")


def main():
    parser = argparse.ArgumentParser(description="Multi-face heart rate")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--webcam", type=int, default=None)
    parser.add_argument("--init-bbox", default=None, help="x,y,w,h of the designated target on frame 0")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--hop", type=int, default=30)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.video is None and args.webcam is None:
        raise SystemExit("Pass --video or --webcam")
    pipeline = MultiFaceHRPipeline(checkpoint=args.checkpoint, init_bbox=_parse_bbox(args.init_bbox))
    run_video(pipeline, args.video if args.video is not None else args.webcam, args.headless or args.video is not None, args.hop)


if __name__ == "__main__":
    main()
