from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "face_landmarker.task"
DEFAULT_VIDEO = ROOT / "subject3" / "vid.avi"
DEFAULT_GROUND_TRUTH = ROOT / "subject3" / "ground_truth.txt"
DEFAULT_OUTPUT = ROOT / "subject3" / "stage1_roi.npz"


class GeometricOpticalFrontEnd:
    """Stage 1: landmark ROIs, 15% inward erosion, specular rejection, RGB means.

    Returns 7 x 3 mean RGB per frame plus the nose-tip coordinate used later
    for motion decorrelation. MediaPipe 1.2 exposes this through FaceLandmarker
    rather than the removed mp.solutions.face_mesh API.
    """

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        smooth_alpha: float = 0.80,
        low_percentile: float = 10.0,
        high_percentile: float = 95.0,
        max_chroma_dist: float = 18.0,
        min_skin_ratio: float = 0.30,
    ):
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Face landmarker model not found: {model_path}")
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.40,
            min_tracking_confidence=0.50,
        )
        self.face_landmarker = FaceLandmarker.create_from_options(options)
        self.smooth_alpha = smooth_alpha
        self.low_percentile = low_percentile
        self.high_percentile = high_percentile
        self.max_chroma_dist = max_chroma_dist
        self.min_skin_ratio = min_skin_ratio
        self.prev_coords: np.ndarray | None = None
        self.missed_frames = 0
        # Seven anatomical ROI vertex groups (MediaPipe Face Mesh indices),
        # ordered as closed polygons over bare vascular skin (no eyes, brows,
        # lips, or outer jaw edges).
        self.ROI_INDICES = {
            # Frontal squama between hairline contour and above the eyebrows.
            "forehead": [10, 338, 297, 332, 333, 299, 337, 151, 108, 69, 104, 103, 67, 109],
            # Inter-brow bridge between medial eyebrows and nasion.
            "glabella": [151, 337, 336, 168, 107, 108],
            # Infraorbital / lower-eyelid vascular skin below the left eye.
            "left_periocular": [111, 228, 229, 230, 231, 232, 128, 121, 120, 119, 118, 117],
            # Symmetrical infraorbital skin below the right eye.
            "right_periocular": [340, 448, 449, 450, 451, 452, 357, 350, 349, 348, 347, 346],
            # Left malar cheek pad (lateral to alar crease, above oral commissure).
            "left_malar": [117, 118, 101, 36, 203, 206, 216, 207, 187, 147, 123],
            # Symmetrical right malar cheek pad.
            "right_malar": [346, 347, 330, 266, 423, 426, 436, 427, 411, 376, 352],
            # Central mentalis pad between lower lip and chin apex.
            "mentalis": [200, 421, 428, 396, 175, 171, 208, 201],
        }
        self.roi_names = list(self.ROI_INDICES)
        # beta = 1 - sqrt(1 - 0.15); scale (1 - beta) cuts polygon area by 15%.
        self.shrink_factor = 1.0 - np.sqrt(1.0 - 0.15)

    def close(self):
        self.face_landmarker.close()

    def _shrink_polygon(self, points: np.ndarray) -> np.ndarray:
        centroid = np.mean(points, axis=0)
        return centroid + (1.0 - self.shrink_factor) * (points - centroid)

    def _rasterize_local_roi(self, points: np.ndarray, h: int, w: int):
        shrunk_pts = self._shrink_polygon(points).astype(np.int32)
        x_min, y_min = np.clip(np.min(shrunk_pts, axis=0), 0, [w - 1, h - 1])
        x_max, y_max = np.clip(np.max(shrunk_pts, axis=0) + 1, 0, [w, h])
        if x_max <= x_min or y_max <= y_min:
            return None
        local_pts = shrunk_pts - [x_min, y_min]
        local_mask = np.zeros((y_max - y_min, x_max - x_min), dtype=np.uint8)
        cv2.fillPoly(local_mask, [local_pts], 255)
        return x_min, y_min, x_max, y_max, local_mask

    def process_frame(self, frame_bgr: np.ndarray, timestamp_ms: int):
        h, w, _ = frame_bgr.shape
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self.face_landmarker.detect_for_video(mp_image, int(timestamp_ms))

        # Step 1: Temporal landmark EMA smoothing + short dropout carry-forward
        if not result.face_landmarks:
            self.missed_frames += 1
            if self.prev_coords is not None and self.missed_frames <= 3:
                raw_coords = self.prev_coords
            else:
                return None, None
        else:
            self.missed_frames = 0
            detected_coords = np.array(
                [[lm.x * w, lm.y * h] for lm in result.face_landmarks[0]],
                dtype=np.float32,
            )
            if self.prev_coords is None:
                raw_coords = detected_coords
            else:
                raw_coords = (
                    self.smooth_alpha * detected_coords
                    + (1.0 - self.smooth_alpha) * self.prev_coords
                )
            self.prev_coords = raw_coords

        nose_tip = raw_coords[4]

        frame_ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        y_channel = frame_ycrcb[:, :, 0]
        cr_channel = frame_ycrcb[:, :, 1].astype(np.float32)
        cb_channel = frame_ycrcb[:, :, 2].astype(np.float32)

        # Step 2: Self-referenced bare-skin tone from Glabella + Forehead (Fitzpatrick I-VI safe)
        ref_y_vals, ref_cr_vals, ref_cb_vals = [], [], []
        for ref_name in ("glabella", "forehead"):
            roi_box = self._rasterize_local_roi(raw_coords[self.ROI_INDICES[ref_name]], h, w)
            if roi_box is not None:
                x0, y0, x1, y1, lmask = roi_box
                sel = lmask == 255
                if np.any(sel):
                    ref_y_vals.append(y_channel[y0:y1, x0:x1][sel])
                    ref_cr_vals.append(cr_channel[y0:y1, x0:x1][sel])
                    ref_cb_vals.append(cb_channel[y0:y1, x0:x1][sel])

        if ref_y_vals:
            ref_y = float(np.median(np.concatenate(ref_y_vals)))
            ref_cr = float(np.median(np.concatenate(ref_cr_vals)))
            ref_cb = float(np.median(np.concatenate(ref_cb_vals)))
        else:
            ref_y, ref_cr, ref_cb = 128.0, 150.0, 105.0

        roi_means = []
        for idxs in self.ROI_INDICES.values():
            # Step 4: Localized bounding-box cropping instead of full-frame allocation
            roi_box = self._rasterize_local_roi(raw_coords[idxs], h, w)
            if roi_box is None:
                roi_means.append([0.0, 0.0, 0.0])
                continue

            x_min, y_min, x_max, y_max, local_mask = roi_box
            inside_poly = local_mask == 255
            total_poly_pixels = int(np.count_nonzero(inside_poly))
            if total_poly_pixels == 0:
                roi_means.append([0.0, 0.0, 0.0])
                continue

            local_y = y_channel[y_min:y_max, x_min:x_max]
            local_cr = cr_channel[y_min:y_max, x_min:x_max]
            local_cb = cb_channel[y_min:y_max, x_min:x_max]

            y_roi = local_y[inside_poly]

            # Step 2b: Double-sided percentile trim (drop dark hair/shadows & bright specular glare)
            low_thresh, high_thresh = np.percentile(
                y_roi, [self.low_percentile, self.high_percentile]
            )
            lum_valid = (local_y > low_thresh) & (local_y < high_thresh)

            # Adaptive skin chrominance & relative brightness check (drops beard & motion background)
            chroma_dist = np.hypot(local_cr - ref_cr, local_cb - ref_cb)
            skin_valid = (chroma_dist < self.max_chroma_dist) & (local_y > 0.70 * ref_y)

            valid_mask = inside_poly & lum_valid & skin_valid
            valid_count = int(np.count_nonzero(valid_mask))

            # Step 3: 30% minimum valid-skin coverage gate (mutes heavily bearded/occluded ROIs)
            if valid_count < self.min_skin_ratio * total_poly_pixels:
                roi_means.append([0.0, 0.0, 0.0])
                continue

            # Fast SIMD mean pooling over surviving pure-skin pixels
            local_rgb = frame_rgb[y_min:y_max, x_min:x_max]
            mean_rgb = cv2.mean(local_rgb, mask=valid_mask.astype(np.uint8))[:3]
            roi_means.append(list(mean_rgb))

        return np.array(roi_means, dtype=np.float32), nose_tip


def _frame_timestamps(frame_count: int, fps: float, ground_truth_path: Path | None):
    if ground_truth_path is not None and Path(ground_truth_path).is_file():
        ground_truth = np.loadtxt(ground_truth_path)
        if ground_truth.ndim == 2 and ground_truth.shape[1] == frame_count:
            return ground_truth[2].astype(np.float64)
        if ground_truth.ndim == 2 and ground_truth.shape[0] == frame_count:
            return ground_truth[:, 2].astype(np.float64)
    step = 1.0 / fps if fps > 0 else 1.0 / 30.0
    return np.arange(frame_count, dtype=np.float64) * step


def extract_subject_video(
    video_path: Path = DEFAULT_VIDEO,
    ground_truth_path: Path = DEFAULT_GROUND_TRUTH,
    output_path: Path = DEFAULT_OUTPUT,
):
    """Run Stage 1 on subject 3 and save per-frame ROI RGB plus nose position."""
    video_path = Path(video_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    timestamps = _frame_timestamps(frame_count, fps, ground_truth_path)

    roi_rgb = np.full((frame_count, 7, 3), np.nan, dtype=np.float32)
    nose_xy = np.full((frame_count, 2), np.nan, dtype=np.float32)
    front_end = GeometricOpticalFrontEnd()
    last_timestamp_ms = -1
    detected = 0

    try:
        for index in range(frame_count):
            ok, frame = capture.read()
            if not ok:
                roi_rgb = roi_rgb[:index]
                nose_xy = nose_xy[:index]
                timestamps = timestamps[:index]
                break

            timestamp_ms = int(round(float(timestamps[index]) * 1000.0))
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            means, nose_tip = front_end.process_frame(frame, timestamp_ms)
            if means is None:
                continue
            roi_rgb[index] = means
            nose_xy[index] = nose_tip
            detected += 1
    finally:
        capture.release()
        front_end.close()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        roi_rgb=roi_rgb,
        nose_xy=nose_xy,
        timestamps=timestamps,
        roi_names=np.array(front_end.roi_names),
        fps=np.array(fps),
    )
    return {
        "frames": int(roi_rgb.shape[0]),
        "detected": detected,
        "output": str(output_path),
        "fps": fps,
    }


if __name__ == "__main__":
    summary = extract_subject_video()
    print(
        f"Stage 1 saved {summary['detected']}/{summary['frames']} frames "
        f"at {summary['fps']:.2f} fps to {summary['output']}"
    )
