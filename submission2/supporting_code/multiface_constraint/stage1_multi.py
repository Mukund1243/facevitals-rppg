"""Multi-face Stage 1.

One FaceLandmarker call returns every face. ROI colour is computed per face
from that face's own forehead and glabella, so two skin tones do not reject
each other. Landmark smoothing and identity live in the tracker, not here.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

from tracker import FaceObservation, yaw_ratio

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "face_landmarker.task"

ROI_INDICES = {
    "forehead": [10, 338, 297, 332, 333, 299, 337, 151, 108, 69, 104, 103, 67, 109],
    "glabella": [151, 337, 336, 168, 107, 108],
    "left_periocular": [111, 228, 229, 230, 231, 232, 128, 121, 120, 119, 118, 117],
    "right_periocular": [340, 448, 449, 450, 451, 452, 357, 350, 349, 348, 347, 346],
    "left_malar": [117, 118, 101, 36, 203, 206, 216, 207, 187, 147, 123],
    "right_malar": [346, 347, 330, 266, 423, 426, 436, 427, 411, 376, 352],
    "mentalis": [200, 421, 428, 396, 175, 171, 208, 201],
}
ROI_NAMES = list(ROI_INDICES)
SHRINK_FACTOR = 1.0 - np.sqrt(1.0 - 0.15)
FOREHEAD_HINT = [10, 67, 109, 338, 297, 332]


def bbox_from_coords(coords: np.ndarray) -> tuple:
    x0, y0 = coords.min(axis=0)
    x1, y1 = coords.max(axis=0)
    return (float(x0), float(y0), float(max(1.0, x1 - x0)), float(max(1.0, y1 - y0)))


def _shrink_polygon(points: np.ndarray) -> np.ndarray:
    centroid = np.mean(points, axis=0)
    return centroid + (1.0 - SHRINK_FACTOR) * (points - centroid)


def _rasterize_local_roi(points: np.ndarray, h: int, w: int):
    shrunk = _shrink_polygon(points).astype(np.int32)
    x_min, y_min = np.clip(np.min(shrunk, axis=0), 0, [w - 1, h - 1])
    x_max, y_max = np.clip(np.max(shrunk, axis=0) + 1, 0, [w, h])
    if x_max <= x_min or y_max <= y_min:
        return None
    local = shrunk - [x_min, y_min]
    mask = np.zeros((y_max - y_min, x_max - x_min), dtype=np.uint8)
    cv2.fillPoly(mask, [local], 255)
    return int(x_min), int(y_min), int(x_max), int(y_max), mask


def _appearance(frame_bgr: np.ndarray, coords: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    pts = coords[FOREHEAD_HINT].astype(np.int32)
    x0, y0 = np.maximum(pts.min(axis=0), 0)
    x1, y1 = np.minimum(pts.max(axis=0) + 1, [w, h])
    hist = np.zeros(64, dtype=np.float32)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return hist
    hsv = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    raw = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256]).flatten()
    total = float(raw.sum())
    if total > 0:
        hist[:] = raw / total
    return hist


@dataclass
class FaceSignal:
    roi_rgb: np.ndarray
    nose_xy: np.ndarray
    valid_roi_count: int


class MultiFaceFrontEnd:
    """Detect up to num_faces and measure each face's skin independently."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        num_faces: int = 4,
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
            num_faces=num_faces,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.40,
            min_tracking_confidence=0.50,
        )
        self.face_landmarker = FaceLandmarker.create_from_options(options)
        self.low_percentile = low_percentile
        self.high_percentile = high_percentile
        self.max_chroma_dist = max_chroma_dist
        self.min_skin_ratio = min_skin_ratio
        self._frame_bgr = None
        self._rgb = None
        self._y = None
        self._cr = None
        self._cb = None

    def close(self):
        self.face_landmarker.close()

    def _prepare(self, frame_bgr: np.ndarray):
        self._frame_bgr = frame_bgr
        self._rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        self._y = ycrcb[:, :, 0]
        self._cr = ycrcb[:, :, 1].astype(np.float32)
        self._cb = ycrcb[:, :, 2].astype(np.float32)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[FaceObservation]:
        self._prepare(frame_bgr)
        h, w = frame_bgr.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=self._rgb)
        result = self.face_landmarker.detect_for_video(image, int(timestamp_ms))
        observations = []
        for landmarks in result.face_landmarks:
            if len(landmarks) < 468:
                continue
            coords = np.array([[lm.x * w, lm.y * h] for lm in landmarks], dtype=np.float32)
            observations.append(
                FaceObservation(
                    bbox=bbox_from_coords(coords),
                    coords=coords,
                    appearance=_appearance(frame_bgr, coords),
                    yaw_ratio=yaw_ratio(coords),
                )
            )
        return observations

    def extract_rois(self, coords: np.ndarray) -> FaceSignal:
        """Skin means for one face, using only that face's colour reference."""
        if self._rgb is None:
            raise RuntimeError("detect() must run before extract_rois()")
        h, w = self._y.shape
        ref_y, ref_cr, ref_cb = self._skin_reference(coords, h, w)
        means = []
        valid = 0
        for idxs in ROI_INDICES.values():
            colour = self._roi_mean(coords[idxs], h, w, ref_y, ref_cr, ref_cb)
            if colour is None:
                means.append([0.0, 0.0, 0.0])
            else:
                means.append(colour)
                valid += 1
        return FaceSignal(
            roi_rgb=np.array(means, dtype=np.float32),
            nose_xy=coords[4].astype(np.float32),
            valid_roi_count=valid,
        )

    def _skin_reference(self, coords: np.ndarray, h: int, w: int):
        ref_y, ref_cr, ref_cb = [], [], []
        for name in ("glabella", "forehead"):
            box = _rasterize_local_roi(coords[ROI_INDICES[name]], h, w)
            if box is None:
                continue
            x0, y0, x1, y1, mask = box
            sel = mask == 255
            if not np.any(sel):
                continue
            ref_y.append(self._y[y0:y1, x0:x1][sel])
            ref_cr.append(self._cr[y0:y1, x0:x1][sel])
            ref_cb.append(self._cb[y0:y1, x0:x1][sel])
        if not ref_y:
            return 128.0, 150.0, 105.0
        return (
            float(np.median(np.concatenate(ref_y))),
            float(np.median(np.concatenate(ref_cr))),
            float(np.median(np.concatenate(ref_cb))),
        )

    def _roi_mean(self, points, h, w, ref_y, ref_cr, ref_cb):
        box = _rasterize_local_roi(points, h, w)
        if box is None:
            return None
        x0, y0, x1, y1, mask = box
        inside = mask == 255
        total = int(np.count_nonzero(inside))
        if total == 0:
            return None
        local_y = self._y[y0:y1, x0:x1]
        local_cr = self._cr[y0:y1, x0:x1]
        local_cb = self._cb[y0:y1, x0:x1]
        low, high = np.percentile(local_y[inside], [self.low_percentile, self.high_percentile])
        luma_ok = (local_y > low) & (local_y < high)
        chroma = np.hypot(local_cr - ref_cr, local_cb - ref_cb)
        skin = (chroma < self.max_chroma_dist) & (local_y > 0.70 * ref_y)
        valid = inside & luma_ok & skin
        if int(np.count_nonzero(valid)) < self.min_skin_ratio * total:
            return None
        colour = cv2.mean(self._rgb[y0:y1, x0:x1], mask=valid.astype(np.uint8))[:3]
        return list(colour)
