"""Persistent multi-face IDs for Constraint C3.

MediaPipe's face list is not a stable identity. This tracker keeps one Kalman
box, landmark smoother, appearance histogram, and RGB buffer per track_id, and
locks a single designated target instead of following the largest face.
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

SMOOTH_ALPHA = 0.80
MATCH_GATE = 0.85
BUFFER_SEC = 13.0
GAP_RESET_SEC = 0.5
BYSTANDER_TTL_SEC = 1.5
TARGET_TTL_SEC = 10.0
MIN_FACE_WIDTH = 60.0
MAX_YAW_RATIO = 2.2
MIN_VALID_ROIS = 3


@dataclass
class FaceObservation:
    """One MediaPipe face on one frame, before it is tied to a track."""

    bbox: tuple
    coords: np.ndarray
    appearance: np.ndarray
    yaw_ratio: float


def iou(a: tuple, b: tuple) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    if union <= 1e-6:
        return 0.0
    return float(inter / union)


def center_inside(bbox: tuple, box: tuple) -> bool:
    cx = bbox[0] + bbox[2] / 2.0
    cy = bbox[1] + bbox[3] / 2.0
    return box[0] <= cx <= box[0] + box[2] and box[1] <= cy <= box[1] + box[3]


def yaw_ratio(coords: np.ndarray) -> float:
    """Profile views collapse one side of the nose-to-cheek span."""
    nose = coords[4]
    left = 0.5 * (coords[33] + coords[234])
    right = 0.5 * (coords[263] + coords[454])
    left_span = abs(float(nose[0] - left[0]))
    right_span = abs(float(nose[0] - right[0]))
    return max(left_span, right_span) / (min(left_span, right_span) + 1e-3)


class _BoxKalman:
    """Constant-velocity box used only to predict where a track will be next."""

    def __init__(self, bbox: tuple, t: float):
        x, y, w, h = bbox
        self.x = np.array([x + w / 2.0, y + h / 2.0, w, h, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 25.0, 25.0, 80.0, 80.0])
        self.t = t

    def predict(self, t: float):
        dt = max(1e-3, float(t - self.t))
        F = np.eye(6)
        F[0, 4] = dt
        F[1, 5] = dt
        self.x = F @ self.x
        self.x[2] = max(8.0, self.x[2])
        self.x[3] = max(8.0, self.x[3])
        self.P = F @ self.P @ F.T + np.diag([30.0, 30.0, 20.0, 20.0, 120.0, 120.0])
        self.t = t

    def update(self, bbox: tuple):
        x, y, w, h = bbox
        z = np.array([x + w / 2.0, y + h / 2.0, w, h], dtype=np.float64)
        H = np.eye(4, 6)
        R = np.diag([16.0, 16.0, 25.0, 25.0])
        innov = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.x[2] = max(8.0, self.x[2])
        self.x[3] = max(8.0, self.x[3])
        self.P = (np.eye(6) - K @ H) @ self.P

    def bbox(self) -> tuple:
        cx, cy, w, h = self.x[:4]
        return (float(cx - w / 2.0), float(cy - h / 2.0), float(w), float(h))


@dataclass
class FaceTrack:
    track_id: int
    kalman: _BoxKalman
    appearance: np.ndarray
    yaw_ratio: float
    is_target: bool = False
    prev_coords: np.ndarray | None = None
    smoothed_coords: np.ndarray | None = None
    bbox: tuple = (0.0, 0.0, 0.0, 0.0)
    matched: bool = False
    missed_frames: int = 0
    last_seen: float = 0.0
    visible: bool = False
    skip_reason: str = ""
    valid_roi_count: int = 0
    buffer: deque = field(default_factory=deque)
    hr_tracker: object = None
    last_result: dict | None = None

    def smooth(self, coords: np.ndarray):
        if self.prev_coords is None or self.prev_coords.shape != coords.shape:
            self.prev_coords = coords.astype(np.float32).copy()
        else:
            self.prev_coords = (
                SMOOTH_ALPHA * coords + (1.0 - SMOOTH_ALPHA) * self.prev_coords
            ).astype(np.float32)
        self.smoothed_coords = self.prev_coords

    def append_sample(self, t: float, roi_rgb: np.ndarray, nose_xy: np.ndarray):
        if self.buffer and t - self.buffer[-1][0] > GAP_RESET_SEC:
            self.buffer.clear()
            if self.hr_tracker is not None:
                self.hr_tracker.reset()
            self.last_result = None
        self.buffer.append((float(t), np.asarray(roi_rgb, dtype=np.float32), np.asarray(nose_xy, dtype=np.float32)))
        while self.buffer and t - self.buffer[0][0] > BUFFER_SEC:
            self.buffer.popleft()

    def arrays(self):
        times = np.array([item[0] for item in self.buffer], dtype=np.float64)
        rgb = np.stack([item[1] for item in self.buffer]).astype(np.float64)
        nose = np.stack([item[2] for item in self.buffer]).astype(np.float64)
        return times, rgb, nose


def _hist_distance(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.5
    corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    if not np.isfinite(corr):
        return 0.5
    return float(np.clip(1.0 - corr, 0.0, 1.0))


def _pair_cost(pred_box: tuple, appearance: np.ndarray, det: FaceObservation) -> float:
    overlap = iou(pred_box, det.bbox)
    pcx = pred_box[0] + pred_box[2] / 2.0
    pcy = pred_box[1] + pred_box[3] / 2.0
    dcx = det.bbox[0] + det.bbox[2] / 2.0
    dcy = det.bbox[1] + det.bbox[3] / 2.0
    diag = max(1.0, float(np.hypot(pred_box[2], pred_box[3])))
    dist = float(np.hypot(pcx - dcx, pcy - dcy) / diag)
    if overlap < 0.05 and dist > 0.80:
        return 1e3
    app = _hist_distance(appearance, det.appearance)
    return 0.55 * (1.0 - overlap) + 0.25 * min(dist, 2.0) + 0.20 * app


class MultiFaceTracker:
    """Assigns detections to lasting track ids and holds per-face signal state."""

    def __init__(self):
        self.tracks: dict[int, FaceTrack] = {}
        self.target_id: int | None = None
        self._next_id = 1
        self.target_locks = 0

    def update(self, detections: list[FaceObservation], t: float):
        for track in self.tracks.values():
            track.kalman.predict(t)
            track.matched = False
            track.visible = False
            track.skip_reason = ""

        unmatched = set(range(len(detections)))
        if self.tracks and detections:
            ids = list(self.tracks)
            cost = np.zeros((len(ids), len(detections)), dtype=np.float64)
            for row, tid in enumerate(ids):
                pred = self.tracks[tid].kalman.bbox()
                for col, det in enumerate(detections):
                    cost[row, col] = _pair_cost(pred, self.tracks[tid].appearance, det)
            rows, cols = linear_sum_assignment(cost)
            for row, col in zip(rows, cols):
                if cost[row, col] > MATCH_GATE:
                    continue
                self._absorb(self.tracks[ids[row]], detections[col], t)
                unmatched.discard(col)

        for col in sorted(unmatched):
            self._spawn(detections[col], t)

        expired = []
        for tid, track in self.tracks.items():
            if track.matched:
                continue
            track.missed_frames += 1
            track.bbox = track.kalman.bbox()
            ttl = TARGET_TTL_SEC if track.is_target else BYSTANDER_TTL_SEC
            if t - track.last_seen > ttl:
                expired.append(tid)
        for tid in expired:
            if tid == self.target_id:
                self.target_id = None
            del self.tracks[tid]

    def _spawn(self, det: FaceObservation, t: float):
        track = FaceTrack(
            track_id=self._next_id,
            kalman=_BoxKalman(det.bbox, t),
            appearance=det.appearance.astype(np.float32).copy(),
            yaw_ratio=float(det.yaw_ratio),
            last_seen=t,
            matched=True,
            bbox=tuple(float(v) for v in det.bbox),
        )
        track.smooth(det.coords)
        self.tracks[self._next_id] = track
        self._next_id += 1

    def _absorb(self, track: FaceTrack, det: FaceObservation, t: float):
        track.kalman.update(det.bbox)
        track.smooth(det.coords)
        track.appearance = (0.90 * track.appearance + 0.10 * det.appearance).astype(np.float32)
        track.yaw_ratio = float(det.yaw_ratio)
        track.bbox = track.kalman.bbox()
        track.matched = True
        track.missed_frames = 0
        track.last_seen = t

    def lock_target_bbox(self, box: tuple) -> bool:
        """Lock the face whose center lies in the designated frame-0 crop.

        The crop can be larger than the landmark box, and a bystander can be
        the larger face, so size is not a vote.
        """
        best = None
        best_score = -1.0
        for track in self.tracks.values():
            if not track.matched and track.missed_frames > 0:
                continue
            overlap = iou(track.bbox, box)
            inside = center_inside(track.bbox, box)
            if not inside and overlap < 0.05:
                continue
            score = overlap + (1.0 if inside else 0.0)
            if score > best_score:
                best, best_score = track, score
        if best is None:
            return False
        for track in self.tracks.values():
            track.is_target = False
        best.is_target = True
        if self.target_id != best.track_id:
            self.target_locks += 1
        self.target_id = best.track_id
        return True

    def lock_frontal(self, width: int, height: int) -> bool:
        """Fallback without a designated box: the centered, front-facing face at startup."""
        best = None
        best_score = -1.0
        for track in self.tracks.values():
            if track.bbox[2] < MIN_FACE_WIDTH or track.yaw_ratio > MAX_YAW_RATIO:
                continue
            cx = track.bbox[0] + track.bbox[2] / 2.0
            cy = track.bbox[1] + track.bbox[3] / 2.0
            offset = np.hypot(cx - width / 2.0, cy - height / 2.0)
            span = max(1.0, np.hypot(width, height) / 2.0)
            score = (1.0 - min(1.0, offset / span)) * track.bbox[2] / max(track.yaw_ratio, 1.0)
            if score > best_score:
                best, best_score = track, score
        if best is None:
            return False
        for track in self.tracks.values():
            track.is_target = False
        best.is_target = True
        if self.target_id != best.track_id:
            self.target_locks += 1
        self.target_id = best.track_id
        return True

    def target(self) -> FaceTrack | None:
        if self.target_id is None:
            return None
        return self.tracks.get(self.target_id)


def apply_visibility(track: FaceTrack):
    """Skip HR samples when the face is too small or the skin signal is gone.

    The nose-to-cheek ratio flags a turn, but a mild angle still leaves both
    cheeks usable. Yaw only rejects a face when most regions have already failed,
    which is what a true profile looks like. A usable face with six live regions
    is kept.
    """
    width = track.bbox[2]
    if width < MIN_FACE_WIDTH:
        track.visible = False
        track.skip_reason = "too small"
    elif track.valid_roi_count < MIN_VALID_ROIS:
        track.visible = False
        track.skip_reason = "skin occluded"
    elif track.yaw_ratio > MAX_YAW_RATIO and track.valid_roi_count < 5:
        track.visible = False
        track.skip_reason = "not frontal"
    else:
        track.visible = True
        track.skip_reason = ""


def smoke_identity_swap() -> None:
    """Two faces listed in opposite order must keep the ids they were born with."""
    tracker = MultiFaceTracker()

    def obs(box, bin_index):
        hist = np.zeros(64, dtype=np.float32)
        hist[bin_index] = 1.0
        coords = np.zeros((478, 2), dtype=np.float32)
        coords[:, 0] = box[0] + box[2] / 2.0
        coords[:, 1] = box[1] + box[3] / 2.0
        return FaceObservation(bbox=box, coords=coords, appearance=hist, yaw_ratio=1.0)

    left, right = (10, 20, 90, 120), (240, 18, 100, 130)
    tracker.update([obs(left, 2), obs(right, 20)], 0.0)
    born = {track.track_id: track.bbox[0] for track in tracker.tracks.values()}
    left_id = min(born, key=born.get)
    right_id = max(born, key=born.get)
    tracker.update([obs((242, 22, 100, 130), 20), obs((14, 24, 90, 120), 2)], 1.0 / 30.0)
    now_left = min(tracker.tracks.values(), key=lambda track: track.bbox[0])
    now_right = max(tracker.tracks.values(), key=lambda track: track.bbox[0])
    if now_left.track_id != left_id or now_right.track_id != right_id:
        raise AssertionError(f"id swap: born {(left_id, right_id)} now {(now_left.track_id, now_right.track_id)}")
    if len(tracker.tracks) != 2:
        raise AssertionError(f"expected 2 tracks, found {len(tracker.tracks)}")
