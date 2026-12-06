"""Clip discovery, contact ground truth, and frame clocks for UBFC (clean + constraint versions).

A constraint clip keeps its source subject's identity, so splits made on subjects
automatically keep every constraint version of a person on the same side.
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from experiments.common import paths
from stage1 import _frame_timestamps

# Constraint folders usable today. Do NOT add the C3 multi-face folders as they are: their
# bystander/intruder faces were drawn from all subjects (test ones included), so a clip's split
# must account for every face in it (sidecar bystanders[].id / intruder), not only the target.
UBFC_CONDITIONS = (
    "C1_lowlight",
    "C4_compression",
    "C4_low_fps",
    "C4_low_resolution",
    "C7_masked",
)
UBFC_SOURCES = ("DATASET_1", "DATASET_2")


@dataclass(frozen=True)
class Clip:
    dataset: str  # "ubfc"
    condition: str  # "clean" or a constraint folder name
    source: str  # "DATASET_1" | "DATASET_2"
    name: str  # source folder, e.g. "subject3" or "10-gt"
    video: Path
    gt: Path

    @property
    def clip_id(self) -> str:
        prefix = "d1" if self.source == "DATASET_1" else "d2"
        return f"{prefix}_{self.name}"

    @property
    def subject(self) -> str:
        """Identity group used by the splits (shared by all conditions of one person)."""
        return f"ubfc_{self.clip_id}"

    @property
    def legacy_label(self) -> str:
        """Label used by the original stage4 feature cache (data/ubfc_features)."""
        return self.name if self.source == "DATASET_2" else f"d1_{self.name}"

    @property
    def folder(self) -> Path:
        return self.video.parent


@dataclass(frozen=True)
class PureLayoutClip(Clip):
    """A PURE session converted to UBFC-D2 layout (vid.avi + ground_truth.txt on the real frame
    clock, scripts/pure_to_ubfc_layout.py), or one of its constraint clips. Read exactly like a
    UBFC-D2 clip (source "PURE"); keeps PURE's clip/subject ids so the splits stay PURE's."""

    @property
    def clip_id(self) -> str:
        return f"pure_{self.name}"

    @property
    def subject(self) -> str:
        return f"pure_{self.name[:2]}"


PURE_CONVERTED = "clean_converted"  # the lossless converted clean sessions (conversion check only)


def pure_layout_clips(condition: str) -> list[PureLayoutClip]:
    """Converted PURE sessions (condition PURE_CONVERTED) or their constraint clips."""
    base = (paths.PURE_AS_UBFC if condition == PURE_CONVERTED else paths.PURE_AS_UBFC / "CONSTRAINTS" / condition) / "PURE"
    if not base.is_dir():
        return []
    clips = []
    for folder in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith(".")):
        video = _video_in(folder)
        if video is not None and (folder / "ground_truth.txt").is_file():
            clips.append(PureLayoutClip("ubfc", condition, "PURE", folder.name, video, folder / "ground_truth.txt"))
    return clips


def _video_in(folder: Path) -> Path | None:
    for candidate in ("vid.mp4", "vid.avi"):
        if (folder / candidate).is_file():
            return folder / candidate
    return None


def ubfc_clips(condition: str = "clean") -> list[Clip]:
    """All UBFC clips of one condition that have both a video and a contact ground truth."""
    root = paths.UBFC if condition == "clean" else paths.CONSTRAINTS / condition
    clips = []
    for source in UBFC_SOURCES:
        base = root / source
        if not base.is_dir():
            continue
        for folder in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith(".")):
            video = _video_in(folder)
            gt = folder / ("gtdump.xmp" if source == "DATASET_1" else "ground_truth.txt")
            if video is not None and gt.is_file():
                clips.append(Clip("ubfc", condition, source, folder.name, video, gt))
    return clips


def cached_features(condition: str) -> list[tuple[str, str, Path]]:
    """(clip_id, subject, feature path) for every UBFC clip already extracted (local, no drive)."""
    if condition == "clean":
        found = []
        for path in sorted(paths.CLEAN_UBFC_FEATURES.glob("*.npz")):
            if path.stem.endswith(("_stage1", "_stage2")):
                continue
            clip_id = path.stem if path.stem.startswith("d1_") else f"d2_{path.stem}"
            found.append((clip_id, f"ubfc_{clip_id}", path))
        return found
    folder = paths.FEATURES / "ubfc" / condition
    return [
        (p.stem, f"ubfc_{p.stem}", p)
        for p in sorted(folder.glob("*.npz"))
        if not p.name.endswith(".tmp.npz")
    ]


def cached_external(dataset: str) -> list[tuple[str, str, Path]]:
    """(clip_id, subject, path) for extracted PURE ("pure_01-02" -> "pure_01") or
    UBFC-Phys ("phys_s23_T1" -> "phys_s23") clips."""
    found = []
    for path in sorted((paths.FEATURES / dataset / "clean").glob("*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        clip_id = path.stem
        subject = clip_id[:7] if dataset == "pure" else clip_id.rsplit("_", 1)[0]
        found.append((clip_id, subject, path))
    return found


@dataclass(frozen=True)
class PureClip:
    """PURE session NN-MM: PNG frames named Image<ns>.png + NN-MM.json (CMS50E at ~60 Hz)."""

    session: str
    video: Path  # folder of PNG frames
    gt: Path
    dataset: str = "pure"
    condition: str = "clean"

    @property
    def clip_id(self) -> str:
        return f"pure_{self.session}"

    @property
    def subject(self) -> str:
        return f"pure_{self.session[:2]}"


@dataclass(frozen=True)
class PhysClip:
    """UBFC-Phys sN task Tk: vid_sN_Tk.avi (35 fps) + bvp_sN_Tk.csv (64 Hz, Empatica E4)."""

    person: str  # e.g. "s23"
    task: str  # "T1" | "T2" | "T3"
    video: Path
    gt: Path
    dataset: str = "ubfc_phys"
    condition: str = "clean"
    bvp_fs: float = 64.0

    @property
    def clip_id(self) -> str:
        return f"phys_{self.person}_{self.task}"

    @property
    def subject(self) -> str:
        return f"phys_{self.person}"


def pure_clips() -> list[PureClip]:
    root = paths.PURE_DATA
    return [
        PureClip(folder.name, folder, root / f"{folder.name}.json")
        for folder in sorted(p for p in root.iterdir() if p.is_dir() and len(p.name) == 5 and p.name[2] == "-")
        if (root / f"{folder.name}.json").is_file()
    ]


def phys_clips() -> list[PhysClip]:
    clips = []
    for folder in sorted(p for p in paths.UBFC_PHYS_DATA.iterdir() if p.is_dir() and p.name.startswith("s")):
        for task in ("T1", "T2", "T3"):
            video = folder / f"vid_{folder.name}_{task}.avi"
            gt = folder / f"bvp_{folder.name}_{task}.csv"
            if video.is_file() and gt.is_file():
                clips.append(PhysClip(folder.name, task, video, gt))
    return clips


def _pure_frame_ns(folder: Path) -> tuple[list[Path], np.ndarray]:
    files = sorted(folder.glob("Image*.png"), key=lambda p: int(p.stem[5:]))
    return files, np.array([int(p.stem[5:]) for p in files], dtype=np.int64)


def _video_frames(video: Path):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {video}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield frame
    finally:
        capture.release()


def open_frames(clip):
    """(BGR frame generator, frame times in s on the contact clock, nominal fps)."""
    if clip.dataset == "pure":
        files, ns = _pure_frame_ns(clip.video)
        times = (ns - ns[0]) / 1e9
        fps = (len(times) - 1) / max(times[-1], 1e-6)
        return (cv2.imread(str(p)) for p in files), times, fps
    capture = cv2.VideoCapture(str(clip.video))
    n_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    if clip.dataset == "ubfc":
        times = frame_times(clip, n_frames, fps)
    else:
        times = np.arange(n_frames, dtype=np.float64) / fps
    return _video_frames(clip.video), times, fps


def load_contact(clip) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Contact PPG on its own clock: (time_s, ppg, displayed_hr). HR is NaN when not recorded."""
    if clip.dataset == "pure":
        package = json.loads(clip.gt.read_text())["/FullPackage"]
        _, frame_ns = _pure_frame_ns(clip.video)
        ns = np.array([entry["Timestamp"] for entry in package], dtype=np.int64)
        ppg = np.array([entry["Value"]["waveform"] for entry in package], dtype=np.float64)
        hr = np.array([entry["Value"]["pulseRate"] for entry in package], dtype=np.float64)
        return (ns - frame_ns[0]) / 1e9, ppg, hr
    if clip.dataset == "ubfc_phys":
        ppg = np.loadtxt(clip.gt, delimiter=",", ndmin=1).astype(np.float64).ravel()
        return np.arange(len(ppg)) / clip.bvp_fs, ppg, np.full(len(ppg), np.nan)
    if clip.source == "DATASET_1":
        table = np.loadtxt(clip.gt, delimiter=",")
        return table[:, 0] / 1000.0, table[:, 3], table[:, 1]
    raw = np.loadtxt(clip.gt)
    return raw[2], raw[0], raw[1]


def _sidecar_fps_in(folder: Path) -> float | None:
    sidecar = folder / "sidecar.json"
    if not sidecar.is_file():
        return None
    info = json.loads(sidecar.read_text())
    return float(info["fps_in"]["float"])


def _source_frame_indices(folder: Path, n_frames: int) -> np.ndarray:
    """Index of each output frame in the source video. Low-fps tiers drop frames (VFR)."""
    table = folder / "timestamps.csv"
    if not table.is_file():
        return np.arange(n_frames)
    with table.open() as fh:
        rows = list(csv.DictReader(fh))
    indices = np.array([int(row["src_frame_index"]) for row in rows], dtype=np.int64)
    if len(indices) < n_frames:
        raise ValueError(f"{table}: {len(indices)} rows for {n_frames} video frames")
    return indices[:n_frames]


def frame_times(clip: Clip, n_frames: int, capture_fps: float) -> np.ndarray:
    """Seconds of each decoded frame on the contact-PPG clock.

    Clean clips reproduce stage1._frame_timestamps exactly so cached features match.
    Constraint clips map each output frame back to its source frame. For the VFR low-fps
    tier, index / (average fps) keeps the duration but misplaces frames by up to ~0.4 s,
    because the real gaps vary between ~0.08 and ~0.22 s.
    """
    if clip.condition == "clean":
        gt = clip.gt if clip.source == "DATASET_2" else None
        return _frame_timestamps(n_frames, capture_fps, gt)

    indices = _source_frame_indices(clip.folder, n_frames)
    if clip.source in ("DATASET_2", "PURE"):  # ground_truth.txt row 2 = time of every source frame
        clock = np.loadtxt(clip.gt)[2]
        if indices[-1] < len(clock):
            return clock[indices].astype(np.float64)
    fps = _sidecar_fps_in(clip.folder) or capture_fps
    return indices.astype(np.float64) / fps
