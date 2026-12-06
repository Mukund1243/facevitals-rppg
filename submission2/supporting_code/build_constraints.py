"""Build constraint copies (C1, C4 x3, C5 low-fps, C7, C2, C3) of UBFC-rPPG on the external drive.

Sources are only read. Every output lives under CONSTRAINTS/. Each derived clip gets the
original ground-truth file copied byte-for-byte beside it plus a sidecar.json.

Usage:
  .venv/bin/python build_constraints.py selftest
  .venv/bin/python build_constraints.py run [--only DATASET_2/subject3] [--passes AB] [--workers 2]
  .venv/bin/python build_constraints.py run --passes L          # C5 / C4+C5 low-fps tiers
  .venv/bin/python build_constraints.py run --passes M          # 16 subjects x 3 tiers, 48 videos
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

# data root: FACEVITALS_DATA. FACEVITALS_SOURCE_ROOT points the same generators at another dataset in
# UBFC layout (PURE/AS_UBFC, made by scripts/pure_to_ubfc_layout.py); outputs go to <root>/CONSTRAINTS.
UBFC = Path(os.environ.get("FACEVITALS_SOURCE_ROOT")
            or Path(os.environ.get("FACEVITALS_DATA", "/Volumes/My Passport")) / "UBFC")
OUT = UBFC / "CONSTRAINTS"
LOGS = OUT / "_logs"
STAGE = Path(os.environ.get("UBFC_STAGE", "/tmp/ubfc_constraints_stage"))
FAILURES = OUT / "FAILURES.txt"
MODEL = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
MIN_FREE_GB = 80
HR_NOTE = "Heart-rate reference is the contact PPG waveform, not the oximeter display column."
SYNTH_LABEL = "SYNTHETIC, not a clinical skin-tone dataset"
PRIVACY_SUBJECTS = {"subject21", "subject27"}
PRIVACY_NOTE = ("UBFC readme: facial images of DATASET_2 subjects 21 and 27 must not be included "
                "in any publication, presentation, or report.")

# ---- constraint parameters (single source of truth; sidecar 'params' must equal these) ----
SEED = 0
C1_THREADS = 4
C1_PARAMS = {"gain": 0.18, "poisson_scale": 255, "gaussian_sigma": 0.02, "random_seed": SEED,
             "rng": f"numpy Generator.poisson / standard_normal; frame split into {C1_THREADS} row bands, "
                    f"band b uses default_rng(SeedSequence(0).spawn({C1_THREADS})[b]); fresh per clip"}
C4R_PARAMS = {"down_width": 320, "down_height": 240, "down_interp": "cv2.INTER_AREA",
              "up_interp": "cv2.INTER_LINEAR"}
C4F_PARAMS = {"keep_every": 3, "extra_drop_window_s": 0.5, "extra_drops_per_window": 1,
              "random_seed": SEED,
              "rng": "numpy.random.default_rng(0); one uniformly chosen stride-3 candidate dropped per 0.5 s window",
              "timing": "VFR: kept frames keep their original video-clock PTS"}
C4C_PARAMS = {"codec": "libx264", "bitrate_kbps": 400, "maxrate_kbps": 400, "bufsize_kbps": 800,
              "preset": "veryfast", "pix_fmt": "yuv420p"}
GOP_FRAMES = 100  # at ~10 fps this is a 10 s keyframe, 0.1 Hz, below the 0.7 Hz HR band
C5S_PARAMS = {"keep_every": 3, "timing": "CFR: output frame k is source frame 3k at time 3k/fps_in, played at fps/3",
              "bitrate_kbps": 400, "maxrate_kbps": 400, "bufsize_kbps": 800, "gop_frames": GOP_FRAMES,
              "codec": "libx264", "pix_fmt": "yuv420p"}
C5A_PARAMS = {"group": 3, "aggregate": "mean of 3 source frames, rounded to uint8",
              "timestamp": "center frame (group_start + 1) / fps_in",
              "bitrate_kbps": 400, "maxrate_kbps": 400, "bufsize_kbps": 800, "gop_frames": GOP_FRAMES,
              "codec": "libx264", "pix_fmt": "yuv420p"}
C45_PARAMS = {"down_width": 320, "down_height": 240, "down_interp": "cv2.INTER_AREA", "upscale": False,
              "keep_every": 3, "timing": "CFR 10 fps after native 320x240 downsample",
              "bitrate_kbps": 400, "maxrate_kbps": 400, "bufsize_kbps": 800, "gop_frames": GOP_FRAMES,
              "codec": "libx264", "pix_fmt": "yuv420p"}
C7_PARAMS = {"mask_rgb": [190, 215, 235], "carry_forward_max_frames": 3,
             "polygon": "lower face oval 234->152->454, top edge 447-345..349-343-412-197-188-114-120..116-227"}
C2_DARK = {"face_mult_rgb": [0.75, 0.45, 0.35], "face_region": "face-oval polygon, Gaussian feather sigma 7 px",
           "carry_forward_max_frames": 3}
C2_VIT = {**C2_DARK, "vitiligo_mult_rgb": [1.15, 1.25, 1.20],
          "vitiligo_region": "viewer's-left malar polygon (smaller x than nose tip), applied to ORIGINAL pixels",
          "vitiligo_feather_sigma_px": 2}
C3_BASE = {"paste_width_frac": 0.35, "paste_margin_px": 8, "paste_corner": "upper-right",
           "intruder_crop": "square around intruder landmark bbox x1.35, EMA 0.8 old / 0.2 new",
           "alpha": "feathered ellipse, sigma 6 px", "intruder_shorter": "loops from frame 0"}

HQ_ENC = ["-c:v", "libx264", "-preset", "fast", "-crf", "12", "-pix_fmt", "yuv420p"]
COMP_ENC = ["-c:v", "libx264", "-preset", "veryfast", "-b:v", "400k", "-maxrate", "400k",
            "-bufsize", "800k", "-pix_fmt", "yuv420p"]
LOWFPS_ENC = COMP_ENC + ["-g", str(GOP_FRAMES), "-keyint_min", str(GOP_FRAMES), "-sc_threshold", "0"]

# MediaPipe Face Mesh indices.
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
             377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
MASK_POLY = ([454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172,
              58, 132, 93, 234]
             + [227, 116, 117, 118, 119, 120, 114, 188, 197, 412, 343, 349, 348, 347, 346, 345, 447])
MOUTH_PTS = [13, 14]
EYE_PTS = [159, 145, 386, 374]
NOSE_TIP = 4
# Malar polygons copied from stage1.py ROI_INDICES; side is chosen per frame by pixel x.
MALAR_A = [117, 118, 101, 36, 203, 206, 216, 207, 187, 147, 123]
MALAR_B = [346, 347, 330, 266, 423, 426, 436, 427, 411, 376, 352]

SUBSET = [("DATASET_1", "5-gt"), ("DATASET_1", "after-exercise"), ("DATASET_2", "subject1"),
          ("DATASET_2", "subject3"), ("DATASET_2", "subject10"), ("DATASET_2", "subject11"),
          ("DATASET_2", "subject12"), ("DATASET_2", "subject15"), ("DATASET_2", "subject16"),
          ("DATASET_2", "subject17")]
# 16 targets x 3 tiers = 48 videos. Bystanders still come from the full privacy-safe pool.
MULTIFACE_SUBJECTS = {("DATASET_1", "10-gt"), ("DATASET_1", "11-gt"), ("DATASET_1", "12-gt"),
                      ("DATASET_1", "5-gt"), ("DATASET_1", "6-gt"), ("DATASET_1", "7-gt"),
                      ("DATASET_1", "8-gt"), ("DATASET_1", "after-exercise"),
                      ("DATASET_2", "subject1"), ("DATASET_2", "subject3"), ("DATASET_2", "subject10"),
                      ("DATASET_2", "subject11"), ("DATASET_2", "subject12"), ("DATASET_2", "subject15"),
                      ("DATASET_2", "subject16"), ("DATASET_2", "subject17")}
# Held-out C3 test (Round-1 package, Dec 2026): the 10 UBFC D2 test subjects as targets, so the C3
# heart-rate error is measured on people the final model never trained on. subject3 is already above.
MULTIFACE_SUBJECTS |= {("DATASET_2", s) for s in ("subject8", "subject14", "subject18", "subject22", "subject30",
                                                  "subject34", "subject36", "subject42", "subject48")}
# Validation targets (Dec 2026, report loss curves): C3 for the val subjects so C3 can be monitored on
# val like every other condition. subject27 is excluded (privacy, and it failed C5).
MULTIFACE_SUBJECTS |= {("DATASET_2", s) for s in ("subject24", "subject32", "subject37", "subject40", "subject44")}


@dataclass(frozen=True)
class Source:
    dataset: str
    subject: str

    @property
    def dir(self) -> Path:
        return UBFC / self.dataset / self.subject

    @property
    def video(self) -> Path:
        return self.dir / "vid.avi"

    @property
    def gt(self) -> Path:
        return self.dir / ("gtdump.xmp" if self.dataset == "DATASET_1" else "ground_truth.txt")

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.subject}"


@dataclass(frozen=True)
class Job:
    kind: str          # C1, C4R, C4F, C4C, C7, C2D, C2V, C3
    folder: str
    video_name: str
    sidecar_name: str


JOBS = {
    "C1": Job("C1", "C1_lowlight", "vid.mp4", "sidecar.json"),
    "C4R": Job("C4R", "C4_low_resolution", "vid.mp4", "sidecar.json"),
    "C4F": Job("C4F", "C4_low_fps", "vid.mp4", "sidecar.json"),
    "C4C": Job("C4C", "C4_compression", "vid.mp4", "sidecar.json"),
    "C5S": Job("C5S", "C5_lowfps_10_skip", "vid.mp4", "sidecar.json"),
    "C5A": Job("C5A", "C5_lowfps_10_avg", "vid.mp4", "sidecar.json"),
    "C45": Job("C45", "C4C5_lowres_lowfps", "vid.mp4", "sidecar.json"),
    "C7": Job("C7", "C7_mask", "vid.mp4", "sidecar.json"),
    "C2D": Job("C2D", "C2_synthetic_melanin", "vid_dark.mp4", "sidecar_dark.json"),
    "C2V": Job("C2V", "C2_synthetic_melanin", "vid_dark_vitiligo.mp4", "sidecar_dark_vitiligo.json"),
    "C3": Job("C3", "C3_two_face", "vid.mp4", "sidecar.json"),
    "C3S": Job("C3S", "C3_side_by_side", "vid.mp4", "sidecar.json"),
    "C3M": Job("C3M", "C3_moving_bystander", "vid.mp4", "sidecar.json"),
    "C3G": Job("C3G", "C3_three_face", "vid.mp4", "sidecar.json"),
}
CONSTRAINT_ID = {"C1": "C1_lowlight", "C4R": "C4_low_resolution", "C4F": "C4_low_fps",
                 "C4C": "C4_compression", "C5S": "C5_lowfps_10_skip", "C5A": "C5_lowfps_10_avg",
                 "C45": "C4C5_lowres_lowfps", "C7": "C7_mask", "C2D": "C2_synthetic_melanin/dark",
                 "C2V": "C2_synthetic_melanin/dark_vitiligo", "C3": "C3_two_face",
                 "C3S": "C3_side_by_side", "C3M": "C3_moving_bystander", "C3G": "C3_three_face"}
PASS_A = ["C1", "C4R", "C4F", "C4C"]
PASS_L = ["C5S", "C5A", "C45"]
LOWFPS_KINDS = set(PASS_L)
PASS_B = ["C7", "C2D", "C2V", "C3"]
PASS_M = ["C3S", "C3M", "C3G"]
C3_LABEL = "COMPOSITE, multi-person C3 recording"
C3S_PARAMS = {"layout": "side_by_side", "bystander_scale_when_larger": 1.10, "seam_px": 16,
              "min_hr_gap_bpm": 15, "encoder": "libx264 crf 12"}
C3M_PARAMS = {"layout": "moving_bystander", "crop_width_frac": 0.42, "min_crop_frac": 0.28,
              "gap_px": 15, "absent": [0, 4], "enter": [4, 8], "drift": [8, 22], "exit": [22, 26],
              "reenter_s": 28, "min_hr_gap_bpm": 15, "encoder": "libx264 crf 12"}
C3G_PARAMS = {"layout": "three_face", "bystanders": 2, "min_hr_gap_bpm": 15,
              "min_bystander_gap_bpm": 10, "encoder": "libx264 crf 12"}


# ------------------------------------------------------------------ utilities

def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def record_failure(where: str, err: BaseException) -> None:
    tb = "".join(traceback.format_exception_only(type(err), err)).strip()
    with open(FAILURES, "a") as fh:
        fh.write(f"{datetime.now(timezone.utc).isoformat()}\t{where}\t{tb}\n")
    log(f"FAILED {where}: {tb}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ffprobe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,nb_frames,avg_frame_rate,r_frame_rate,bit_rate:format=duration,size",
         "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    st, fm = data["streams"][0], data["format"]
    return {"width": int(st["width"]), "height": int(st["height"]),
            "nb_frames": int(st.get("nb_frames", 0) or 0), "avg_frame_rate": st["avg_frame_rate"],
            "r_frame_rate": st["r_frame_rate"], "duration": float(fm["duration"]),
            "size_bytes": int(fm["size"]), "bit_rate": int(st.get("bit_rate") or fm.get("bit_rate") or 0)}


def frac_float(s: str) -> float:
    return float(Fraction(s))


def all_sources() -> list[Source]:
    found = []
    for ds in ("DATASET_1", "DATASET_2", "PURE"):  # PURE: sessions converted to UBFC-D2 layout
        if not (UBFC / ds).is_dir():
            continue
        for d in sorted((UBFC / ds).iterdir(), key=lambda p: p.name):
            if not d.is_dir() or d.name.startswith("."):
                continue
            src = Source(ds, d.name)
            if src.video.is_file() and src.gt.is_file():
                found.append(src)
            else:
                log(f"skip {src.key}: missing vid.avi or ground truth")
    return found


def intruder_for(src: Source) -> Source | None:
    pair = (src.dataset, src.subject)
    if pair not in SUBSET:
        return None
    nxt = SUBSET[(SUBSET.index(pair) + 1) % len(SUBSET)]
    return Source(*nxt)


def expected_params(kind: str, src: Source) -> dict:
    if kind == "C3":
        intr = intruder_for(src)
        return {**C3_BASE, "intruder": intr.key if intr else None}
    return {"C1": C1_PARAMS, "C4R": C4R_PARAMS, "C4F": C4F_PARAMS, "C4C": C4C_PARAMS,
            "C5S": C5S_PARAMS, "C5A": C5A_PARAMS, "C45": C45_PARAMS,
            "C3S": C3S_PARAMS, "C3M": C3M_PARAMS, "C3G": C3G_PARAMS,
            "C7": C7_PARAMS, "C2D": C2_DARK, "C2V": C2_VIT}[kind]


def out_dir(job: Job, src: Source) -> Path:
    return OUT / job.folder / src.dataset / src.subject


def is_done(kind: str, src: Source) -> bool:
    job = JOBS[kind]
    d = out_dir(job, src)
    sc, vid = d / job.sidecar_name, d / job.video_name
    if not (sc.is_file() and vid.is_file()):
        return False
    try:
        meta = json.loads(sc.read_text())
        same = json.loads(json.dumps(expected_params(kind, src))) == meta.get("params")
        complete = meta.get("frames_in") == meta.get("source_frames_ffprobe")
        return same and complete and ffprobe(vid)["nb_frames"] == meta.get("frames_out")
    except Exception:
        return False


# ------------------------------------------------------------------ transforms

def c1_rngs() -> list[np.random.Generator]:
    return [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(C1_THREADS)]


_C1_POOL: ThreadPoolExecutor | None = None


def lowlight(frame: np.ndarray, rngs: list[np.random.Generator]) -> np.ndarray:
    """Profiling showed numpy's Poisson sampler was the pass-A bottleneck; it releases the GIL,
    so each row band is sampled in its own thread with its own seeded child generator."""
    global _C1_POOL
    if _C1_POOL is None:
        _C1_POOL = ThreadPoolExecutor(len(rngs))
    p = C1_PARAMS
    x = frame.astype(np.float32) * (p["gain"] / 255.0)
    out = np.empty(frame.shape, np.uint8)
    bands = np.array_split(np.arange(frame.shape[0]), len(rngs))

    def band(rng: np.random.Generator, rows: np.ndarray) -> None:
        sl = slice(int(rows[0]), int(rows[-1]) + 1)
        y = np.clip(rng.poisson(x[sl] * p["poisson_scale"]) / p["poisson_scale"], 0.0, 1.0)
        y = y + rng.standard_normal(y.shape, dtype=np.float32) * p["gaussian_sigma"]
        out[sl] = (np.clip(y, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    list(_C1_POOL.map(band, rngs, bands))
    return out


def low_resolution(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (C4R_PARAMS["down_width"], C4R_PARAMS["down_height"]),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def low_resolution_native(frame: np.ndarray) -> np.ndarray:
    """320x240 with no upscale, so the file really has QVGA pixels."""
    return cv2.resize(frame, (C45_PARAMS["down_width"], C45_PARAMS["down_height"]),
                      interpolation=cv2.INTER_AREA)


def stride_indices(n_frames: int, stride: int = 3) -> list[int]:
    return list(range(0, n_frames, stride))


def avg_centers(n_frames: int, group: int = 3) -> list[int]:
    """Center index of each complete group. Time is center / fps_in, i.e. (start + 1) / fps for groups of 3."""
    return [start + group // 2 for start in range(0, n_frames - n_frames % group, group)]


def third_rate(fps_str: str) -> str:
    rate = Fraction(fps_str) / 3
    return f"{rate.numerator}/{rate.denominator}"


def write_clock(path: Path, rows: list[tuple[int, float]]) -> None:
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["out_index", "src_frame_index", "video_time_s"])
        for out_i, (src_i, t) in enumerate(rows):
            wr.writerow([out_i, src_i, f"{t:.6f}"])


def low_fps_kept(n_frames: int, fps: float, seed: int = SEED) -> list[int]:
    cand = np.arange(0, n_frames, C4F_PARAMS["keep_every"])
    window = np.floor(cand / fps / C4F_PARAMS["extra_drop_window_s"]).astype(int)
    rng = np.random.default_rng(seed)
    dropped = {int(rng.choice(cand[window == w])) for w in np.unique(window)}
    return [int(c) for c in cand if int(c) not in dropped]


def balanced_sum(terms: list[str]) -> str:
    """a+b+c... nested as a balanced tree: ffmpeg's expression parser has a depth limit."""
    if len(terms) == 1:
        return terms[0]
    mid = len(terms) // 2
    return f"({balanced_sum(terms[:mid])}+{balanced_sum(terms[mid:])})"


def select_expr(kept: list[int], n_frames: int) -> str:
    stride = C4F_PARAMS["keep_every"]
    dropped = sorted(set(range(0, n_frames, stride)) - set(kept))
    drop_terms = balanced_sum([f"eq(n\\,{d})" for d in dropped]) if dropped else "0"
    return f"select=not(mod(n\\,{stride}))*not({drop_terms})"


def bgr_mult(rgb: list[float]) -> np.ndarray:
    return np.array(rgb[::-1], dtype=np.float32)


def poly(pts: np.ndarray, idx: list[int]) -> np.ndarray:
    return np.round(pts[idx]).astype(np.int32)


def fill_mask(shape, polygon: np.ndarray, sigma: float) -> np.ndarray:
    m = np.zeros(shape[:2], np.float32)
    cv2.fillPoly(m, [polygon], 1.0)
    return cv2.GaussianBlur(m, (0, 0), sigma) if sigma > 0 else m


def viewer_left_malar(pts: np.ndarray) -> tuple[list[int], bool]:
    """Return the malar polygon on the image-left side and whether it is cleanly left of the nose."""
    ax, bx = pts[MALAR_A, 0].mean(), pts[MALAR_B, 0].mean()
    idx = MALAR_A if ax < bx else MALAR_B
    return idx, bool(pts[idx, 0].mean() < pts[NOSE_TIP, 0])


def darken(frame: np.ndarray, pts: np.ndarray) -> np.ndarray:
    m = fill_mask(frame.shape, poly(pts, FACE_OVAL), 7)[..., None]
    gain = 1.0 + m * (bgr_mult(C2_DARK["face_mult_rgb"]) - 1.0)
    return np.clip(frame.astype(np.float32) * gain, 0, 255)


def vitiligo(frame: np.ndarray, dark: np.ndarray, pts: np.ndarray) -> np.ndarray:
    idx, _ = viewer_left_malar(pts)
    p = fill_mask(frame.shape, poly(pts, idx), C2_VIT["vitiligo_feather_sigma_px"])[..., None]
    light = np.clip(frame.astype(np.float32) * bgr_mult(C2_VIT["vitiligo_mult_rgb"]), 0, 255)
    return dark * (1.0 - p) + light * p


def mask_checks(pts: np.ndarray, polygon: np.ndarray) -> bool:
    c = polygon.reshape(-1, 1, 2).astype(np.float32)
    inside = lambda i: cv2.pointPolygonTest(c, tuple(map(float, pts[i])), False) > 0
    return all(inside(i) for i in MOUTH_PTS) and not any(inside(i) for i in EYE_PTS)


# ------------------------------------------------------------------ encoding

class Encoder:
    def __init__(self, path: Path, w: int, h: int, fps: str, enc: list[str], vf: str | None, logf: Path):
        cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{w}x{h}", "-framerate", fps, "-i", "-"]
        if vf:
            cmd += ["-vf", vf, "-fps_mode", "passthrough"]
        cmd += enc + ["-an", "-movflags", "+faststart", "-f", "mp4", str(path)]
        self.path, self.log = path, open(logf, "w")
        self.size = (w, h)
        self.enc_args = enc
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log)
        self.error: BaseException | None = None

    def write(self, frame: np.ndarray) -> None:
        if self.error:
            return
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        except BaseException as e:  # broken pipe: keep the other outputs going
            self.error = e

    def close(self) -> None:
        try:
            self.proc.stdin.close()
        except BaseException as e:
            self.error = self.error or e
        rc = self.proc.wait()
        self.log.close()
        if rc != 0 and not self.error:
            self.error = RuntimeError(f"ffmpeg exit {rc}, see {self.log.name}")


@dataclass
class Ctx:
    src: Source
    w: int
    h: int
    n: int
    fps_str: str
    fps: float


def source_ctx(src: Source) -> Ctx:
    p = ffprobe(src.video)
    return Ctx(src, p["width"], p["height"], p["nb_frames"], p["r_frame_rate"], frac_float(p["r_frame_rate"]))


def stage_path(job: Job, src: Source) -> Path:
    # ponytail: encode on local SSD, then one sequential copy to the USB HDD. Interleaved
    # writes + reads on the exFAT HDD stalled the first trial to <1 fps.
    d = STAGE / job.folder / src.dataset / src.subject
    d.mkdir(parents=True, exist_ok=True)
    return d / job.video_name


def open_job(kind: str, ctx: Ctx, vf: str | None = None) -> Encoder:
    job = JOBS[kind]
    out_dir(job, ctx.src).mkdir(parents=True, exist_ok=True)
    tmp = stage_path(job, ctx.src)
    logf = LOGS / f"ffmpeg_{job.folder}_{ctx.src.dataset}_{ctx.src.subject}_{job.video_name}.log"
    if kind in LOWFPS_KINDS:
        size = (C45_PARAMS["down_width"], C45_PARAMS["down_height"]) if kind == "C45" else (ctx.w, ctx.h)
        return Encoder(tmp, size[0], size[1], third_rate(ctx.fps_str), LOWFPS_ENC, vf, logf)
    return Encoder(tmp, ctx.w, ctx.h, ctx.fps_str, COMP_ENC if kind == "C4C" else HQ_ENC, vf, logf)


def keyframe_gaps(path: Path) -> list[float]:
    """Seconds between keyframes. -skip_frame nokey reads only I-frames."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey",
         "-show_entries", "frame=key_frame,best_effort_timestamp_time", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout
    times = []
    for line in out.splitlines():
        parts = [part for part in line.strip().strip(",").split(",") if part and part != "N/A"]
        if len(parts) >= 2 and parts[0] == "1":
            times.append(float(parts[1]))
    return list(np.diff(times)) if len(times) >= 2 else []


def copy_gt(src: Source, d: Path) -> tuple[Path, str]:
    dst = d / src.gt.name
    want = sha256(src.gt)
    if not dst.is_file() or sha256(dst) != want:
        shutil.copyfile(src.gt, dst)
    got = sha256(dst)
    if got != want:
        raise RuntimeError(f"ground truth copy hash mismatch {dst}")
    return dst, got


def finalize(kind: str, ctx: Ctx, enc: Encoder, frames_in: int, frames_expected: int, extra: dict) -> None:
    job = JOBS[kind]
    where = f"{job.folder}/{ctx.src.key}/{job.video_name}"
    enc.close()
    if enc.error:
        raise RuntimeError(f"encoder error: {enc.error}")
    if frames_in != ctx.n:  # a decode that stops early (USB read stall) must not pass as a short clip
        raise RuntimeError(f"read {frames_in} of {ctx.n} source frames")
    pr = ffprobe(enc.path)
    if (pr["width"], pr["height"]) != enc.size:
        raise RuntimeError(f"geometry {pr['width']}x{pr['height']} != {enc.size[0]}x{enc.size[1]}")
    if pr["nb_frames"] != frames_expected:
        raise RuntimeError(f"nb_frames {pr['nb_frames']} != expected {frames_expected}")
    span_tol = (3.5 if kind in LOWFPS_KINDS else 1.5) / ctx.fps
    if kind != "C4F" and abs(pr["duration"] - frames_in / ctx.fps) > span_tol:
        raise RuntimeError(f"duration {pr['duration']:.3f}s != {frames_in / ctx.fps:.3f}s")
    if kind in LOWFPS_KINDS:
        fps_out = frac_float(pr["avg_frame_rate"])
        if fps_out > 10.2:
            raise RuntimeError(f"fps {fps_out:.3f} exceeds 10 fps")
        if pr["bit_rate"] <= 0 or pr["bit_rate"] > 500_000:
            raise RuntimeError(f"bitrate {pr['bit_rate']} bps is outside 1..500000")
        gaps = keyframe_gaps(enc.path)
        if gaps and not all(8.0 <= gap <= 12.0 for gap in gaps):
            raise RuntimeError(f"keyframe spacing {gaps[:4]} is not ~10 s")
    d = out_dir(job, ctx.src)
    final = d / job.video_name
    drive_tmp = d / job.video_name.replace(".mp4", ".tmp.mp4")
    shutil.copyfile(enc.path, drive_tmp)
    if drive_tmp.stat().st_size != enc.path.stat().st_size:
        raise RuntimeError(f"copy to drive truncated: {drive_tmp}")
    os.replace(drive_tmp, final)
    enc.path.unlink()
    gt_copy, gt_hash = copy_gt(ctx.src, d)
    side = {
        "constraint_id": CONSTRAINT_ID[kind],
        "label": extra.pop("label", None) or (
            SYNTH_LABEL if kind in ("C2D", "C2V") else C3_LABEL if kind == "C3" or kind in PASS_M else None),
        "source_video": str(ctx.src.video), "output_video": str(final),
        "ground_truth_source": str(ctx.src.gt), "ground_truth_copy": str(gt_copy),
        "ground_truth_sha256": gt_hash, "ground_truth_unchanged": True,
        "frames_in": frames_in, "frames_out": pr["nb_frames"],
        "source_frames_ffprobe": ctx.n,
        "fps_in": {"rational": ctx.fps_str, "float": round(ctx.fps, 6)},
        "fps_out": {"avg_frame_rate": pr["avg_frame_rate"], "float": round(frac_float(pr["avg_frame_rate"]), 6)},
        "width": pr["width"], "height": pr["height"],
        "duration_out_s": pr["duration"], "size_bytes": pr["size_bytes"], "bit_rate_bps": pr["bit_rate"],
        "params": expected_params(kind, ctx.src),
        "random_seed": SEED if kind in ("C1", "C4F") else None,
        "encoder": {"args": enc.enc_args, "container": "mp4"},
        "face_missing_frames": extra.pop("face_missing_frames", None),
        "hr_reference_note": HR_NOTE,
        "illuminance_note": (
            "Simulated low-light stress test, not a lux-meter recording. "
            "Brightness is scaled by 0.18 and sensor noise is added to emulate illuminance at or below 50 lux."
            if kind == "C1" else None
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        **extra,
    }
    if ctx.src.subject in PRIVACY_SUBJECTS and ctx.src.dataset == "DATASET_2":
        side["privacy_note"] = PRIVACY_NOTE
    if kind in ("C2D", "C2V"):
        (d / "SYNTHETIC_LABEL.txt").write_text(SYNTH_LABEL + "\nColour simulation of UBFC-rPPG; not real Fitzpatrick or vitiligo data.\n")
    tmp_sc = d / (job.sidecar_name + ".tmp")
    tmp_sc.write_text(json.dumps(side, indent=2))
    os.replace(tmp_sc, d / job.sidecar_name)
    log(f"done {where}: {pr['nb_frames']} frames, {pr['avg_frame_rate']} fps, {pr['size_bytes'] / 1e6:.1f} MB")


def finalize_all(encoders: dict, ctx: Ctx, frames_in: int, expected: dict, extras: dict) -> None:
    for kind, enc in encoders.items():
        try:
            finalize(kind, ctx, enc, frames_in, expected[kind], extras.get(kind, {}))
        except Exception as e:
            try:
                enc.proc.kill()
            except Exception:
                pass
            record_failure(f"{JOBS[kind].folder}/{ctx.src.key}", e)


# ------------------------------------------------------------------ pass A

_KIND_FILTER: set[str] | None = None


def _set_kind_filter(kinds: list[str] | None) -> None:
    global _KIND_FILTER
    _KIND_FILTER = set(kinds) if kinds else None


def run_pass_a(src: Source) -> None:
    todo = [k for k in PASS_A if (_KIND_FILTER is None or k in _KIND_FILTER) and not is_done(k, src)]
    if not todo:
        log(f"pass A skip {src.key}: all done")
        return
    ctx = source_ctx(src)
    log(f"pass A {src.key}: {todo} ({ctx.n} frames @ {ctx.fps:.3f})")
    kept = low_fps_kept(ctx.n, ctx.fps)
    encs = {}
    for k in todo:
        try:
            encs[k] = open_job(k, ctx, select_expr(kept, ctx.n) if k == "C4F" else None)
        except Exception as e:
            record_failure(f"{JOBS[k].folder}/{src.key}", e)
    rngs = c1_rngs()
    cap = cv2.VideoCapture(str(src.video))
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if "C1" in encs:
                encs["C1"].write(lowlight(frame, rngs))
            if "C4R" in encs:
                encs["C4R"].write(low_resolution(frame))
            for k in ("C4F", "C4C"):
                if k in encs:
                    encs[k].write(frame)
            i += 1
    finally:
        cap.release()
    kept = [k for k in kept if k < i]
    extras = {}
    if "C4F" in encs:
        ts = out_dir(JOBS["C4F"], src) / "timestamps.csv"
        with open(ts, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["out_index", "src_frame_index", "video_time_s"])
            for o, s in enumerate(kept):
                wr.writerow([o, s, f"{s / ctx.fps:.6f}"])
        extras["C4F"] = {"timestamps_csv": str(ts), "kept_frames": len(kept),
                         "kept_ratio": round(len(kept) / i, 4),
                         "note": "Video-clock time of kept frames = src_frame_index / fps_in. No pulse samples invented."}
    expected = {k: (len(kept) if k == "C4F" else i) for k in encs}
    finalize_all(encs, ctx, i, expected, extras)


def _clock_extra(kind: str, src: Source, rows: list[tuple[int, float]], n_in: int, note: str) -> dict:
    path = out_dir(JOBS[kind], src) / "timestamps.csv"
    write_clock(path, rows)
    return {"timestamps_csv": str(path), "kept_frames": len(rows),
            "kept_ratio": round(len(rows) / n_in, 4) if n_in else 0, "note": note}


def run_pass_l(src: Source) -> None:
    """C5 skip, C5 exposure-average, and C4+C5 QVGA, all at fps/3 and <= 400 kbps."""
    todo = [k for k in PASS_L if (_KIND_FILTER is None or k in _KIND_FILTER) and not is_done(k, src)]
    if not todo:
        log(f"pass L skip {src.key}: all done")
        return
    ctx = source_ctx(src)
    log(f"pass L {src.key}: {todo} ({ctx.n} frames @ {ctx.fps:.3f})")
    encs = {}
    for k in todo:
        try:
            encs[k] = open_job(k, ctx)
        except Exception as e:
            record_failure(f"{JOBS[k].folder}/{src.key}", e)
    if not encs:
        return
    cap = cv2.VideoCapture(str(src.video))
    skip_rows, c45_rows, avg_rows, group = [], [], [], []
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % 3 == 0:
                clock = (i, i / ctx.fps)
                if "C5S" in encs:
                    encs["C5S"].write(frame)
                    skip_rows.append(clock)
                if "C45" in encs:
                    encs["C45"].write(low_resolution_native(frame))
                    c45_rows.append(clock)
            if "C5A" in encs:
                group.append(frame)
                if len(group) == 3:
                    averaged = np.rint(np.mean(group, axis=0)).astype(np.uint8)
                    encs["C5A"].write(averaged)
                    center = i - 1
                    avg_rows.append((center, center / ctx.fps))
                    group = []
            i += 1
    finally:
        cap.release()
    notes = {
        "C5S": "Uniform stride-3 CFR. video_time_s = src_frame_index / fps_in. No pulse samples invented.",
        "C45": "Stride-3 frame, then 320x240 with no upscale. video_time_s = src_frame_index / fps_in.",
        "C5A": "Mean of three frames. src_frame_index is the center frame; video_time_s = (group_start + 1) / fps_in.",
    }
    rows = {"C5S": skip_rows, "C45": c45_rows, "C5A": avg_rows}
    extras = {k: _clock_extra(k, src, rows[k], i, notes[k]) for k in encs}
    finalize_all(encs, ctx, i, {k: len(rows[k]) for k in encs}, extras)


# ------------------------------------------------------------------ pass B

def make_landmarker(num_faces: int = 1, video: bool = True):
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode
    if not MODEL.is_file():
        raise FileNotFoundError(f"face_landmarker.task not found at {MODEL}")
    opts = FaceLandmarkerOptions(  # same thresholds as stage1.py
        base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=RunningMode.VIDEO if video else RunningMode.IMAGE, num_faces=num_faces,
        min_face_detection_confidence=0.35, min_face_presence_confidence=0.40, min_tracking_confidence=0.50)
    return FaceLandmarker.create_from_options(opts)


def detect(lm, frame: np.ndarray, ts_ms: int | None) -> list[np.ndarray]:
    import mediapipe as mp
    h, w = frame.shape[:2]
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    res = lm.detect_for_video(img, ts_ms) if ts_ms is not None else lm.detect(img)
    return [np.array([[p.x * w, p.y * h] for p in face], np.float32) for face in res.face_landmarks]


class Tracker:
    """Carry the last landmarks forward for up to N missed frames."""

    def __init__(self, max_carry: int = 3):
        self.max_carry, self.last, self.miss_run = max_carry, None, 0
        self.raw_missing = self.unused = 0

    def update(self, faces: list[np.ndarray]) -> np.ndarray | None:
        if faces:
            self.last, self.miss_run = faces[0], 0
            return self.last
        self.raw_missing += 1
        self.miss_run += 1
        if self.last is not None and self.miss_run <= self.max_carry:
            return self.last
        self.unused += 1
        return None


class Intruder:
    def __init__(self, src: Source, size: int):
        self.src, self.size = src, size
        self.cap = cv2.VideoCapture(str(src.video))
        self.lm = make_landmarker()
        self.box = None  # cx, cy, side
        self.missing = self.loops = 0
        self.alpha = self._alpha(size)

    @staticmethod
    def _alpha(s: int) -> np.ndarray:
        a = np.zeros((s, s), np.float32)
        cv2.ellipse(a, (s // 2, s // 2), (int(s * 0.42), int(s * 0.47)), 0, 0, 360, 1.0, -1)
        return cv2.GaussianBlur(a, (0, 0), 6)[..., None]

    def next_crop(self, ts_ms: int) -> np.ndarray:
        ok, frame = self.cap.read()
        if not ok:
            self.cap.release()
            self.cap = cv2.VideoCapture(str(self.src.video))
            self.loops += 1
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError(f"cannot read intruder {self.src.video}")
        faces = detect(self.lm, frame, ts_ms)
        h, w = frame.shape[:2]
        if faces:
            p = faces[0]
            (x0, y0), (x1, y1) = p.min(0), p.max(0)
            new = np.array([(x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.35])
            self.box = new if self.box is None else 0.8 * self.box + 0.2 * new
        else:
            self.missing += 1
            if self.box is None:
                self.box = np.array([w / 2, h / 2, h * 0.6])
        cx, cy, side = self.box
        half = int(side / 2)
        padded = cv2.copyMakeBorder(frame, half, half, half, half, cv2.BORDER_REPLICATE)
        x, y = int(cx), int(cy)
        crop = padded[y:y + 2 * half, x:x + 2 * half]
        return cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA)

    def close(self):
        self.cap.release()
        self.lm.close()


def paste(frame: np.ndarray, crop: np.ndarray, alpha: np.ndarray, x0: int, y0: int) -> np.ndarray:
    out = frame.copy()
    s = crop.shape[0]
    roi = out[y0:y0 + s, x0:x0 + s].astype(np.float32)
    out[y0:y0 + s, x0:x0 + s] = (roi * (1 - alpha) + crop.astype(np.float32) * alpha + 0.5).astype(np.uint8)
    return out


def overlap_frac(pts: np.ndarray, rect: tuple[int, int, int, int]) -> float:
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    rx, ry, rs, _ = rect
    ix = max(0.0, min(x1, rx + rs) - max(x0, rx))
    iy = max(0.0, min(y1, ry + rs) - max(y0, ry))
    area = max((x1 - x0) * (y1 - y0), 1.0)
    return float(ix * iy / area)


def run_pass_b(src: Source) -> None:
    in_subset = (src.dataset, src.subject) in SUBSET
    todo = [k for k in PASS_B
            if (_KIND_FILTER is None or k in _KIND_FILTER) and (k == "C7" or in_subset) and not is_done(k, src)]
    if not todo:
        log(f"pass B skip {src.key}: all done")
        return
    ctx = source_ctx(src)
    log(f"pass B {src.key}: {todo} ({ctx.n} frames)")
    encs = {}
    for k in todo:
        try:
            encs[k] = open_job(k, ctx)
        except Exception as e:
            record_failure(f"{JOBS[k].folder}/{src.key}", e)
    lm = make_landmarker()
    trk_c7, trk_c2 = Tracker(C7_PARAMS["carry_forward_max_frames"]), Tracker(C2_DARK["carry_forward_max_frames"])
    mask_bgr = np.array(C7_PARAMS["mask_rgb"][::-1], np.uint8)
    intr, rect, max_ov, side_warn, mask_viol, c3_err = None, None, 0.0, 0, 0, None
    if "C3" in encs:
        size = int(round(ctx.w * C3_BASE["paste_width_frac"]))
        m = C3_BASE["paste_margin_px"]
        rect = (ctx.w - size - m, m, size, size)
        intr = Intruder(intruder_for(src), size)
    cap = cv2.VideoCapture(str(src.video))
    i, last_ts = 0, -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = max(int(round(i * 1000.0 / ctx.fps)), last_ts + 1)
            last_ts = ts
            faces = detect(lm, frame, ts)
            if "C7" in encs:
                pts = trk_c7.update(faces)
                out = frame.copy()
                if pts is not None:
                    pg = poly(pts, MASK_POLY)
                    mask_viol += 0 if mask_checks(pts, pg) else 1
                    cv2.fillPoly(out, [pg], tuple(int(v) for v in mask_bgr))
                encs["C7"].write(out)
            if "C2D" in encs or "C2V" in encs:
                pts = trk_c2.update(faces)
                if pts is None:
                    dark = frame.astype(np.float32)
                else:
                    dark = darken(frame, pts)
                    side_warn += 0 if viewer_left_malar(pts)[1] else 1
                if "C2D" in encs:
                    encs["C2D"].write(np.round(dark))
                if "C2V" in encs:
                    encs["C2V"].write(np.round(vitiligo(frame, dark, pts) if pts is not None else dark))
            if intr is not None and c3_err is None:
                try:
                    if faces:
                        max_ov = max(max_ov, overlap_frac(faces[0], rect))
                    encs["C3"].write(paste(frame, intr.next_crop(ts), intr.alpha, rect[0], rect[1]))
                except Exception as e:  # keep C7/C2 going if the intruder fails
                    c3_err = e
            i += 1
    finally:
        cap.release()
        lm.close()
        if intr:
            intr.close()
    if c3_err is not None:
        encs.pop("C3").proc.kill()
        record_failure(f"C3_two_face/{src.key}", c3_err)
    extras = {
        "C7": {"face_missing_frames": trk_c7.unused, "face_missing_frames_raw": trk_c7.raw_missing,
               "frames_left_unmasked": trk_c7.unused, "frames_mask_check_failed": mask_viol,
               "mask_check": "mouth landmarks 13,14 inside polygon; eyelid landmarks 159,145,386,374 outside"},
        "C2D": {"face_missing_frames": trk_c2.unused, "face_missing_frames_raw": trk_c2.raw_missing},
        "C2V": {"face_missing_frames": trk_c2.unused, "face_missing_frames_raw": trk_c2.raw_missing,
                "frames_vitiligo_side_ambiguous": side_warn},
    }
    if intr is not None:
        extras["C3"] = {"intruder_id": intr.src.key, "intruder_video": str(intr.src.video),
                        "paste_rect_xywh": list(rect), "intruder_loops": intr.loops,
                        "intruder_face_missing_frames": intr.missing,
                        "target_face_missing_frames": trk_c7.raw_missing if "C7" in todo else None,
                        "max_overlap_paste_vs_target_face_bbox": round(max_ov, 4),
                        "designated_target": "original centred face of this subject"}
    finalize_all(encs, ctx, i, {k: i for k in encs}, extras)


# ------------------------------------------------------------------ pass M (multi-face)

def is_private(src: Source) -> bool:
    return src.dataset == "DATASET_2" and src.subject in PRIVACY_SUBJECTS


def safe_sources() -> list[Source]:
    return [src for src in all_sources() if not is_private(src)]


def _stable_rng(label: str) -> np.random.Generator:
    digest = int(hashlib.sha256(f"{SEED}:{label}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng(digest)


def contact_arrays(src: Source) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = np.loadtxt(src.gt, delimiter="," if src.dataset == "DATASET_1" else None)
    if src.dataset == "DATASET_1":
        return raw[:, 0] / 1000.0, raw[:, 3], raw[:, 1]
    return raw[2], raw[0], raw[1]


def _peak_bpm(segment: np.ndarray, fs: float) -> float:
    segment = np.asarray(segment, dtype=np.float64)
    segment = segment - np.mean(segment)
    if np.std(segment) < 1e-8 or fs <= 0:
        return float("nan")
    segment = segment * np.hanning(len(segment))
    spectrum = np.abs(np.fft.rfft(segment, n=4096))
    freqs = np.fft.rfftfreq(4096, d=1.0 / fs)
    band = np.where((freqs >= 0.7) & (freqs <= 3.0))[0]
    if len(band) == 0:
        return float("nan")
    peak = int(band[int(np.argmax(spectrum[band]))])
    if 0 < peak < len(spectrum) - 1:
        ln_l, ln_c, ln_r = np.log(spectrum[peak - 1] + 1e-12), np.log(spectrum[peak] + 1e-12), np.log(spectrum[peak + 1] + 1e-12)
        denom = ln_l - 2.0 * ln_c + ln_r
        delta = 0.0 if abs(denom) < 1e-12 else float(np.clip(0.5 * (ln_l - ln_r) / denom, -0.5, 0.5))
    else:
        delta = 0.0
    return float((freqs[peak] + delta * (fs / 4096)) * 60.0)


def source_ppg_bpm(src: Source) -> float:
    """Median heart rate from the contact PPG waveform, not the oximeter display column."""
    times, ppg, _shown = contact_arrays(src)
    times = np.asarray(times, dtype=np.float64).copy()
    ppg = np.asarray(ppg, dtype=np.float64)
    for index in range(1, len(times)):
        if times[index] <= times[index - 1]:
            times[index] = times[index - 1] + 1e-4
    if len(ppg) < 8 or times[-1] <= times[0]:
        return float("nan")
    dt = float(np.median(np.diff(times)))
    if dt <= 0:
        return float("nan")
    grid = np.arange(times[0], times[-1], dt)
    wave = np.interp(grid, times, ppg)
    win = max(16, int(round(10.0 / dt)))
    hop = max(8, win // 2)
    peaks = [_peak_bpm(wave[start:start + win], 1.0 / dt) for start in range(0, max(1, len(wave) - win + 1), hop)]
    peaks = [peak for peak in peaks if np.isfinite(peak)]
    return float(np.median(peaks)) if peaks else float("nan")


def bpm_index(sources: list[Source]) -> dict[str, float]:
    return {src.key: source_ppg_bpm(src) for src in sources}


def pair_bystanders(target: Source, pool: list[Source], bpms: dict[str, float], n: int) -> list[Source]:
    """Pick n other clips whose contact PPG is >= 15 BPM from the target and >= 10 BPM from each other."""
    target_bpm = bpms[target.key]
    eligible = [src for src in pool
                if src.key != target.key and np.isfinite(bpms.get(src.key, np.nan))
                and abs(bpms[src.key] - target_bpm) >= C3S_PARAMS["min_hr_gap_bpm"]]
    order = _stable_rng(target.key).permutation(len(eligible))
    chosen: list[Source] = []
    gap = C3G_PARAMS["min_bystander_gap_bpm"]
    for index in order:
        src = eligible[int(index)]
        if all(abs(bpms[src.key] - bpms[other.key]) >= gap for other in chosen):
            chosen.append(src)
        if len(chosen) == n:
            return chosen
    raise RuntimeError(f"no {n} bystanders >= {C3S_PARAMS['min_hr_gap_bpm']} BPM from {target.key}")


def _flag(label: str) -> bool:
    return int(hashlib.sha256(label.encode()).hexdigest(), 16) % 2 == 0


def face_square(pts: np.ndarray, pad: float = 0.55) -> tuple[float, float, float, float]:
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    side = max(float(x1 - x0), float(y1 - y0)) * (1.0 + pad)
    cx, cy = float(x0 + x1) / 2.0, float(y0 + y1) / 2.0
    return cx - side / 2.0, cy - side / 2.0, side, side


def rect_intersection(a: tuple, b: tuple) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    return float(ix * iy)


def crop_resize(frame: np.ndarray, box: tuple, out_w: int, out_h: int) -> np.ndarray:
    h, w = frame.shape[:2]
    x, y, bw, bh = box
    pad = int(max(bw, bh))
    padded = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    x0, y0 = int(round(x)) + pad, int(round(y)) + pad
    crop = padded[y0:y0 + max(1, int(round(bh))), x0:x0 + max(1, int(round(bw)))]
    if crop.size == 0:
        crop = np.zeros((8, 8, 3), np.uint8)
    return cv2.resize(crop, (max(1, out_w), max(1, out_h)), interpolation=cv2.INTER_AREA)


def _seam(canvas: np.ndarray, cut: int, width: int = 16) -> None:
    h, w = canvas.shape[:2]
    x0, x1 = max(0, cut - width), min(w, cut + width)
    if x1 <= x0:
        return
    band = canvas[:, x0:x1].astype(np.float32)
    ramp = np.linspace(0.0, 1.0, x1 - x0, dtype=np.float32)[None, :, None]
    # Average toward a vertical blur so the join is not a hard edge.
    flat = cv2.GaussianBlur(band, (0, 0), 3)
    canvas[:, x0:x1] = np.clip(band * (1 - 0.65 * (1 - np.abs(ramp * 2 - 1))) + flat * 0.35, 0, 255).astype(np.uint8)


def compose_side(target: np.ndarray, t_pts: np.ndarray, bystander: np.ndarray, b_pts: np.ndarray,
                 target_left: bool, larger: bool) -> tuple[np.ndarray, tuple, tuple]:
    h, w = target.shape[:2]
    canvas = np.full((h, w, 3), 24, np.uint8)
    half = w // 2
    scale = C3S_PARAMS["bystander_scale_when_larger"] if larger else 1.0
    tw, bw = int(round(half * 0.70)), int(round(half * 0.70 * scale))
    th, bh = int(round(h * 0.78)), int(round(h * 0.78 * scale))
    t_img = crop_resize(target, face_square(t_pts), tw, th)
    b_img = crop_resize(bystander, face_square(b_pts), bw, bh)
    t_x = (half - tw) // 2 if target_left else half + (half - tw) // 2
    b_x = half + (half - bw) // 2 if target_left else (half - bw) // 2
    t_box = (t_x, (h - th) // 2, tw, th)
    b_box = (b_x, (h - bh) // 2, bw, bh)
    for img, box in ((t_img, t_box), (b_img, b_box)):
        x, y, dw, dh = box
        canvas[y:y + dh, x:x + dw] = img
    _seam(canvas, half, C3S_PARAMS["seam_px"])
    return canvas, t_box, b_box


def moving_box(t: float, w: int, h: int, target: tuple) -> tuple | None:
    """Largest bystander crop that stays >= 15 px off the target face, or None while absent."""
    if t < 4 or 26 <= t < 28:
        return None
    tx, ty, tw, th = target
    gap = C3M_PARAMS["gap_px"]
    size = int(round(w * C3M_PARAMS["crop_width_frac"]))
    floor = int(round(w * C3M_PARAMS["min_crop_frac"]))
    home = None
    while size >= floor and home is None:
        candidates = (
            (int(tx + tw + gap), int(ty)),
            (int(tx - gap - size), int(ty)),
            (int(tx), int(ty - gap - size)),
            (int(tx), int(ty + th + gap)),
        )
        for x, y in candidates:
            if 0 <= x and x + size <= w and 0 <= y and y + size <= h and rect_intersection((x, y, size, size), target) == 0:
                home = (x, y, size, size)
                break
        if home is None:
            size -= 4
    if home is None:
        return None
    x, y, size, _ = home
    if t < 8:
        start = w if x >= w / 2 else -size
        x = int((1 - (t - 4) / 4) * start + ((t - 4) / 4) * x)
    elif t < 22:
        x = int(x + 8 * np.sin((t - 8) * 0.9))
    elif t < 26:
        end = w if x >= w / 2 else -size
        x = int((1 - (t - 22) / 4) * x + ((t - 22) / 4) * end)
    else:
        start = -size if x < w / 2 else w
        p = min(1.0, (t - 28) / 4)
        x = int((1 - p) * start + p * x)
    y = int(np.clip(y, 0, max(0, h - size)))
    box = (int(x), y, size, size)
    if rect_intersection(box, target) > 0:
        box = home
    return box


def layout_three(w: int, h: int) -> tuple[tuple, tuple, tuple]:
    tw, th = int(w * 0.40), int(h * 0.52)
    bw, bh = int(w * 0.28), int(h * 0.36)
    target = ((w - tw) // 2, h - th - 8, tw, th)
    left = (12, 12, bw, bh)
    right = (w - bw - 12, 12, bw, bh)
    return target, left, right


def compose_three(target, t_pts, b1, p1, b2, p2):
    h, w = target.shape[:2]
    canvas = cv2.GaussianBlur(target, (0, 0), 18)
    boxes = layout_three(w, h)
    frames = (target, b1, b2)
    points = (t_pts, p1, p2)
    for frame, pts, box in zip(frames, points, boxes):
        if pts is None:
            continue
        x, y, dw, dh = box
        canvas[y:y + dh, x:x + dw] = crop_resize(frame, face_square(pts), dw, dh)
    return canvas, boxes


class FaceStream:
    """One landmarker per clip. read_once stops at EOF; read_loop restarts the file."""

    def __init__(self, src: Source):
        self.src = src
        self.cap = cv2.VideoCapture(str(src.video))
        self.lm = make_landmarker()
        self.n = 0
        self.loops = 0
        self.missing = 0
        self.last = None

    def _grab(self, loop: bool):
        ok, frame = self.cap.read()
        if not ok:
            if not loop:
                return None
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.loops += 1
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError(f"cannot read {self.src.video}")
        faces = detect(self.lm, frame, self.n * 33 + 1)
        pts = faces[0] if faces else self.last
        if faces:
            self.last = faces[0]
        else:
            self.missing += 1
        self.n += 1
        return frame, pts

    def read_once(self):
        return self._grab(False)

    def read_loop(self):
        return self._grab(True)

    def close(self):
        self.cap.release()
        self.lm.close()


def _sample_contact(series: tuple, t: float) -> tuple[float, float]:
    times, ppg, shown = series
    span = float(times[-1] - times[0])
    if span <= 0:
        return float(ppg[0]), float(shown[0])
    local = (t - float(times[0])) % span + float(times[0])
    return float(np.interp(local, times, ppg)), float(np.interp(local, times, shown))


def _blank_track() -> dict:
    return {"b1_x": "", "b1_y": "", "b1_w": "", "b1_h": "", "b1_present": 0,
            "b2_x": "", "b2_y": "", "b2_w": "", "b2_h": "", "b2_present": 0}


def _put_box(row: dict, prefix: str, box: tuple | None) -> None:
    if box is None:
        return
    row[f"{prefix}_x"], row[f"{prefix}_y"], row[f"{prefix}_w"], row[f"{prefix}_h"] = [int(v) for v in box]
    # Target uses target_valid. Bystanders use b1_present and b2_present.
    if prefix == "target":
        row["target_valid"] = 1
    else:
        row[f"{prefix}_present"] = 1


def _write_tracks(path: Path, rows: list[dict]) -> None:
    fields = ["frame_index", "video_time_s", "target_x", "target_y", "target_w", "target_h", "target_valid",
              "b1_x", "b1_y", "b1_w", "b1_h", "b1_present", "b2_x", "b2_y", "b2_w", "b2_h", "b2_present"]
    with path.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)


def _write_bystander_ref(path: Path, rows: list[dict]) -> None:
    fields = ["video_time_s", "b1_subject", "b1_ppg", "b1_displayed_hr", "b2_subject", "b2_ppg", "b2_displayed_hr"]
    with path.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)


def run_pass_m(src: Source) -> None:
    if (src.dataset, src.subject) not in MULTIFACE_SUBJECTS:
        log(f"pass M skip {src.key}: outside the 16-subject multi-face set")
        return
    if is_private(src):
        log(f"pass M skip {src.key}: privacy")
        return
    todo = [k for k in PASS_M if (_KIND_FILTER is None or k in _KIND_FILTER) and not is_done(k, src)]
    if not todo:
        log(f"pass M skip {src.key}: all done")
        return
    pool = safe_sources()
    bpms = bpm_index(pool)
    if not np.isfinite(bpms.get(src.key, np.nan)):
        record_failure(f"pass_m/{src.key}", RuntimeError("target contact PPG heart rate is not finite"))
        return
    try:
        bystanders = pair_bystanders(src, pool, bpms, 2 if "C3G" in todo else 1)
    except Exception as e:
        record_failure(f"pass_m/{src.key}", e)
        return
    ctx = source_ctx(src)
    log(f"pass M {src.key}: {todo} bystanders {[b.key for b in bystanders]}")
    encs = {}
    for kind in todo:
        try:
            encs[kind] = open_job(kind, ctx)
        except Exception as e:
            record_failure(f"{JOBS[kind].folder}/{src.key}", e)
    if not encs:
        return
    target = FaceStream(src)
    streams = [FaceStream(b) for b in bystanders]
    series = [contact_arrays(b) for b in bystanders]
    tracks = {kind: [] for kind in encs}
    refs = []
    overlap = {kind: 0.0 for kind in encs}
    init_box = None
    i = 0
    try:
        while True:
            got = target.read_once()
            if got is None:
                break
            frame, t_pts = got
            grabbed = [stream.read_loop() for stream in streams]
            t = i / ctx.fps
            ref = {"video_time_s": f"{t:.6f}", "b1_subject": bystanders[0].key, "b2_subject": "",
                   "b2_ppg": "", "b2_displayed_hr": ""}
            ppg, shown = _sample_contact(series[0], t)
            ref["b1_ppg"], ref["b1_displayed_hr"] = f"{ppg:.6f}", f"{shown:.6f}"
            if len(bystanders) > 1:
                ppg2, shown2 = _sample_contact(series[1], t)
                ref.update(b2_subject=bystanders[1].key, b2_ppg=f"{ppg2:.6f}", b2_displayed_hr=f"{shown2:.6f}")
            refs.append(ref)
            target_box = face_square(t_pts) if t_pts is not None else None
            if init_box is None and target_box is not None:
                init_box = target_box
            if "C3S" in encs and t_pts is not None and grabbed[0][1] is not None:
                image, tb, bb = compose_side(frame, t_pts, grabbed[0][0], grabbed[0][1],
                                              _flag(f"side:{src.key}"), _flag(f"scale:{src.key}"))
                encs["C3S"].write(image)
                row = _blank_track()
                row.update(frame_index=i, video_time_s=f"{t:.6f}", target_valid=1)
                _put_box(row, "target", tb)
                _put_box(row, "b1", bb)
                overlap["C3S"] = max(overlap["C3S"], rect_intersection(tb, bb))
                tracks["C3S"].append(row)
            elif "C3S" in encs:
                encs["C3S"].write(frame)
                row = _blank_track()
                row.update(frame_index=i, video_time_s=f"{t:.6f}", target_valid=0)
                tracks["C3S"].append(row)
            if "C3M" in encs:
                out = frame.copy()
                row = _blank_track()
                row.update(frame_index=i, video_time_s=f"{t:.6f}", target_valid=int(target_box is not None))
                if target_box is not None:
                    _put_box(row, "target", tuple(int(round(v)) for v in target_box))
                    placed = moving_box(t, ctx.w, ctx.h, target_box)
                    if placed is not None and grabbed[0][1] is not None:
                        crop = crop_resize(grabbed[0][0], face_square(grabbed[0][1]), placed[2], placed[3])
                        alpha = np.zeros((placed[3], placed[2]), np.float32)
                        cv2.ellipse(alpha, (placed[2] // 2, placed[3] // 2),
                                    (int(placed[2] * 0.42), int(placed[3] * 0.46)), 0, 0, 360, 1.0, -1)
                        alpha = cv2.GaussianBlur(alpha, (0, 0), 6)[..., None]
                        visible = (max(0, placed[0]), max(0, placed[1]),
                                   min(ctx.w, placed[0] + placed[2]) - max(0, placed[0]),
                                   min(ctx.h, placed[1] + placed[3]) - max(0, placed[1]))
                        if visible[2] > 0 and visible[3] > 0 and 0 <= placed[0] and placed[0] + placed[2] <= ctx.w and 0 <= placed[1]:
                            out = paste(out, crop, alpha, placed[0], placed[1])
                            _put_box(row, "b1", placed)
                            overlap["C3M"] = max(overlap["C3M"], rect_intersection(placed, target_box))
                encs["C3M"].write(out)
                tracks["C3M"].append(row)
            if "C3G" in encs:
                image, boxes = compose_three(frame, t_pts, grabbed[0][0], grabbed[0][1],
                                              grabbed[1][0], grabbed[1][1])
                encs["C3G"].write(image)
                row = _blank_track()
                row.update(frame_index=i, video_time_s=f"{t:.6f}", target_valid=int(t_pts is not None))
                _put_box(row, "target", boxes[0] if t_pts is not None else None)
                _put_box(row, "b1", boxes[1] if grabbed[0][1] is not None else None)
                _put_box(row, "b2", boxes[2] if grabbed[1][1] is not None else None)
                if t_pts is not None:
                    overlap["C3G"] = max(overlap["C3G"], rect_intersection(boxes[0], boxes[1]),
                                         rect_intersection(boxes[0], boxes[2]))
                tracks["C3G"].append(row)
            i += 1
    finally:
        target.close()
        for stream in streams:
            stream.close()
    if i == 0:
        for enc in encs.values():
            enc.proc.kill()
        record_failure(f"pass_m/{src.key}", RuntimeError("no frames read"))
        return
    separations = [abs(bpms[src.key] - bpms[b.key]) for b in bystanders]
    people = [{"id": b.key, "ref_bpm": round(bpms[b.key], 3)} for b in bystanders]
    init = {
        "designation_rule": "frame 0 target is the source subject named here, not the largest face",
        "target_subject": src.key,
        "target_ref_bpm": round(bpms[src.key], 3),
        "target_bbox_xywh": [int(round(v)) for v in init_box] if init_box is not None else None,
        "bystanders": people,
    }
    extras = {}
    for kind in encs:
        folder = out_dir(JOBS[kind], src)
        tracks_path, init_path, ref_path = folder / "tracks.csv", folder / "target_init.json", folder / "bystander_reference.csv"
        _write_tracks(tracks_path, tracks[kind])
        init_path.write_text(json.dumps(init, indent=2) + "\n")
        _write_bystander_ref(ref_path, refs)
        extras[kind] = {
            "label": C3_LABEL,
            "bystanders": people,
            "target_ref_bpm": round(bpms[src.key], 3),
            "hr_separation_bpm": round(min(separations), 3),
            "max_target_overlap": round(overlap[kind], 3),
            "tracks_csv": str(tracks_path),
            "target_init": str(init_path),
            "bystander_reference_csv": str(ref_path),
            "note": "Target ground truth is copied unchanged. Bystander PPG is the other subject's contact waveform, looped in time.",
        }
    finalize_all(encs, ctx, i, {kind: len(tracks[kind]) for kind in encs}, extras)


# ------------------------------------------------------------------ driver

def safe(fn, src: Source) -> None:
    try:
        fn(src)
    except Exception as e:
        record_failure(f"{fn.__name__}/{src.key}", e)


def preflight() -> None:
    if not UBFC.is_dir():
        sys.exit(f"drive path missing: {UBFC}")
    free_gb = shutil.disk_usage(UBFC).free / 1e9
    log(f"free space {free_gb:.1f} GB")
    if free_gb < MIN_FREE_GB:
        sys.exit(f"only {free_gb:.1f} GB free (< {MIN_FREE_GB} GB); stopping")
    LOGS.mkdir(parents=True, exist_ok=True)


def run(only: list[str] | None, passes: str, workers: int, kinds: list[str] | None = None) -> None:
    preflight()
    _set_kind_filter(kinds)
    sources = all_sources()
    if only:
        sources = [s for s in sources if s.key in only]
    log(f"{len(sources)} sources; passes {passes}; workers {workers}")
    for name, fn in (("A", run_pass_a), ("L", run_pass_l), ("B", run_pass_b), ("M", run_pass_m)):
        if name not in passes:
            continue
        if name in ("B", "M") and not MODEL.is_file():
            sys.exit(f"model missing: {MODEL}")
        log(f"=== pass {name} ===")
        with ProcessPoolExecutor(max_workers=workers, initializer=_set_kind_filter, initargs=(kinds,)) as ex:
            list(ex.map(safe, [fn] * len(sources), sources))


def _gop_encode_check() -> None:
    """250 synthetic frames at 10 fps must stay <= 500 kbps with keyframes ~10 s apart."""
    d = Path(tempfile.mkdtemp())
    enc = Encoder(d / "v.mp4", 16, 16, "10/1", LOWFPS_ENC, None, d / "ffmpeg.log")
    for i in range(250):
        enc.write(np.full((16, 16, 3), i % 255, np.uint8))
    enc.close()
    if enc.error:
        raise AssertionError(f"low-fps encode failed: {enc.error}; see {d / 'ffmpeg.log'}")
    pr = ffprobe(d / "v.mp4")
    assert abs(frac_float(pr["avg_frame_rate"]) - 10) < 0.05, pr["avg_frame_rate"]
    assert 0 < pr["bit_rate"] <= 500_000, pr["bit_rate"]
    gaps = keyframe_gaps(d / "v.mp4")
    assert gaps and all(8.0 <= gap <= 12.0 for gap in gaps), gaps


def _multiface_selftest(frame, pts):
    assert is_private(Source("DATASET_2", "subject27")) and is_private(Source("DATASET_2", "subject21"))
    assert not is_private(Source("DATASET_2", "subject3"))
    pool = [Source("DATASET_2", f"s{i}") for i in range(6)]
    bpms = {src.key: 60.0 + 20.0 * i for i, src in enumerate(pool)}
    paired = pair_bystanders(pool[0], pool, bpms, 2)
    assert all(abs(bpms[src.key] - 60.0) >= 15 for src in paired)
    assert abs(bpms[paired[0].key] - bpms[paired[1].key]) >= 10
    wave = np.sin(2 * np.pi * 1.2 * np.arange(0, 10, 1 / 30.0))
    assert abs(_peak_bpm(wave, 30.0) - 72) < 2
    side, tbox, bbox = compose_side(frame, pts, frame, pts, True, True)
    assert 1.05 <= bbox[2] / tbox[2] <= 1.15
    assert rect_intersection(tbox, bbox) == 0
    parked = (200, 180, 180, 200)
    assert moving_box(1.0, 640, 480, parked) is None
    near = moving_box(10.0, 640, 480, parked)
    assert near is not None and rect_intersection(near, parked) == 0
    three, _boxes = compose_three(frame, pts, frame, pts, frame, pts)
    checker = make_landmarker(num_faces=3, video=False)
    try:
        assert len(detect(checker, side, None)) >= 2
        assert len(detect(checker, three, None)) >= 3
    finally:
        checker.close()


def selftest() -> None:
    frame = np.full((480, 640, 3), 160, np.uint8)
    ll = lowlight(frame, c1_rngs())
    assert abs(ll.mean() / frame.mean() - 0.18) < 0.02, ll.mean()
    assert ll.std() > 5, "low light should be noisy"
    assert np.array_equal(ll, lowlight(frame, c1_rngs())), "low light must be reproducible from seed 0"
    k1, k2 = low_fps_kept(1800, 29.55), low_fps_kept(1800, 29.55)
    assert k1 == k2 and all(k % 3 == 0 for k in k1)
    drops_per_s = (600 - len(k1)) / (1800 / 29.55)
    assert 1.8 < drops_per_s < 2.2, drops_per_s
    assert low_resolution(frame).shape == frame.shape
    assert low_resolution_native(frame).shape == (240, 320, 3)
    assert stride_indices(10) == [0, 3, 6, 9]
    assert avg_centers(10) == [1, 4, 7]
    assert avg_centers(10)[0] / 30.0 == (0 + 1) / 30.0
    assert LOWFPS_ENC[LOWFPS_ENC.index("-g") + 1] == str(GOP_FRAMES)
    _gop_encode_check()
    pts = np.zeros((478, 2), np.float32)
    pts[MALAR_A, 0], pts[MALAR_B, 0], pts[NOSE_TIP, 0] = 100, 300, 200
    assert viewer_left_malar(pts) == (MALAR_A, True)
    pts[MALAR_A, 0], pts[MALAR_B, 0] = 300, 100
    assert viewer_left_malar(pts) == (MALAR_B, True)
    expr = select_expr(k1, 1800)
    assert expr.startswith("select=not(mod(n\\,3))")
    assert balanced_sum(list("abcd")) == "((a+b)+(c+d))"
    # real face: mask covers mouth, not eyes
    cap = cv2.VideoCapture(str(UBFC / "DATASET_2/subject3/vid.avi"))
    for _ in range(31):
        ok, f = cap.read()
    cap.release()
    faces = detect(make_landmarker(video=False), f, None)
    assert faces and mask_checks(faces[0], poly(faces[0], MASK_POLY)), "mask geometry check failed"
    _multiface_selftest(f, faces[0])
    print("selftest OK", {"lowlight_mean": round(float(ll.mean()), 2), "kept": len(k1),
                          "drops_per_s": round(drops_per_s, 2)})


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--only", nargs="*")
    r.add_argument("--passes", default="AB")
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--kinds", nargs="*")
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    else:
        run(a.only, a.passes, a.workers, a.kinds)


if __name__ == "__main__":
    main()
