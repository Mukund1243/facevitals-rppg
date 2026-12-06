"""Convert each PURE session (PNG frames + CMS50E JSON) to UBFC-Dataset-2 layout, losslessly, so the
existing UBFC constraint generators (build_constraints.py, generate_c7_masked.py) and the feature
extractor run on PURE unchanged.

  <PURE>/AS_UBFC/PURE/<NN-MM>/vid.avi           FFV1 (lossless), frames in timestamp order, 30 fps nominal
  <PURE>/AS_UBFC/PURE/<NN-MM>/ground_truth.txt  UBFC-D2 rows: PPG, pulse rate, time (s) of EVERY frame
  <PURE>/AS_UBFC/PURE/<NN-MM>/sidecar.json      source hashes, frame count, lossless check

Row 3 holds the real PURE frame times (PURE drops frames), and datasets.frame_times reads it, so no
frame is placed on a nominal 30 fps clock. The 60 Hz PPG is linearly interpolated onto those frame
times, exactly what UBFC-D2's own ground truth is (one PPG sample per frame).

Encodes on the local SSD, then one sequential copy to the drive (exFAT stalls on mixed read/write).
Run: caffeinate -i .venv/bin/python scripts/pure_to_ubfc_layout.py [--only 01-01 02-03]
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import datasets, paths  # noqa: E402

FPS = "30"  # PURE camera rate; the true per-frame clock is in ground_truth.txt row 3
FFV1 = ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0", "-g", "1"]
OUT = paths.PURE_AS_UBFC / "PURE"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def nb_frames(video: Path) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                          "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(video)],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip().strip(","))


def encode(files: list[Path], target: Path) -> None:
    """Pipe the PNGs in timestamp order (names differ in length, so never rely on a glob sort)."""
    first = cv2.imread(str(files[0]))
    h, w = first.shape[:2]
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-framerate", FPS, "-i", "-", *FFV1, "-an", str(target)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for path in files:
            frame = cv2.imread(str(path))
            if frame is None or frame.shape[:2] != (h, w):
                raise RuntimeError(f"unreadable or resized frame {path}")
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {target}")


def lossless_check(video: Path, files: list[Path]) -> None:
    """Decoded first, middle and last frames must equal the PNGs bit for bit."""
    cap = cv2.VideoCapture(str(video))
    wanted = {0, len(files) // 2, len(files) - 1}
    i = 0
    try:
        while wanted:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"{video}: decode stopped at frame {i}")
            if i in wanted:
                if not np.array_equal(frame, cv2.imread(str(files[i]))):
                    raise RuntimeError(f"{video}: frame {i} differs from {files[i].name}")
                wanted.discard(i)
            i += 1
    finally:
        cap.release()


def ground_truth(clip: datasets.PureClip, frame_ns: np.ndarray) -> np.ndarray:
    t_contact, ppg, hr = datasets.load_contact(clip)  # contact clock, s from the first frame
    order = np.argsort(t_contact, kind="stable")
    t_contact, ppg, hr = t_contact[order], ppg[order], hr[order]
    t_frames = (frame_ns - frame_ns[0]) / 1e9
    return np.vstack([np.interp(t_frames, t_contact, ppg), np.interp(t_frames, t_contact, hr), t_frames])


def convert(clip: datasets.PureClip, stage: Path) -> str:
    out = OUT / clip.session
    sidecar = out / "sidecar.json"
    files, frame_ns = datasets._pure_frame_ns(clip.video)
    if not files:
        raise RuntimeError(f"no PNG frames in {clip.video}")
    if sidecar.is_file() and (out / "vid.avi").is_file():
        meta = json.loads(sidecar.read_text())
        if meta.get("frames") == len(files) and meta.get("video_sha256") == sha256(out / "vid.avi"):
            return "skip"
    tmp = stage / f"{clip.session}.avi"
    encode(files, tmp)
    if nb_frames(tmp) != len(files):
        raise RuntimeError(f"{clip.session}: encoded {nb_frames(tmp)} frames, expected {len(files)}")
    lossless_check(tmp, files)
    if shutil.disk_usage(paths.PURE_AS_UBFC.parent).free < tmp.stat().st_size + 5e9:  # ponytail: fixed 5 GB headroom
        raise RuntimeError(f"{clip.session}: not enough free space on the drive")
    out.mkdir(parents=True, exist_ok=True)
    # The video lands under its final name only once complete, and the ground truth only after it, so an
    # interrupted copy never leaves a vid.avi + ground_truth.txt pair that the generators would pick up.
    video_sha = sha256(tmp)
    part = out / "vid.avi.part"
    shutil.copyfile(tmp, part)
    if sha256(part) != video_sha:
        part.unlink()
        raise RuntimeError(f"{clip.session}: copy to drive changed the video")
    os.replace(part, out / "vid.avi")
    np.savetxt(out / "ground_truth.txt", ground_truth(clip, frame_ns), fmt="%.7e", delimiter="  ")
    tmp.unlink()
    meta = {"source": f"PURE {clip.session}", "frames": len(files), "fps_nominal": int(FPS),
            "duration_s": float((frame_ns[-1] - frame_ns[0]) / 1e9),
            "first_frame_ns": int(frame_ns[0]), "last_frame_ns": int(frame_ns[-1]),
            "source_json_sha256": sha256(clip.gt), "video_sha256": video_sha,
            "ground_truth_sha256": sha256(out / "ground_truth.txt"), "codec": FFV1,
            "lossless_check": "frames 0, n/2, n-1 decode bit-identical to the PNGs",
            "ground_truth_note": "rows: PPG and pulse rate linearly interpolated from the 60 Hz CMS50E "
                                 "onto each frame time; row 3 = real frame time (s) from the first frame"}
    sidecar.write_text(json.dumps(meta, indent=1))
    return "done"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", help="sessions such as 01-01")
    args = parser.parse_args()
    clips = [c for c in datasets.pure_clips() if not args.only or c.session in args.only]
    failed = []
    with tempfile.TemporaryDirectory(prefix="pure_stage_") as stage:
        for k, clip in enumerate(clips, 1):
            try:
                status = convert(clip, Path(stage))
                print(f"[{k}/{len(clips)}] {clip.session}: {status}", flush=True)
            except Exception as error:  # one bad session must not stop the batch; reported at the end
                failed.append(clip.session)
                print(f"[{k}/{len(clips)}] {clip.session}: FAILED {error!r}", flush=True)
    print(f"finished: {len(clips) - len(failed)} ok, failed {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
