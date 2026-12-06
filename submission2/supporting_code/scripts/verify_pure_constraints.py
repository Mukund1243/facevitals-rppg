"""Check every constrained-PURE clip before features are extracted (scripts/run_pure_constraints.sh step 5).

For each of the 7 constraint folders under <PURE>/AS_UBFC/CONSTRAINTS/<folder>/PURE/<NN-MM>/:
  * one clip per converted session (none missing, none extra);
  * video, sidecar.json and ground_truth.txt present;
  * the generator read the whole source (sidecar frames_in == source_frames_ffprobe), so a USB read stall
    cannot pass as a short clip;
  * the decoded frame count equals the sidecar's frames_out;
  * ground_truth.txt is byte-identical to the converted session's.
Exits non-zero on any failure.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import datasets, paths  # noqa: E402

FOLDERS = ("C4_low_resolution", "C4_compression", "C4_low_fps", "C5_lowfps_10_skip", "C5_lowfps_10_avg",
           "C4C5_lowres_lowfps", "C7_masked")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decoded_frames(video: Path) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                          "stream=nb_read_frames", "-of", "csv=p=0", str(video)],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip().strip(","))


def check_clip(clip: datasets.PureLayoutClip, source_gt_sha: str) -> str | None:
    sidecar = clip.folder / "sidecar.json"
    if not sidecar.is_file():
        return "no sidecar.json"
    meta = json.loads(sidecar.read_text())
    if meta.get("frames_in") != meta.get("source_frames_ffprobe"):
        return f"read {meta.get('frames_in')} of {meta.get('source_frames_ffprobe')} source frames"
    n = decoded_frames(clip.video)
    if n != meta.get("frames_out"):
        return f"decodes {n} frames, sidecar says {meta.get('frames_out')}"
    if sha256(clip.gt) != source_gt_sha:
        return "ground_truth.txt differs from the converted session's"
    return None


def main() -> None:
    sessions = {c.name: c for c in datasets.pure_layout_clips(datasets.PURE_CONVERTED)}
    if not sessions:
        sys.exit(f"no converted sessions under {paths.PURE_AS_UBFC}")
    gt_sha = {name: sha256(c.gt) for name, c in sessions.items()}
    failures = []
    for folder in FOLDERS:
        clips = {c.name: c for c in datasets.pure_layout_clips(folder)}
        for name in sorted(set(sessions) - set(clips)):
            failures.append(f"{folder}/{name}: missing (no video + ground_truth.txt)")
        for name in sorted(set(clips) - set(sessions)):
            failures.append(f"{folder}/{name}: no converted source session")
        for name in sorted(set(clips) & set(sessions)):
            problem = check_clip(clips[name], gt_sha[name])
            if problem:
                failures.append(f"{folder}/{name}: {problem}")
        print(f"{folder}: {len(clips)} clips checked", flush=True)
    for line in failures:
        print("FAIL", line, flush=True)
    print(f"{len(sessions)} sessions x {len(FOLDERS)} folders: {len(failures)} failures", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
