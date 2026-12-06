"""Checks every Round-1 package in this submission (no data or drive needed).

For each folder holding a process_round1.py:
  * the .mat name follows the document's RoundX_Condition_Constraint rule;
  * the official files exist: .mat, process_round1.py, target_video.mp4, reference_signal.csv,
    processed_output.csv;
  * the .mat holds the six required variables;
  * the .mat's facial_video.sha256 is the hash of target_video.mp4 (video and signals belong together);
  * the metrics in the .mat recompute from processed_output.csv;
  * every copy of process_round1.py is the same script apart from its CONFIG block.

    python supporting_code/tests/test_packages.py
"""

import csv
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]  # the submission folder
CONFIG_BLOCK = re.compile(r"# @@CONFIG-START.*?# @@CONFIG-END", re.S)
NAME = re.compile(r"^Round1_[A-Za-z]+_(None|C[1-7])\.mat$")
VARIABLES = ("facial_video", "roi_data", "reference_signal", "processed_signal", "metrics", "params")
FILES = ("process_round1.py", "target_video.mp4", "reference_signal.csv", "processed_output.csv")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def field(struct, name: str):
    value = struct[name][0, 0] if struct.dtype.names and name in struct.dtype.names else None
    return value.squeeze() if value is not None else None


def check(folder: Path) -> str:
    mats = sorted(folder.glob("Round1_*.mat"))
    assert len(mats) == 1, f"{folder}: expected one Round1_*.mat, found {[m.name for m in mats]}"
    mat_path = mats[0]
    assert NAME.match(mat_path.name), f"{mat_path.name} breaks RoundX_Condition_Constraint"
    for name in FILES:
        assert (folder / name).is_file(), f"{folder}: missing {name}"
    mat = loadmat(mat_path)
    for var in VARIABLES:
        assert var in mat, f"{mat_path.name}: missing variable {var}"
    video = mat["facial_video"]
    assert str(field(video, "sha256")) == sha256(folder / "target_video.mp4"), f"{folder}: video hash mismatch"

    with (folder / "processed_output.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    est = np.array([float(r["hr_bpm"]) for r in rows])
    ref = np.array([float(r["ref_hr_bpm"]) for r in rows])
    ok = np.isfinite(est) & np.isfinite(ref)
    mae = float(np.mean(np.abs(est[ok] - ref[ok])))
    stored = float(field(mat["metrics"], "mae"))
    assert abs(mae - stored) < 1e-9, f"{folder}: MAE {mae} in CSV vs {stored} in .mat"
    return f"{folder.relative_to(ROOT)}: {mat_path.name}, MAE {mae:.3f} BPM over {int(ok.sum())} windows"


def main() -> None:
    folders = sorted(p.parent for p in ROOT.glob("Round1_*/**/process_round1.py"))
    assert folders, "no packages found"
    bodies = {CONFIG_BLOCK.sub("", (f / "process_round1.py").read_text()) for f in folders}
    assert len(bodies) == 1, "process_round1.py copies differ outside their CONFIG block"
    for folder in folders:
        print("ok", check(folder))
    print(f"test_packages ok ({len(folders)} packages)")


if __name__ == "__main__":
    sys.exit(main())
