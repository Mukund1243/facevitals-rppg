"""Manifests, C5/C6 notes, preview sheets, ffprobe table, README and official export.

Usage:
  .venv/bin/python constraint_report.py manifest before|after
  .venv/bin/python constraint_report.py notes
  .venv/bin/python constraint_report.py previews
  .venv/bin/python constraint_report.py readme      # probes every output first
  .venv/bin/python constraint_report.py export      # Round 1 low-bandwidth bundle
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from build_constraints import (C1_PARAMS, C2_DARK, C2_VIT, C3_BASE, C3G_PARAMS, C3M_PARAMS, C3S_PARAMS,
                               C45_PARAMS, C4C_PARAMS, C4F_PARAMS, C4R_PARAMS, C5A_PARAMS, C5S_PARAMS,
                               C7_PARAMS, FAILURES, GOP_FRAMES, HR_NOTE, LOGS, OUT, PRIVACY_NOTE,
                               PRIVACY_SUBJECTS, SUBSET, SYNTH_LABEL, UBFC, detect, ffprobe, keyframe_gaps,
                               log, make_landmarker, sha256)

PREVIEWS = OUT / "PREVIEWS"
PREVIEW_SUBJECTS = [("DATASET_2", "subject3", "subject3"), ("DATASET_1", "5-gt", "5-gt"),
                    ("DATASET_1", "after-exercise", "after-exercise")]
PANELS = [("original", None, None), ("C1_lowlight", "C1_lowlight", "vid.mp4"),
          ("C4_low_resolution", "C4_low_resolution", "vid.mp4"), ("C4_low_fps", "C4_low_fps", "vid.mp4"),
          ("C4_compression", "C4_compression", "vid.mp4"),
          ("C5_skip", "C5_lowfps_10_skip", "vid.mp4"), ("C5_avg", "C5_lowfps_10_avg", "vid.mp4"),
          ("C4C5", "C4C5_lowres_lowfps", "vid.mp4"), ("C7_mask", "C7_mask", "vid.mp4"),
          ("C2_dark", "C2_synthetic_melanin", "vid_dark.mp4"),
          ("C2_dark_vitiligo", "C2_synthetic_melanin", "vid_dark_vitiligo.mp4"),
          ("C3_two_face", "C3_two_face", "vid.mp4"),
          ("C3_side", "C3_side_by_side", "vid.mp4"),
          ("C3_moving", "C3_moving_bystander", "vid.mp4"),
          ("C3_three", "C3_three_face", "vid.mp4")]
LOWFPS_FOLDERS = {"C5_lowfps_10_skip", "C5_lowfps_10_avg", "C4C5_lowres_lowfps"}
MULTIFACE_FOLDERS = {"C3_side_by_side": 2, "C3_moving_bystander": 2, "C3_three_face": 3}
EXPORT_JOBS = [
    ("C5_lowfps_10_skip", "Round1_LowBandwidth_C5.mat", "C5"),
    ("C5_lowfps_10_avg", "Round1_LowBandwidth_C5.mat", "C5"),
    ("C4C5_lowres_lowfps", "Round1_LowBandwidth_C4C5.mat", "C4C5"),
]
MULTIFACE_EXPORT = [
    ("C3_side_by_side", "Round1_MultiPerson_C3.mat", "C3"),
    ("C3_moving_bystander", "Round1_MultiPerson_C3.mat", "C3"),
    ("C3_three_face", "Round1_MultiPerson_C3.mat", "C3"),
]
CAPTION_H = 34


# ------------------------------------------------------------------ manifest

def manifest(tag: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    path = LOGS / f"source_manifest_{tag}.txt"
    if tag == "before" and path.is_file():
        log(f"{path} exists; keeping original baseline")
        return
    rows = []
    for ds in ("DATASET_1", "DATASET_2"):
        for f in sorted((UBFC / ds).rglob("*")):
            if f.is_file():
                st = f.stat()
                rows.append(f"{f.relative_to(UBFC)}\t{st.st_size}\t{st.st_mtime_ns}\t{sha256(f)}")
                log(f"hashed {f.relative_to(UBFC)}")
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(rows) + "\n")
    tmp.replace(path)
    log(f"wrote {path} ({len(rows)} files)")


def manifest_diff() -> str:
    b, a = LOGS / "source_manifest_before.txt", LOGS / "source_manifest_after.txt"
    if not (b.is_file() and a.is_file()):
        return "manifest comparison not available (missing before or after manifest)"
    bl, al = b.read_text().splitlines(), a.read_text().splitlines()
    if bl == al:
        return f"IDENTICAL: {len(bl)} source files, same size, mtime and full SHA-256 before and after."
    return f"DIFFERENT: {len(set(bl) ^ set(al))} lines differ, see {b} and {a}"


# ------------------------------------------------------------------ notes

def notes() -> None:
    old = OUT / "C5_NOT_A_DATASET.txt"
    if old.is_file():
        old.unlink()
    (OUT / "C5_LOW_BANDWIDTH.txt").write_text(
        "C5 videos are a bandwidth simulation, not a claim that the pipeline already runs offline.\n"
        "Official spec 5: frame rate <= 10 fps and bitrate <= 500 kbps.\n"
        "Generated tiers (pass L): C5_lowfps_10_skip (stride-3), C5_lowfps_10_avg (3-frame mean),\n"
        "C4C5_lowres_lowfps (native 320x240 + stride-3). Each is H.264 at 400 kbps with a fixed\n"
        f"GOP of {GOP_FRAMES} frames (~0.1 Hz, below the 0.7 Hz heart-rate band).\n"
        "On-device inference is still required: do not treat uploading these files as satisfying\n"
        "the offline-mode rule. Ground truth is copied unchanged; use timestamps.csv for the clock.\n")
    (OUT / "C6_NOT_GENERATED.txt").write_text(
        "C6 (older adults, 60-70) was deliberately NOT generated.\n"
        "Ageing skin changes the optics of the pulse signal (thinner epidermis, altered dermal\n"
        "vasculature, wrinkles, pigmentation). Applying wrinkle or ageing filters to young UBFC faces\n"
        "would not reproduce that physiology, so it would be misleading to call it a 60-70 dataset.\n"
        "Valid C6 evaluation needs real recordings of older subjects with contact PPG.\n")
    log("wrote C5/C6 notes")


# ------------------------------------------------------------------ previews

def read_frames(path: Path, indices: list[int]) -> dict[int, np.ndarray]:
    want, got = set(indices), {}
    cap = cv2.VideoCapture(str(path))
    i = 0
    while len(got) < len(want):
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            got[i] = f
        i += 1
    cap.release()
    return got


def kept_index(ts_csv: Path, src_idx: int) -> tuple[int, int]:
    rows = list(csv.DictReader(open(ts_csv)))
    best = min(rows, key=lambda r: abs(int(r["src_frame_index"]) - src_idx))
    return int(best["out_index"]), int(best["src_frame_index"])


def caption_strip(text: str, w: int) -> np.ndarray:
    strip = np.full((CAPTION_H, w, 3), 255, np.uint8)
    cv2.putText(strip, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    return strip


def draw_track_boxes(img: np.ndarray, csv_path: Path, frame_index: int) -> np.ndarray:
    if not csv_path.is_file():
        return img
    wanted = None
    with csv_path.open() as handle:
        for row in csv.DictReader(handle):
            if int(row["frame_index"]) == frame_index:
                wanted = row
                break
    if wanted is None:
        return img
    out = img.copy()
    for prefix, color in (("target", (0, 220, 0)), ("b1", (0, 165, 255)), ("b2", (255, 180, 0))):
        if str(wanted.get(f"{prefix}_present", "0")) != "1" or wanted.get(f"{prefix}_x", "") == "":
            continue
        x, y, w, h = [int(float(wanted[f"{prefix}_{key}"])) for key in ("x", "y", "w", "h")]
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
    return out


def fps_text(p: dict, vfr: bool = False) -> str:
    f = float(Fraction(p["avg_frame_rate"]))
    return f"{p['width']}x{p['height']} @ {f:.1f} fps" + (" avg (VFR)" if vfr else "")


def preview_sheet(ds: str, subj: str, name: str) -> dict:
    src = UBFC / ds / subj / "vid.avi"
    sp = ffprobe(src)
    fps = float(Fraction(sp["r_frame_rate"]))
    targets = [("t~1s", int(round(fps))), ("mid", sp["nb_frames"] // 2)]
    rows, checks = [], {"two_face_counts": {}}
    two_face = make_landmarker(num_faces=2, video=False)
    cols = defaultdict(list)
    for label, folder, vname in PANELS:
        path = src if folder is None else OUT / folder / ds / subj / vname
        if not path.is_file():
            log(f"preview: missing {path}")
            continue
        pr = ffprobe(path)
        ts_csv = path.parent / "timestamps.csv"
        if folder is not None and ts_csv.is_file():
            pairs = [kept_index(ts_csv, t) for _, t in targets]
            frames = read_frames(path, [o for o, _ in pairs])
            imgs = [(frames.get(o), f"src frame {s}") for o, s in pairs]
        else:
            frames = read_frames(path, [t for _, t in targets])
            imgs = [(frames.get(t), f"frame {t}") for _, t in targets]
        for (tl, frame_i), (img, fl) in zip(targets, imgs):
            if img is None:
                continue
            if img.shape[1] != sp["width"] or img.shape[0] != sp["height"]:
                img = cv2.resize(img, (sp["width"], sp["height"]), interpolation=cv2.INTER_NEAREST)
            img = draw_track_boxes(img, path.parent / "tracks.csv", frame_i)
            if folder == "C3_two_face":
                checks["two_face_counts"][tl] = len(detect(two_face, img, None))
            cols[tl].append(np.vstack([
                img, caption_strip(f"{label} {fps_text(pr, folder == 'C4_low_fps')} | {tl}, {fl}", img.shape[1])]))
    two_face.close()
    for tl, _ in targets:
        rows.append(np.hstack(cols[tl]))
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    out = PREVIEWS / f"{name}_sheet.png"
    cv2.imwrite(str(out), np.vstack(rows))
    log(f"wrote {out}")
    return {"sheet": str(out), "panels": len(cols[targets[0][0]]), **checks}


def previews() -> None:
    results = {name: preview_sheet(ds, subj, name) for ds, subj, name in PREVIEW_SUBJECTS}
    (PREVIEWS / "preview_checks.json").write_text(json.dumps(results, indent=2))


# ------------------------------------------------------------------ probe + README

def probe_all() -> list[dict]:
    rows = []
    for mp4 in sorted(OUT.rglob("*.mp4")):
        if mp4.name.startswith("._") or ".tmp." in mp4.name:
            continue
        rel = mp4.relative_to(OUT)
        if "OFFICIAL_EXPORT" in rel.parts or len(rel.parts) < 3:
            continue
        p = ffprobe(mp4)
        side = mp4.parent / ("sidecar.json" if mp4.name == "vid.mp4" else mp4.name.replace("vid_", "sidecar_").replace(".mp4", ".json"))
        meta = json.loads(side.read_text()) if side.is_file() else {}
        fps = round(float(Fraction(p["avg_frame_rate"])), 3)
        fps_ok = bitrate_ok = gop_ok = ""
        gop_med = ""
        hr_ok = privacy_ok = ""
        if rel.parts[0] in MULTIFACE_FOLDERS:
            ids = [f"{rel.parts[1]}/{rel.parts[2]}"] + [item.get("id", "") for item in (meta.get("bystanders") or [])]
            privacy_ok = "no" if any(item.endswith("subject21") or item.endswith("subject27") for item in ids) else "yes"
            sep = meta.get("hr_separation_bpm")
            hr_ok = "yes" if isinstance(sep, (int, float)) and float(sep) >= 15 else "no"
        if rel.parts[0] in LOWFPS_FOLDERS:
            fps_ok = "yes" if fps <= 10.2 else "no"
            bitrate_ok = "yes" if 0 < p["bit_rate"] <= 500_000 else "no"
            gaps = keyframe_gaps(mp4)
            if not gaps:
                gop_ok = "n/a"
            else:
                gop_med = round(float(np.median(gaps)), 3)
                gop_ok = "yes" if 8.0 <= gop_med <= 12.0 else "no"
        rows.append({"constraint": rel.parts[0] + ("" if mp4.name == "vid.mp4" else "/" + mp4.stem.replace("vid_", "")),
                     "dataset": rel.parts[1], "subject": rel.parts[2], "file": str(rel),
                     "width": p["width"], "height": p["height"], "nb_frames": p["nb_frames"],
                     "frames_in": meta.get("frames_in"), "avg_frame_rate": p["avg_frame_rate"],
                     "fps": fps, "duration_s": round(p["duration"], 3),
                     "size_bytes": p["size_bytes"], "bit_rate_kbps": round(p["bit_rate"] / 1000, 1),
                     "has_sidecar": side.is_file(),
                     "face_missing_frames": meta.get("face_missing_frames"),
                     "mask_check_failed": meta.get("frames_mask_check_failed"),
                     "intruder": meta.get("intruder_id"),
                     "fps_ok": fps_ok, "bitrate_ok": bitrate_ok, "gop_ok": gop_ok, "gop_gap_s_median": gop_med,
                     "hr_ok": hr_ok, "privacy_ok": privacy_ok})
    with open(LOGS / "ffprobe_all.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    return rows


TRANSFORMS = {
    "C1_lowlight": f"float 0-1: x*{C1_PARAMS['gain']} -> clip(poisson(x*{C1_PARAMS['poisson_scale']})/{C1_PARAMS['poisson_scale']},0,1) -> + N(0,{C1_PARAMS['gaussian_sigma']}) -> clip -> uint8; numpy default_rng(0) per clip",
    "C4_low_resolution": "cv2.resize to 320x240 INTER_AREA, back to 640x480 INTER_LINEAR",
    "C4_low_fps": "keep every 3rd frame, then drop 1 random kept candidate per 0.5 s window (default_rng(0)); VFR MP4 with original PTS; timestamps.csv",
    "C4_compression": f"libx264 {C4C_PARAMS['bitrate_kbps']} kbps (maxrate {C4C_PARAMS['maxrate_kbps']}k, bufsize {C4C_PARAMS['bufsize_kbps']}k), preset veryfast, yuv420p",
    "C5_lowfps_10_skip": f"stride {C5S_PARAMS['keep_every']} CFR at fps/3, libx264 {C5S_PARAMS['bitrate_kbps']} kbps, GOP {C5S_PARAMS['gop_frames']}; timestamps.csv at source-frame time",
    "C5_lowfps_10_avg": f"mean of {C5A_PARAMS['group']} frames, CFR at fps/3, libx264 {C5A_PARAMS['bitrate_kbps']} kbps, GOP {C5A_PARAMS['gop_frames']}; timestamp is the center frame",
    "C4C5_lowres_lowfps": f"native {C45_PARAMS['down_width']}x{C45_PARAMS['down_height']} INTER_AREA, no upscale, stride {C45_PARAMS['keep_every']}, {C45_PARAMS['bitrate_kbps']} kbps, GOP {C45_PARAMS['gop_frames']}",
    "C7_mask": f"MediaPipe FaceLandmarker (tasks API) lower-face polygon nose bridge -> cheeks -> chin, flat RGB {tuple(C7_PARAMS['mask_rgb'])}; carry last polygon <= 3 frames",
    "C2_synthetic_melanin/dark": f"{SYNTH_LABEL}. Face-oval (feathered) x RGB {tuple(C2_DARK['face_mult_rgb'])}",
    "C2_synthetic_melanin/dark_vitiligo": f"{SYNTH_LABEL}. Dark face + viewer's-left malar patch = original x RGB {tuple(C2_VIT['vitiligo_mult_rgb'])}",
    "C3_two_face": f"COMPOSITE. Next-in-list UBFC subject's live face crop, {int(C3_BASE['paste_width_frac'] * 100)}% frame width, feathered ellipse, upper-right; target = original centred face",
    "C3_side_by_side": f"split frame; bystander face {C3S_PARAMS['bystander_scale_when_larger']}x on half the clips; contact PPG separated by >= {C3S_PARAMS['min_hr_gap_bpm']} BPM",
    "C3_moving_bystander": f"original target frame; bystander crop up to {C3M_PARAMS['crop_width_frac']} of width, {C3M_PARAMS['gap_px']} px off the target face, enters/exits",
    "C3_three_face": f"target plus {C3G_PARAMS['bystanders']} bystanders; bystanders >= {C3G_PARAMS['min_bystander_gap_bpm']} BPM apart and >= {C3G_PARAMS['min_hr_gap_bpm']} BPM from the target",
}


def readme() -> None:
    rows = probe_all()
    by = defaultdict(list)
    for r in rows:
        by[r["constraint"]].append(r)
    fails = FAILURES.read_text().strip() if FAILURES.is_file() else ""
    checks = json.loads((PREVIEWS / "preview_checks.json").read_text()) if (PREVIEWS / "preview_checks.json").is_file() else {}
    total_gb = sum(r["size_bytes"] for r in rows) / 1e9
    L = ["# UBFC-rPPG constraint copies (IEEE SP Cup 2027 FaceVitals)", "",
         "Generated by `build_constraints.py` and `constraint_report.py`. Every number below is from "
         "ffprobe of the files on disk (`_logs/ffprobe_all.csv`), not from memory.", "",
         "## What UBFC-rPPG is", "",
         "UBFC-rPPG pairs RGB face videos (640x480, ~29-30 fps raw AVI) with a contact pulse-oximeter "
         "recording, for remote photoplethysmography (heart rate from video).", "",
         "- DATASET_2 `ground_truth.txt`: row 0 = contact PPG waveform (reference), row 1 = oximeter "
         "displayed HR, row 2 = timestamps (s).",
         "- DATASET_1 `gtdump.xmp` (CSV, no header): col 0 = time (ms), col 1 = displayed HR, col 2 = SpO2, "
         "col 3 = contact PPG waveform (reference). It has more rows than video frames.",
         f"- **Ground-truth warning:** {HR_NOTE} Compute reference HR from the PPG waveform; never use the displayed-HR row/column.",
         "- Ground-truth files are copied byte-for-byte (SHA-256 checked) beside every derived video, unchanged.",
         f"- **Privacy:** {PRIVACY_NOTE} subject27 is processed but excluded from previews; its sidecars carry this note.", "",
         "## Constraints made", "",
         "| Constraint | Exact transform | Videos | Total GB | Geometry | Frames out / in | fps (avg) |",
         "|---|---|---|---|---|---|---|"]
    for c, rs in by.items():
        gb = sum(r["size_bytes"] for r in rs) / 1e9
        geo = sorted({f"{r['width']}x{r['height']}" for r in rs})
        ratio = [r["nb_frames"] / r["frames_in"] for r in rs if r["frames_in"]]
        fps = [r["fps"] for r in rs]
        L.append(f"| {c} | {TRANSFORMS.get(c, '')} | {len(rs)} | {gb:.2f} | {', '.join(geo)} | "
                 f"{min(ratio):.3f}-{max(ratio):.3f} | {min(fps):.2f}-{max(fps):.2f} |")
    L += ["", f"Total: **{len(rows)} videos, {total_gb:.2f} GB**. "
          f"Sources processed for C1/C4/C7: {len(by.get('C1_lowlight', []))}. "
          f"C2/C3 subset: {', '.join(f'{d}/{s}' for d, s in SUBSET)}.", ""]
    lf = by.get("C4_low_fps", [])
    if lf:
        rat = [r["nb_frames"] / r["frames_in"] for r in lf if r["frames_in"]]
        L += [f"C4_low_fps measured frame ratio: mean {np.mean(rat):.3f} (min {min(rat):.3f}, max {max(rat):.3f}) of the source frames. "
              "Stride 3 alone gives 0.333; the specified extra random drop (~2 per second) brings it to ~0.27 (~8 fps avg).", ""]
    c3 = by.get("C3_two_face", [])
    if c3:
        L += ["C3 intruder pairs: " + ", ".join(f"{r['dataset']}/{r['subject']} <- {r['intruder']}" for r in c3), ""]
    c7 = by.get("C7_mask", [])
    if c7:
        L += [f"C7 face-missing (left unmasked) frames, all clips: {sum(r['face_missing_frames'] or 0 for r in c7)}; "
              f"frames failing the mouth-in / eyes-out polygon check: {sum(r['mask_check_failed'] or 0 for r in c7)}.", ""]
    bad = [r for r in rows if r["fps_ok"] == "no" or r["bitrate_ok"] == "no" or r["gop_ok"] == "no"]
    L += ["Low-fps check (C5_lowfps_10_skip, C5_lowfps_10_avg, C4C5_lowres_lowfps): "
          f"fps <= 10.2, bitrate <= 500 kbps, keyframe gap 8-12 s. Failures: {len(bad)}.", ""]
    if bad:
        L += ["```"] + [f"{r['file']} fps_ok={r['fps_ok']} bitrate_ok={r['bitrate_ok']} gop_ok={r['gop_ok']} gap={r['gop_gap_s_median']}" for r in bad] + ["```", ""]
    face_lines = multiface_summary(rows)
    L += ["", "## Multi-face (C3)", ""] + face_lines + [""]
    L += ["## Deliberately not made", "",
          "- **C5 on-device mode** is still a deployment rule. The new C5 folders are only the <= 10 fps / <= 500 kbps simulation. See `C5_LOW_BANDWIDTH.txt`.",
          "- **C6 (age 60-70):** wrinkle filters on young adults do not reproduce ageing-skin optics. See `C6_NOT_GENERATED.txt`; real older subjects are needed.",
          f"- **C2 is {SYNTH_LABEL}** — a colour simulation only, no real Fitzpatrick or vitiligo data.",
          "- **C3 is a composite of real UBFC faces**, not a recording of people in the same room.", "",
          "## Loading a derived video with the original contact PPG", "",
          "```python",
          "import csv, json, cv2, numpy as np",
          "d = 'CONSTRAINTS/C1_lowlight/DATASET_2/subject3'",
          "meta = json.load(open(f'{d}/sidecar.json'))",
          "from fractions import Fraction",
          "fps = float(Fraction(meta['fps_in']['rational']))  # exact source rate, e.g. 29548271/1000000",
          "cap = cv2.VideoCapture(f'{d}/vid.mp4')          # frames, BGR",
          "# DATASET_2: ppg = row 0, t = row 2 (s). DATASET_1: data = np.loadtxt(gtdump.xmp, delimiter=','); ppg = col 3, t = col 0 / 1000",
          "gt = np.loadtxt(f'{d}/ground_truth.txt'); ppg, t = gt[0], gt[2].copy()",
          "for i in range(1, len(t)):                       # nudge repeated / non-increasing times",
          "    if t[i] <= t[i - 1]: t[i] = t[i - 1] + 1e-4",
          "n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))",
          "frame_t = np.arange(n) / fps                     # video clock of each output frame",
          "# C4_low_fps: frame_t = [float(r['video_time_s']) for r in csv.DictReader(open(f'{d}/timestamps.csv'))]",
          "ppg_at_frames = np.interp(frame_t, t - t[0], ppg)  # only for alignment; keep the original PPG for HR",
          "# reference HR: spectral peak / peak detection on the contact PPG, never the displayed-HR row",
          "```", "",
          "Notes: C4_low_fps MP4s are variable-frame-rate (original PTS kept). "
          "C5_lowfps_10_skip, C5_lowfps_10_avg and C4C5_lowres_lowfps are constant-frame-rate at fps/3. "
          "For every one of those four, use `timestamps.csv` (`out_index, src_frame_index, video_time_s`) "
          "instead of `frame_index / fps_out`. C5_lowfps_10_avg stores the center frame of each 3-frame group. "
          "Other outputs keep the source frame count and frame rate.", "",
          "## Preview sheets", ""]
    for _, _, name in PREVIEW_SUBJECTS:
        p = PREVIEWS / f"{name}_sheet.png"
        chk = checks.get(name, {}).get("two_face_counts")
        L.append(f"- `{p}`" + (f" — faces found in C3 panels by a 2-face landmarker: {chk}" if chk else ""))
    L += ["", "## Integrity", "", f"- Source DATASET_1/DATASET_2 manifest: {manifest_diff()}",
          f"- Failures: {'none' if not fails else ''}"]
    if fails:
        L += ["", "```", fails, "```"]
    (OUT / "README_SUMMARY.md").write_text("\n".join(L) + "\n")
    log(f"wrote {OUT / 'README_SUMMARY.md'} ({len(rows)} videos, {total_gb:.2f} GB)")


def reference_table(dataset: str, gt: Path) -> tuple[list[str], np.ndarray]:
    """Original contact columns, not resampled onto video frames."""
    if dataset == "DATASET_1":
        table = np.loadtxt(gt, delimiter=",")
        cols = ["time_s", "ppg", "displayed_hr", "spo2"]
        data = np.column_stack([table[:, 0] / 1000.0, table[:, 3], table[:, 1], table[:, 2]])
    else:
        raw = np.loadtxt(gt)
        cols = ["time_s", "ppg", "displayed_hr"]
        data = np.column_stack([raw[2], raw[0], raw[1]])
    return cols, np.asarray(data, dtype=np.float64)


def write_reference(path: Path, cols: list[str], data: np.ndarray) -> None:
    with path.open("w", newline="") as fh:
        fh.write(f"# {HR_NOTE}\n")
        wr = csv.writer(fh)
        wr.writerow(cols)
        wr.writerows(data.tolist())


def _active_frame(folder: str, tracks: Path) -> int | None:
    """A frame where the expected number of faces is marked present in tracks.csv."""
    want = MULTIFACE_FOLDERS[folder]
    with tracks.open() as handle:
        for row in csv.DictReader(handle):
            present = int(row["target_valid"] or 0)
            present += int(row["b1_present"] or 0) + int(row["b2_present"] or 0)
            if folder == "C3_moving_bystander" and float(row["video_time_s"]) < 8:
                continue
            if present >= want:
                return int(row["frame_index"])
    return None


def multiface_summary(rows: list[dict]) -> list[str]:
    """Face count on one active frame per clip, plus the sidecar HR and privacy flags."""
    ours = [row for row in rows if row["constraint"] in MULTIFACE_FOLDERS]
    if not ours:
        return ["No C3_side_by_side, C3_moving_bystander, or C3_three_face videos yet. "
                "Generate them with `build_constraints.py run --passes M`."]
    bad_hr = [row["file"] for row in ours if row.get("hr_ok") == "no"]
    bad_priv = [row["file"] for row in ours if row.get("privacy_ok") == "no"]
    lines = [f"Sidecar HR gap >= 15 BPM failures: {len(bad_hr)}. Privacy-subject failures: {len(bad_priv)}."]
    checker = make_landmarker(num_faces=3, video=False)
    short = []
    try:
        for row in ours:
            video = OUT / row["file"]
            tracks = video.parent / "tracks.csv"
            if not tracks.is_file():
                short.append(f"{row['file']}: no tracks.csv")
                continue
            frame_i = _active_frame(row["constraint"], tracks)
            if frame_i is None:
                short.append(f"{row['file']}: no active frame in tracks.csv")
                continue
            shot = read_frames(video, [frame_i]).get(frame_i)
            if shot is None:
                short.append(f"{row['file']}: frame {frame_i} unreadable")
                continue
            found = len(detect(checker, shot, None))
            if found < MULTIFACE_FOLDERS[row["constraint"]]:
                short.append(f"{row['file']}: saw {found}, wanted {MULTIFACE_FOLDERS[row['constraint']]}")
    finally:
        checker.close()
    lines.append(f"Face-count misses: {len(short)}.")
    return lines + short[:20]


def _export_bundle(root: Path, jobs: list[tuple], condition: str) -> int:
    from scipy.io import savemat

    root.mkdir(parents=True, exist_ok=True)
    n = 0
    for folder, mat_name, tag in jobs:
        base = OUT / folder
        if not base.is_dir():
            log(f"export skip {folder}: not generated yet")
            continue
        for ds in ("DATASET_1", "DATASET_2"):
            dsd = base / ds
            if not dsd.is_dir():
                continue
            for sub in sorted(p for p in dsd.iterdir() if p.is_dir() and not p.name.startswith(".")):
                if ds == "DATASET_2" and sub.name in PRIVACY_SUBJECTS:
                    log(f"export skip privacy {folder}/{ds}/{sub.name}")
                    continue
                vid, side = sub / "vid.mp4", sub / "sidecar.json"
                gt = sub / ("gtdump.xmp" if ds == "DATASET_1" else "ground_truth.txt")
                if not (vid.is_file() and side.is_file() and gt.is_file()):
                    log(f"export skip incomplete {folder}/{ds}/{sub.name}")
                    continue
                meta = json.loads(side.read_text())
                if meta.get("frames_in") != meta.get("source_frames_ffprobe"):
                    log(f"export skip truncated {folder}/{ds}/{sub.name}")
                    continue
                dest = root / folder / ds / sub.name
                dest.mkdir(parents=True, exist_ok=True)
                target = dest / "target_video.mp4"
                if not target.is_file() or target.stat().st_size != vid.stat().st_size:
                    shutil.copyfile(vid, target)
                cols, data = reference_table(ds, gt)
                ref = dest / "reference_signal.csv"
                write_reference(ref, cols, data)
                shutil.copyfile(ref, dest / f"Subject{sub.name}_Unknown_{condition}_HR.csv")
                for extra in ("timestamps.csv", "tracks.csv", "target_init.json", "bystander_reference.csv"):
                    if (sub / extra).is_file():
                        shutil.copyfile(sub / extra, dest / extra)
                params = {
                    "resolution": f"{meta['width']}x{meta['height']}",
                    "frame_rate_fps": meta["fps_out"]["float"],
                    "bit_rate_kbps": round(meta.get("bit_rate_bps") or 0) / 1000,
                    "gop_frames": meta.get("params", {}).get("gop_frames"),
                    "illuminance_lux": None, "camera_distance_cm": None,
                    "fitzpatrick_type": None, "age_band": None,
                    "constraint_tag": tag, "condition": condition,
                    "target_ref_bpm": meta.get("target_ref_bpm"),
                    "hr_separation_bpm": meta.get("hr_separation_bpm"),
                    "bystanders": meta.get("bystanders"),
                    "reference_columns": cols,
                    "note": "UBFC-rPPG. Lux, distance, Fitzpatrick type and age are not in this dataset. "
                            "displayed_hr is the oximeter column, not the heart-rate reference.",
                }
                (dest / "params.json").write_text(json.dumps(params, indent=2) + "\n")
                savemat(dest / mat_name, {
                    "facial_video": np.array(str(target.relative_to(root))),
                    "roi_data": np.zeros((0, 4)),
                    "reference_signal": data,
                    "processed_signal": np.zeros((0, 1)),
                    "metrics": np.zeros((0, 4)),
                    "params": np.array(json.dumps(params)),
                }, do_compression=True)
                n += 1
                log(f"exported {folder}/{ds}/{sub.name}")
    return n


def export_official() -> None:
    """Copy finished low-fps and multi-face clips into the Round 1 folder layout."""
    low = OUT / "OFFICIAL_EXPORT" / "Dataset" / "LowBandwidth"
    multi = OUT / "OFFICIAL_EXPORT" / "Dataset" / "MultiPerson"
    n_low = _export_bundle(low, EXPORT_JOBS, "LowBandwidth")
    n_multi = _export_bundle(multi, MULTIFACE_EXPORT, "MultiPerson")
    (low / "README.txt").write_text(
        "Round 1 low-bandwidth bundle (SP Cup 2027 spec 5: <= 10 fps, <= 500 kbps).\n"
        "Generate the videos first: .venv/bin/python build_constraints.py run --passes L\n"
        "DATASET_2 subject21 and subject27 are omitted.\n")
    (multi / "README.txt").write_text(
        "Round 1 multi-person bundle (SP Cup 2027 constraint C3).\n"
        "Each clip has target_video.mp4, tracks.csv, target_init.json, bystander_reference.csv,\n"
        "reference_signal.csv, params.json and Round1_MultiPerson_C3.mat.\n"
        "The designated target is named in target_init.json. It is not whichever face is larger.\n"
        "Generate the videos first: .venv/bin/python build_constraints.py run --passes M\n"
        "DATASET_2 subject21 and subject27 are omitted as both targets and bystanders.\n")
    log(f"exported {n_low} low-bandwidth clips and {n_multi} multi-face clips")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "manifest" and len(sys.argv) == 3 and sys.argv[2] in ("before", "after"):
        manifest(sys.argv[2])
    elif cmd == "notes":
        notes()
    elif cmd == "previews":
        previews()
    elif cmd == "readme":
        readme()
    elif cmd == "export":
        export_official()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
