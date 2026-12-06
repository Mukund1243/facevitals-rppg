"""E9: C5 low-bandwidth test, i.e. <= 10 fps AND <= 500 kbps in the same clip, on held-out UBFC subjects.

Clips come from build_constraints.py pass L (three tiers, all stride-3 ~9.9 fps, H.264 400 kbps, GOP 100):
  C5_lowfps_10_skip    keep every 3rd frame (the literal "frame-skip interval" of the spec)
  C5_lowfps_10_avg     mean of 3 frames (a real 10 fps camera integrates light for longer)
  C4C5_lowres_lowfps   every 3rd frame at native 320x240 (C4 QVGA stress case + C5 together)

Pass bar, written down before the test (Round-1 plan, 2 Dec 2026) and never changed here:
  skip tier, final model raw output: MAE <= 6 BPM, Pearson r >= 0.7, and lower MAE than POS.

Real-time floor: realtime.MIN_FPS = 10 would refuse every ~9.9 fps stream. The floor is chosen on the
6 validation subjects only (rule in choose_min_fps), then the test subjects are replayed once at that value.

Steps (one drive job: only `extract` reads the drive):
  caffeinate -i .venv/bin/python -m experiments.e09_c5.run
"""

import csv
import json
from pathlib import Path

import numpy as np
import torch

import build_constraints as bc
import realtime
from experiments.common import datasets, evaluate, extract, paths, splits
from realtime import RealtimeEstimator
from round1_report.assets.realtime_replay import (every_second, measure_once_blocks, summarize_blocks,
                                                   summarize_every_second)
from stage4 import strictly_increasing
from stage5 import ALL50_MODEL

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TIERS = ("C5_lowfps_10_skip", "C5_lowfps_10_avg", "C4C5_lowres_lowfps")
BAR = {"tier": "C5_lowfps_10_skip", "mae_max": 6.0, "r_min": 0.7, "must_beat": "pos"}
MODELS = {"final": realtime.FINAL_MODEL, "previous": ALL50_MODEL}
MIN_FPS_GRID = (10.0, 9.0, 8.0, 6.0)  # 6 fps = the spec's Nyquist floor for 180 BPM
TRUST_MAE_MAX = 5.0  # a trusted reading must be this accurate on val (= realtime.AGREE_BPM)
METRICS = ("mae", "rmse", "r", "ba_bias", "ba_loa_low", "ba_loa_high")


def stage1_path(tier: str, clip_id: str) -> Path:
    return paths.FEATURES / "ubfc" / tier / "stage1" / f"{clip_id}.npz"


def wanted_clips(table: dict, split: str) -> list[str]:
    return sorted(s.removeprefix("ubfc_") for s, v in table["subjects"].items()
                  if v == split and s.startswith("ubfc_d2_"))


def extract_all(clip_ids: set[str]) -> None:
    """Drive job: Stage 1-3 features + per-frame Stage-1 output for every wanted C5 clip."""
    for tier in TIERS:
        for clip in datasets.ubfc_clips(tier):
            if clip.clip_id not in clip_ids:
                continue
            out, s1 = extract.feature_path(clip), stage1_path(tier, clip.clip_id)
            if out.is_file() and s1.is_file():
                continue
            meta = extract.extract_clip(clip, out, stage1_out=s1)
            print(f"  {tier}/{clip.clip_id}: {meta['frames']} frames, face {meta['detected_frames']}, "
                  f"{meta['stage1_fps']:.0f} fps", flush=True)


def offline(clip_ids: list[str]) -> tuple[dict, list[dict], list[dict]]:
    """Per tier: final (raw, Kalman), previous (raw) and POS on the test clips (+ final's window rows)."""
    out, per_clip, windows = {}, [], []
    loaded = {name: evaluate.load_tcn(path) for name, path in MODELS.items()}
    for tier in TIERS:
        out[tier] = {}
        for name, (model, device) in loaded.items():
            summaries, rows_all = [], []
            for clip_id in clip_ids:
                path = paths.FEATURES / "ubfc" / tier / f"{clip_id}.npz"
                summary, rows = evaluate.evaluate_clip(model, device, evaluate.load_features(path))
                summaries.append(summary)
                rows_all += rows
                if name == "final":
                    windows += [{"tier": tier, "clip_id": clip_id, "start_s": round(r["start_s"], 4),
                                 "ref": r["ref"], "tcn": r["tcn"], "tcn_kf": r["tcn_kf"], "pos": r["pos"],
                                 "sqi": r["sqi"]} for r in rows]
                    per_clip.append({"tier": tier, "clip_id": clip_id, "windows": summary["windows"],
                                     **{f"{m}_mae": summary[f"{m}_mae"] for m in ("tcn", "tcn_kf", "pos")}})
            s = evaluate.summarize_set(summaries, rows_all)
            methods = ("tcn", "tcn_kf", "pos") if name == "final" else ("tcn",)
            for method in methods:
                key = "pos" if method == "pos" else f"{name}_{method}"
                out[tier][key] = {m: s[f"{method}_{m}"] for m in METRICS}
            out[tier]["clips"] = s["clips"]
            out[tier]["windows"] = s["windows"]
    return out, per_clip, windows


def compliance(clip_ids: list[str]) -> list[dict]:
    """ffprobe of every generated clip (test and val) against the C5 limits."""
    rows = []
    for tier in TIERS:
        for clip in datasets.ubfc_clips(tier):
            if clip.clip_id not in clip_ids:
                continue
            pr = bc.ffprobe(clip.video)
            gaps = bc.keyframe_gaps(clip.video)
            fps = bc.frac_float(pr["avg_frame_rate"])
            rows.append({"tier": tier, "clip_id": clip.clip_id, "width": pr["width"], "height": pr["height"],
                         "frames": pr["nb_frames"], "fps": round(fps, 3), "kbps": round(pr["bit_rate"] / 1000, 1),
                         "keyframe_gap_min_s": round(min(gaps), 2) if gaps else None,
                         "keyframe_gap_max_s": round(max(gaps), 2) if gaps else None,
                         "meets_c5": bool(fps <= 10.2 and 0 < pr["bit_rate"] <= 500_000)})
    return rows


def load_stage1(tier: str, clip_id: str):
    s1 = np.load(stage1_path(tier, clip_id))
    f = np.load(paths.FEATURES / "ubfc" / tier / f"{clip_id}.npz")
    keep = np.isfinite(s1["roi_rgb"]).all(axis=(1, 2))
    times = strictly_increasing(s1["timestamps"])[keep]
    return times, s1["roi_rgb"][keep], s1["nose_xy"][keep], f["timestamps"], f["bvp"]


def replay(est, clip_ids: list[str], min_fps: float) -> dict:
    """Both live loops (15 s single reading, every-second) on every tier at one fps floor."""
    realtime.MIN_FPS = min_fps
    try:
        out = {}
        for tier in TIERS:
            blocks, seconds = [], {}
            for clip_id in clip_ids:
                data = load_stage1(tier, clip_id)
                blocks += measure_once_blocks(est, *data)
                seconds[clip_id] = every_second(est, *data)
            out[tier] = {"measure_once": summarize_blocks(blocks), "every_second": summarize_every_second(seconds)}
        return out
    finally:
        realtime.MIN_FPS = 10.0


def choose_min_fps(val: dict) -> float:
    """Among floors whose pooled val single-reading trusted MAE <= TRUST_MAE_MAX, take the one with the
    most trusted readings; ties go to the higher (more conservative) floor. None qualifies -> keep 10."""
    best, best_trusted = 10.0, -1
    for floor in MIN_FPS_GRID:  # descending, so a tie keeps the higher floor
        blocks = [val[floor][t]["measure_once"] for t in TIERS]
        trusted = sum(b["trusted"] for b in blocks)
        if trusted == 0:
            continue
        mae = sum(b["trusted_mae"] * b["trusted"] for b in blocks if b["trusted"]) / trusted
        if mae <= TRUST_MAE_MAX and trusted > best_trusted:
            best, best_trusted = floor, trusted
    return best


def bar_result(off: dict) -> dict:
    tier = off[BAR["tier"]]
    final, pos = tier["final_tcn"], tier["pos"]
    checks = {"mae": final["mae"] <= BAR["mae_max"], "r": final["r"] >= BAR["r_min"],
              "beats_pos": final["mae"] < pos["mae"]}
    return {**BAR, "final_mae": final["mae"], "final_r": final["r"], "pos_mae": pos["mae"],
            "checks": checks, "passed": all(checks.values())}


def main() -> None:
    table = splits.load()
    test, val = wanted_clips(table, "test"), wanted_clips(table, "val")
    print(f"test {test}\nval {val}", flush=True)
    extract_all(set(test) | set(val))
    have = lambda c: all((paths.FEATURES / "ubfc" / t / f"{c}.npz").is_file() for t in TIERS)  # noqa: E731
    missing = [c for c in test + val if not have(c)]
    # A clip is missing only if the generator refused it (its QA failed, logged in CONSTRAINTS/FAILURES.txt).
    test, val = [c for c in test if have(c)], [c for c in val if have(c)]
    print(f"missing C5 clips (generator refused): {missing}", flush=True)
    off, per_clip, windows = offline(test)
    bar = bar_result(off)
    print("bar", json.dumps(bar), flush=True)

    est = RealtimeEstimator()
    est.model.load_state_dict(torch.load(realtime.FINAL_MODEL, map_location=est.device, weights_only=True))
    est.model.eval()
    val_rt = {floor: replay(est, val, floor) for floor in MIN_FPS_GRID}
    chosen = choose_min_fps(val_rt)
    test_rt = replay(est, test, chosen)
    print(f"MIN_FPS chosen on val: {chosen}", flush=True)

    rows = compliance(test + val)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {"test_clips": test, "val_clips": val, "missing_clips": missing,
               "missing_reason": "build_constraints.finalize refused the clip (see CONSTRAINTS/FAILURES.txt)",
               "tiers": list(TIERS), "bar": bar, "offline": off,
               "realtime": {"grid": list(MIN_FPS_GRID), "rule": choose_min_fps.__doc__.strip(),
                            "val": {str(k): v for k, v in val_rt.items()}, "chosen_min_fps": chosen,
                            "test": test_rt},
               "compliance": {"all_meet_c5": all(r["meets_c5"] for r in rows),
                              "fps_range": [min(r["fps"] for r in rows), max(r["fps"] for r in rows)],
                              "kbps_range": [min(r["kbps"] for r in rows), max(r["kbps"] for r in rows)]}}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1))
    for name, data in (("per_clip.csv", per_clip), ("compliance.csv", rows), ("windows.csv", windows)):
        with (RESULTS / name).open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(f"wrote {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
