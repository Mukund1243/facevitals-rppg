"""E9: C5 low-bandwidth test, i.e. <= 10 fps AND <= 500 kbps in the same clip, on held-out UBFC subjects.

Clips come from build_constraints.py pass L (three tiers, all stride-3 ~9.9 fps, H.264 400 kbps, GOP 100):
  C5_lowfps_10_skip    keep every 3rd frame (the literal "frame-skip interval" of the spec)
  C5_lowfps_10_avg     mean of 3 frames (a real 10 fps camera integrates light for longer)
  C4C5_lowres_lowfps   every 3rd frame at native 320x240 (C4 QVGA stress case + C5 together)

Pass bar, written down before the test (Round-1 plan, 2 Dec 2026) and never changed here:
  skip tier, final model raw output: MAE <= 6 BPM, Pearson r >= 0.7, and lower MAE than POS.

Steps (one drive job: only `extract` reads the drive):
  caffeinate -i .venv/bin/python -m experiments.e09_c5.run
"""

import csv
import json
from pathlib import Path

import numpy as np
import build_constraints as bc
from experiments.common import datasets, evaluate, extract, paths, splits
from stage5 import ALL50_MODEL

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TIERS = ("C5_lowfps_10_skip", "C5_lowfps_10_avg", "C4C5_lowres_lowfps")
BAR = {"tier": "C5_lowfps_10_skip", "mae_max": 6.0, "r_min": 0.7, "must_beat": "pos"}
MODELS = {"final": paths.REPO / "data" / "stage4_final.pt", "previous": ALL50_MODEL}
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

    rows = compliance(test + val)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {"test_clips": test, "val_clips": val, "missing_clips": missing,
               "missing_reason": "build_constraints.finalize refused the clip (see CONSTRAINTS/FAILURES.txt)",
               "tiers": list(TIERS), "bar": bar, "offline": off,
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
