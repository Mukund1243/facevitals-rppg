"""E5b (user request): is the stage-5 Kalman tracker important, and can it be fixed or tuned?

The tracker turns the per-window TCN heart rate into a smoothed track. Two known problems (E1-E3):
  * POS fallback/fusion: on poor windows it swaps in or mixes the POS estimate, which on degraded
    video is usually even worse (E1: C4 compression 10.7 raw -> 21.1 with the tracker).
  * Coasting: after 3 s of low signal quality it stops updating and holds its last value, so in
    low light (quality low most of the time) the output freezes.
Variants, all applied to the SAME final-model TCN pulse (no retraining):
  raw          FFT heart rate of each 10 s window, no tracking
  median@k     causal median of the last k raw estimates (a simple smoother; k = 3, 5, 9)
  kf           stage-5 tracker as deployed
  kf_no_pos    the same without the POS fallback/fusion
  kf_no_coast  the same, never coasting (low-quality windows only get a larger measurement noise)
  kf_tuned     grid over r_base, kappa, q_accel, sqi_threshold, coasting and POS on/off, chosen on val
  kf_posgate@q the fix: POS fallback/fusion allowed only when the POS window itself is clean
               (its spectral quality >= q); q chosen on val
  switch@q     raw TCN when the TCN window quality < q, else the deployed tracker
A cross-model check reads raw vs tracker test MAE of every E3/E4 checkpoint, so the verdict does not
rest on one model.
Selection: grouped geometric-mean val MAE, as in E3-E5. Caveat: the model's epoch was chosen on
raw-output val MAE of these same clips, so val slightly favours 'raw'; every variant is reported on test.
Also reported: jitter (median |HR_t - HR_t-1|, how steady the displayed number is) and spikes (share
of windows more than 10 BPM off).

Run: .venv/bin/python -m experiments.e05b_kalman.run [--checkpoint PATH]   (default: E4 final model)
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import datasets, evaluate, io, metrics, splits
from experiments.e03_combined import run as e3
from stage4 import HOP, WINDOW
from stage5 import QualityGatedKalmanTracker

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
NEVER = 1e9  # coasting patience that never triggers
SPIKE_BPM = 10.0
DEFAULT = {"kind": "kf", "r_base": 0.05, "kappa": 5.0, "q_accel": 6.0, "sqi_threshold": 0.2, "patience": 3.0,
           "use_pos": True}
NAMED = {
    "raw": {"kind": "raw"},
    "median@3": {"kind": "median", "k": 3},
    "median@5": {"kind": "median", "k": 5},
    "median@9": {"kind": "median", "k": 9},
    "kf": DEFAULT,
    "kf_no_pos": {**DEFAULT, "use_pos": False},
    "kf_no_coast": {**DEFAULT, "patience": NEVER},
    "kf_no_pos_no_coast": {**DEFAULT, "use_pos": False, "patience": NEVER},
}
POS_GATES = (0.3, 0.4, 0.5, 0.6)
NAMED.update({f"kf_posgate@{q:g}": {**DEFAULT, "pos_min_sqi": q} for q in POS_GATES})
NAMED.update({f"switch@{q:g}": {"kind": "switch", "q": q} for q in (0.3, 0.5, 0.7)})
GRID = {"r_base": (0.05, 0.5, 2.0), "kappa": (2.0, 5.0, 8.0), "q_accel": (1.0, 6.0, 20.0),
        "sqi_threshold": (0.1, 0.2, 0.3), "patience": (3.0, 10.0, NEVER), "use_pos": (True, False)}


def test_sets(table: dict) -> dict[str, list[tuple[str, Path]]]:
    """Every test set of the final comparison: (clip_id, feature path) lists."""
    sets = {c: [(cid, p) for cid, s, p in datasets.cached_features(c) if splits.split_of(s, table) == "test"]
            for c in e3.UBFC_SETS}
    sets["pure_test"] = [(c, p) for c, s, p in datasets.cached_external("pure") if splits.split_of(s, table) == "test"]
    phys = [(c, p) for c, _, p in datasets.cached_external("ubfc_phys")]
    sets["ubfc_phys"], sets["ubfc_phys_T1"] = phys, [x for x in phys if x[0].endswith("T1")]
    return sets


class PosGatedTracker(QualityGatedKalmanTracker):
    """The stage-5 tracker, but POS may only be used when the POS window is itself clean
    (spectral quality >= pos_min_sqi). stage5.py is not modified."""

    def __init__(self, pos_min_sqi: float, **kwargs):
        super().__init__(**kwargs)
        self.pos_min_sqi = pos_min_sqi

    def extract_refined_hr(self, bvp_window, fallback_pos_window=None, prior_hr=None):
        if fallback_pos_window is not None:
            _, pos_sqi, _ = super().extract_refined_hr(fallback_pos_window)
            if pos_sqi < self.pos_min_sqi:
                fallback_pos_window = None
        return super().extract_refined_hr(bvp_window, fallback_pos_window, prior_hr)


def prepare(ckpt: Path, items: list[tuple[str, Path]]) -> list[dict]:
    """Per clip: TCN pulse, POS pulse, reference HR and the deployed raw/kf outputs per window."""
    model, device = evaluate.load_tcn(ckpt)
    clips = []
    for label, path in items:
        arrays = evaluate.load_features(path)
        _, rows = evaluate.evaluate_clip(model, device, arrays)
        clips.append({"label": label, "pred": evaluate.predict(model, device, arrays), "pos": arrays["gated_pos"],
                      "fs": float(arrays["fs"]), "ref": np.array([r["ref"] for r in rows]),
                      "ref_ok": np.array([r["ref_sqi"] >= evaluate.REF_SQI_MIN for r in rows]),
                      "raw": np.array([r["tcn"] for r in rows]), "kf": np.array([r["tcn_kf"] for r in rows]),
                      "sqi": np.array([r["sqi"] for r in rows])})
    return clips


def run_variant(clip: dict, v: dict) -> np.ndarray:
    raw = clip["raw"]
    if v["kind"] == "raw":
        return raw
    if v["kind"] == "median":
        return np.array([np.median(raw[max(0, i - v["k"] + 1): i + 1]) for i in range(len(raw))])
    if v["kind"] == "switch":
        return np.where(clip["sqi"] < v["q"], raw, clip["kf"])
    fs = clip["fs"]
    params = dict(fs=fs, dt=HOP / fs, r_base=v["r_base"], kappa=v["kappa"], q_accel=v["q_accel"],
                  sqi_threshold=v["sqi_threshold"], degrade_patience_sec=v["patience"])
    gate = v.get("pos_min_sqi")
    tracker = PosGatedTracker(gate, **params) if gate else QualityGatedKalmanTracker(**params)
    out = []
    for start in metrics.window_starts(len(clip["pred"])):
        pos = clip["pos"][start:start + WINDOW] if v["use_pos"] else None
        out.append(tracker.update(clip["pred"][start:start + WINDOW], fallback_pos_window=pos)["filtered_hr"])
    return np.array(out)


def clip_scores(clip: dict, est: np.ndarray, ref_ok_only: bool = False) -> dict:
    keep = clip["ref_ok"] if ref_ok_only else np.ones(len(est), dtype=bool)
    err = est[keep] - clip["ref"][keep]
    return {"mae": metrics.hr_errors(est[keep], clip["ref"][keep])["mae"],
            "jitter": float(np.median(np.abs(np.diff(est)))) if len(est) > 1 else np.nan,
            "spikes": float(np.mean(np.abs(err) > SPIKE_BPM)) if len(err) else np.nan}


def val_score(clips: list[dict], v: dict) -> tuple[float, dict]:
    per_group = {}
    for clip in clips:
        per_group.setdefault(clip["label"], []).append(clip_scores(clip, run_variant(clip, v))["mae"])
    means = {g: float(np.nanmean(m)) for g, m in per_group.items()}
    return float(np.exp(np.nanmean(np.log(np.maximum(list(means.values()), 1e-3))))), means


def tune(clips: list[dict]) -> tuple[dict, list[dict]]:
    rows = []
    for values in itertools.product(*GRID.values()):
        v = {"kind": "kf", **dict(zip(GRID, values))}
        score, _ = val_score(clips, v)
        rows.append({**v, "val_score": score})
    rows.sort(key=lambda r: r["val_score"])
    best = {k: rows[0][k] for k in ("kind", *GRID)}
    return best, rows


def cross_model() -> dict:
    """Raw vs deployed-tracker test MAE for every E3/E4 checkpoint (from their run records)."""
    from experiments.e04_loss_sweep.run import load_runs as e4_runs
    records = list(e3.load_runs().values()) + [r for r in e4_runs().values() if r.get("stage") != "baseline"]
    out = {}
    for column, key, _ in e3.COLUMNS[:8]:
        raw_key = key.replace("tcn_kf", "tcn")
        pairs = [(r["test"][column]["set"].get(raw_key), r["test"][column]["set"].get(key)) for r in records]
        diff = np.array([kf - raw for raw, kf in pairs if raw is not None and kf is not None])
        out[column] = {"models": int(len(diff)), "kf_better_share": float(np.mean(diff < 0)),
                       "median_kf_minus_raw": float(np.median(diff))}
    return out


def test_table(test_clips: dict[str, list[dict]], variants: dict[str, dict]) -> dict:
    out = {}
    for name, v in variants.items():
        out[name] = {}
        for column, clips in test_clips.items():
            ref_ok = column.startswith("ubfc_phys")
            scores = [clip_scores(c, run_variant(c, v), ref_ok_only=ref_ok) for c in clips]
            out[name][column] = {k: float(np.nanmean([s[k] for s in scores])) for k in ("mae", "jitter", "spikes")}
    return out


def plot(table: dict, test_clips: dict, variants: dict) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    cols = [c for c, _, _ in e3.COLUMNS[:8]]
    names = [n for n in ("raw", "median@5", "kf", "kf_no_pos", "kf_tuned", "kf_fixed") if n in table]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    x, width = np.arange(len(cols)), 0.8 / len(names)
    for k, name in enumerate(names):
        for ax, key in zip(axes, ("mae", "jitter")):
            ax.bar(x + (k - (len(names) - 1) / 2) * width, [table[name][c][key] for c in cols], width, label=name)
    for ax, label in zip(axes, ("MAE (BPM)", "jitter: median |HR change| per second (BPM)")):
        ax.set_xticks(x, [n for _, _, n in e3.COLUMNS[:8]], fontsize=7, rotation=20)
        ax.set_ylabel(label)
        ax.set_yscale("log")
    axes[0].legend(fontsize=7)
    fig.suptitle("E5b: heart-rate post-processing on the final model's TCN pulse (test sets)")
    fig.tight_layout()
    fig.savefig(FIGURES / "kalman_variants.png", dpi=180)
    plt.close(fig)

    examples = [("C1_lowlight", "low light"), ("pure_test", "PURE (head motion)")]
    fig, axes = plt.subplots(1, len(examples), figsize=(14, 3.8))
    for ax, (column, title) in zip(axes, examples):
        clip = max(test_clips[column], key=lambda c: np.nanmean(np.abs(c["kf"] - c["ref"])))  # hardest clip
        t = np.arange(len(clip["ref"]))
        ax.plot(t, clip["ref"], "k", lw=1.5, label="contact reference")
        for name in ("raw", "kf", "kf_fixed"):
            if name in variants:
                ax.plot(t, run_variant(clip, variants[name]), lw=1, label=name)
        ax.set_title(f"{title}: {clip.get('clip_id', '')} (hardest test clip for the deployed tracker)", fontsize=8)
        ax.set_xlabel("window (1 s steps)")
        ax.set_ylabel("HR (BPM)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "kalman_tracks.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, help="default: E4 final model")
    args = parser.parse_args()
    if args.checkpoint is None:
        from experiments.e04_loss_sweep.run import RESULTS as E4_RESULTS
        args.checkpoint = Path(json.loads((E4_RESULTS / "selected.json").read_text())["final_checkpoint"])
    table = splits.load()
    val = prepare(args.checkpoint, e3.split_items("all", "val", table))
    assert all(np.allclose(run_variant(c, DEFAULT), c["kf"], equal_nan=True) for c in val[:5]), "tracker mismatch"
    named_val = {name: val_score(val, v) for name, v in NAMED.items()}
    start = time.time()
    tuned, grid_rows = tune(val)
    print(f"tuned on val in {time.time() - start:.0f}s: {tuned} score {grid_rows[0]['val_score']:.3f}", flush=True)
    named_val["kf_tuned"] = val_score(val, tuned)
    fixed = min((n for n in NAMED if n.startswith("kf_posgate@")), key=lambda n: named_val[n][0])
    variants = {**NAMED, "kf_tuned": tuned, "kf_fixed": NAMED[fixed]}
    named_val["kf_fixed"] = named_val[fixed]
    chosen = min(named_val, key=lambda n: named_val[n][0])
    test_clips = {}
    for column, items in test_sets(table).items():
        clips = prepare(args.checkpoint, items)
        for clip, (clip_id, _) in zip(clips, items):
            clip["clip_id"] = clip_id
        test_clips[column] = clips
    tests = test_table(test_clips, variants)
    io.write_csv(RESULTS / "val_grid.csv", grid_rows)
    io.write_json(RESULTS / "summary.json", {
        "checkpoint": str(args.checkpoint), "time": time.time(), "chosen_on_val": chosen, "variants": variants,
        "kf_fixed_is": fixed, "cross_model_raw_vs_kf": cross_model(),
        "val": {n: {"score": s, "groups": g} for n, (s, g) in named_val.items()}, "test": tests})
    plot(tests, test_clips, variants)
    cols = e3.COLUMNS[:8]
    print(f"{'variant':20s}{'val':>8s}" + "".join(f"{n:>11s}" for _, _, n in cols) + "   (test MAE | jitter)")
    for name in variants:
        print(f"{name:20s}{named_val[name][0]:8.3f}" + "".join(f"{tests[name][c]['mae']:6.2f}|{tests[name][c]['jitter']:4.2f}"
                                                            for c, _, _ in cols))
    print(f"chosen on val: {chosen} | kf_fixed = {fixed}")
    for column, c in cross_model().items():
        print(f"cross-model {column:18s} tracker better in {c['kf_better_share']:.0%} of {c['models']} models, "
              f"median tracker - raw {c['median_kf_minus_raw']:+.2f} BPM")


if __name__ == "__main__":
    main()
