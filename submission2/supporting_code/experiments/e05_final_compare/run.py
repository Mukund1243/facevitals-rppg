"""E5 (plan step 6): final comparison, choice of output post-processing, and model cost.

1. Output post-processing for the final TCN comes from E5b (run it first): the heart-rate
   post-processing variant (raw, median, deployed Kalman, tuned or POS-gated Kalman, ...) with the best
   val score. The test sets are used once, after that choice.
2. One matrix on every test set: POS (no learning), the previous model, the E2 specialists, the E3
   combined model and the E4 winner (3 seeds each), with raw / kf / chosen outputs.
3. Full metrics for the final checkpoint: MAE, RMSE, MAPE, r, Bland-Altman, SNR, waveform r, coverage.
4. Cost: parameters and CPU milliseconds per 10 s window (TCN forward pass + stage-5 tracker).

Run: .venv/bin/python -m experiments.e05_final_compare.run   (after E4)
"""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.common import evaluate, io, metrics, paths, splits
from experiments.e03_combined import run as e3
from experiments.e04_loss_sweep import run as e4
from experiments.e05b_kalman import run as e5b
from experiments.e05b_kalman.run import test_sets
from stage4 import HOP, WINDOW
from stage5 import QualityGatedKalmanTracker

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
METHODS = ("tcn", "tcn_kf", "pos", "out")  # out = the post-processing chosen on val in E5b
TIMING_REPEATS = 200


def chosen_output() -> tuple[str, dict]:
    summary = json.loads((e5b.RESULTS / "summary.json").read_text())
    name = summary["chosen_on_val"]
    return name, summary["variants"][name]


def evaluate_model(ckpt: Path, variant: dict, sets: dict) -> tuple[dict, dict]:
    """(summary per test set, window rows per test set) with the chosen output added as 'out'."""
    model, device = evaluate.load_tcn(ckpt)
    summaries, windows = {}, {}
    for column, items in sets.items():
        clips, rows_all, per_clip = [], [], {}
        for clip_id, path in items:
            arrays = evaluate.load_features(path)
            summary, rows = evaluate.evaluate_clip(model, device, arrays)
            clip = {"pred": evaluate.predict(model, device, arrays), "pos": arrays["gated_pos"],
                    "fs": float(arrays["fs"]), "raw": np.array([r["tcn"] for r in rows]),
                    "kf": np.array([r["tcn_kf"] for r in rows]), "sqi": np.array([r["sqi"] for r in rows])}
            rows = [{**r, "out": float(o), "clip_id": clip_id} for r, o in zip(rows, e5b.run_variant(clip, variant))]
            ref, est = np.array([r["ref"] for r in rows]), np.array([r["out"] for r in rows])
            summary = {**summary, **{f"out_{k}": v for k, v in metrics.hr_errors(est, ref).items()}}
            clips.append(summary)
            rows_all += rows
            per_clip[clip_id] = summary["out_mae"]
        summaries[column] = {**evaluate.summarize_set(clips, rows_all, METHODS), "per_clip_out_mae": per_clip}
        windows[column] = rows_all
    return summaries, windows


def model_groups() -> list[tuple[str, list[Path]]]:
    selected = json.loads((e4.RESULTS / "selected.json").read_text())
    groups = [("previous model (deployed)", [paths.EXISTING_TCN])]
    refs = {}
    for _, label, _, ckpt in e3.reference_models():
        if label != "previous model (deployed)":
            refs.setdefault(label, []).append(ckpt)
    groups += list(refs.items())
    groups.append(("E3 combined, deployed loss (L1)", [e3.CKPTS / f"all__L1_deployed__s{s}.pt" for s in e3.SEEDS]))
    if selected["winner"] != "L1_deployed":
        groups.append((f"E4 winner: {selected['winner']}",
                       [Path(r["checkpoint"]) for r in e4.load_runs().values() if r["config"] == selected["winner"]]))
    groups.append((f"FINAL: {Path(selected['final_checkpoint']).stem}", [Path(selected["final_checkpoint"])]))
    return groups


def matrix(groups, option: str, variant: dict, sets: dict) -> tuple[list[dict], dict, dict]:
    rows, final_summary, final_windows = [], None, None
    for label, ckpts in groups:
        evaluated = [evaluate_model(c, variant, sets) for c in ckpts]
        if label.startswith("FINAL"):
            final_summary, final_windows = evaluated[0]
        for method in ("tcn", "tcn_kf") + (("out",) if option not in ("raw", "kf") else ()):  # no duplicate rows
            row = {"model": label, "output": {"tcn": "raw", "tcn_kf": "kf", "out": option}[method], "seeds": len(ckpts)}
            for column, key, _ in e3.COLUMNS:
                metric = key.replace("tcn_kf", method)
                vals = [s[column].get(metric, np.nan) for s, _ in evaluated]
                row[column], row[f"{column}:sd"] = float(np.mean(vals)), float(np.std(vals))
            rows.append(row)
    pos = {"model": "POS (no learning)", "output": "raw", "seeds": 1}
    for column, key, _ in e3.COLUMNS:
        pos[column], pos[f"{column}:sd"] = final_summary[column].get(key.replace("tcn_kf", "pos"), np.nan), 0.0
    return [pos] + rows, final_summary, final_windows


def cost(ckpt: Path, sample: Path) -> dict:
    model, device = evaluate.load_tcn(ckpt, device=torch.device("cpu"))
    arrays = evaluate.load_features(sample)
    x = torch.tensor(arrays["gated_features"][:WINDOW].T[None], dtype=torch.float32)
    pos = arrays["gated_pos"][:WINDOW]
    tracker = QualityGatedKalmanTracker(fs=float(arrays["fs"]), dt=HOP / float(arrays["fs"]))
    times = []
    with torch.no_grad():
        for k in range(20 + TIMING_REPEATS):
            start = time.perf_counter()
            pulse = model(x)[0].numpy()
            tracker.update(pulse, fallback_pos_window=pos)
            if k >= 20:
                times.append(1000 * (time.perf_counter() - start))
    return {"params": int(sum(p.numel() for p in model.parameters())), "input_channels": int(x.shape[1]),
            "cpu_ms_per_window_median": float(np.median(times)), "cpu_ms_per_window_p95": float(np.percentile(times, 95)),
            "threads": torch.get_num_threads()}


def plot(rows: list[dict], option: str, final_summary: dict, final_windows: dict) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    cols = e3.COLUMNS[:8]
    shown = [r for r in rows if r["model"] == "POS (no learning)"
             or (r["model"] == "previous model (deployed)" and r["output"] == "kf")
             or (r["model"].startswith(("E3", "FINAL")) and r["output"] == option)]
    x, width = np.arange(len(cols)), 0.8 / len(shown)
    fig, ax = plt.subplots(figsize=(12, 4))
    for k, r in enumerate(shown):
        ax.bar(x + (k - (len(shown) - 1) / 2) * width, [r[c] for c, _, _ in cols], width,
               yerr=[r[f"{c}:sd"] for c, _, _ in cols], label=f"{r['model']} [{r['output']}]")
    ax.set_xticks(x, [n for _, _, n in cols], fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("MAE (BPM)")
    ax.set_title("E5: final model vs previous model and POS on every test set")
    ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "e5_final_vs_previous.png", dpi=180)
    plt.close(fig)

    panels = [c for c, _, _ in e3.COLUMNS[:7]]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5))
    for ax, column in zip(axes.flat, panels):
        w = final_windows[column]
        ref, est = np.array([r["ref"] for r in w]), np.array([r["out"] for r in w])
        ok = np.isfinite(ref) & np.isfinite(est)
        mean, diff = (ref[ok] + est[ok]) / 2, est[ok] - ref[ok]
        bias, sd = diff.mean(), diff.std()
        ax.scatter(mean, diff, s=3, alpha=0.4)
        for value, style in ((bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")):
            ax.axhline(value, color="k", ls=style, lw=0.8)
        ax.set_title(f"{column}: bias {bias:+.2f}, LoA ±{1.96 * sd:.1f}", fontsize=8)
        ax.set_xlabel("mean of estimate and reference (BPM)", fontsize=7)
        ax.set_ylabel("estimate - reference (BPM)", fontsize=7)
    axes.flat[-1].axis("off")
    fig.suptitle(f"Bland-Altman of the final model [{option}] on the test sets (one point per 10 s window)")
    fig.tight_layout()
    fig.savefig(FIGURES / "e5_bland_altman.png", dpi=160)
    plt.close(fig)

    conditions = list(e3.UBFC_SETS)
    subjects = sorted({cid for c in conditions for cid in final_summary[c]["per_clip_out_mae"]},
                      key=lambda s: int(s.split("subject")[-1]) if "subject" in s else 0)
    grid = np.array([[final_summary[c]["per_clip_out_mae"].get(s, np.nan) for c in conditions] for s in subjects])
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(subjects) + 1.5))
    image = ax.imshow(np.log10(np.maximum(grid, 0.05)), aspect="auto", cmap="viridis_r")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, "n/a" if np.isnan(grid[i, j]) else f"{grid[i, j]:.1f}", ha="center", va="center",
                    fontsize=7, color="w")
    ax.set_xticks(range(len(conditions)), conditions, fontsize=7, rotation=20)
    ax.set_yticks(range(len(subjects)), subjects, fontsize=7)
    ax.set_title("Final model: MAE per UBFC test subject and condition (BPM)")
    fig.colorbar(image, ax=ax, label="log10 MAE")
    fig.tight_layout()
    fig.savefig(FIGURES / "e5_subject_heatmap.png", dpi=180)
    plt.close(fig)


def detail(final_summary: dict) -> list[dict]:
    rows = []
    for column, _, name in e3.COLUMNS:
        s = final_summary[column]
        for method in ("out", "pos"):
            rows.append({"test_set": name, "method": "final" if method == "out" else "POS", "clips": s["clips"],
                         **{k: s.get(f"{method}_{k}", np.nan) for k in
                            ("mae", "rmse", "mape", "r", "ba_bias", "ba_loa_low", "ba_loa_high", "mae_ref_ok")},
                         "snr_tcn_db": s.get("snr_tcn") if method == "out" else np.nan,
                         "waveform_r": s.get("waveform_r") if method == "out" else np.nan,
                         "coverage": s.get("coverage")})
    return rows


def main() -> None:
    table = splits.load()
    final_ckpt = Path(json.loads((e4.RESULTS / "selected.json").read_text())["final_checkpoint"])
    option, variant = chosen_output()
    print(f"output post-processing (chosen on val in E5b): {option} {variant}", flush=True)
    sets = test_sets(table)
    rows, final_summary, final_windows = matrix(model_groups(), option, variant, sets)
    sample = e3.split_items("all", "val", table)[0][1]
    costs = {"final": cost(final_ckpt, sample), "previous": cost(paths.EXISTING_TCN, sample)}
    io.write_csv(RESULTS / "matrix.csv", rows)
    io.write_csv(RESULTS / "final_detail.csv", detail(final_summary))
    io.write_json(RESULTS / "summary.json", {"final_checkpoint": str(final_ckpt), "output": option,
                                             "output_variant": variant, "cost": costs, "time": time.time(),
                                             "final": {c: {k: v for k, v in s.items() if k != "per_clip_out_mae"}
                                                       for c, s in final_summary.items()},
                                             "final_per_clip": {c: s["per_clip_out_mae"] for c, s in final_summary.items()}})
    plot(rows, option, final_summary, final_windows)
    print(f"{'model':48s}{'out':>9s}" + "".join(f"{n:>11s}" for _, _, n in e3.COLUMNS))
    for r in rows:
        print(f"{r['model'][:48]:48s}{r['output']:>9s}" + "".join(f"{r[c]:11.2f}" for c, _, _ in e3.COLUMNS))
    print(f"cost: {costs}")


if __name__ == "__main__":
    main()
