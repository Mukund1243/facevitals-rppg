"""E2 (user step 2): retrain the TCN per constraint and compare loss functions.

Modes (all subject-wise; epoch chosen on val subjects only):
  clean      clean UBFC train clips only                       (control: retraining alone)
  clean+k    clean train clips + their constraint-k versions    (loss shortlist x seeds)
  k-only     constraint-k train clips only                      (best loss from clean+k)
Every checkpoint is tested on the test clips of ALL conditions, so cross-constraint
transfer is visible too. Runs append to results/runs.jsonl and are skipped if present.

Run:
  .venv/bin/python -m experiments.e02_per_constraint.run --constraints C1_lowlight C7_masked
  .venv/bin/python -m experiments.e02_per_constraint.run --summarize
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from experiments.common import datasets, evaluate, extract, io, paths, splits
from experiments.common.losses_extra import LOSS_SHORTLIST
from experiments.common.train import TrainConfig, train_model

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RUNS = RESULTS / "runs.jsonl"  # parallel workers write runs_<tag>.jsonl; readers merge runs*.jsonl
CKPTS = paths.CHECKPOINTS / "e02"
EVAL_CONDITIONS = ("clean",) + datasets.UBFC_CONDITIONS
CONTROL_LOSSES = ("L0_pearson", "L1_deployed")
SHORT = {"C1_lowlight": "C1", "C4_compression": "C4c", "C4_low_fps": "C4f",
         "C4_low_resolution": "C4r", "C7_masked": "C7"}


def clip_paths(condition: str, split: str, table: dict) -> list[Path]:
    return [p for _, subject, p in datasets.cached_features(condition)
            if splits.split_of(subject, table) == split]


def data_for(mode: str, constraint: str | None, split: str, table: dict) -> list[Path]:
    if mode == "clean":
        return clip_paths("clean", split, table)
    if mode == "clean+k":
        return clip_paths("clean", split, table) + clip_paths(constraint, split, table)
    if mode == "k-only":
        return clip_paths(constraint, split, table)
    raise ValueError(mode)


def test_all_conditions(ckpt: Path, table: dict) -> dict:
    model, device = evaluate.load_tcn(ckpt)
    out = {}
    for condition in EVAL_CONDITIONS:
        clips, windows = [], []
        for clip_id, subject, path in datasets.cached_features(condition):
            if splits.split_of(subject, table) != "test":
                continue
            summary, rows = evaluate.evaluate_clip(model, device, evaluate.load_features(path))
            clips.append({"clip_id": clip_id, **summary})
            windows += rows
        failed = [c for c in extract.failed_clips("ubfc", condition)
                  if splits.split_of(f"ubfc_{c}", table) == "test"]
        out[condition] = {"set": evaluate.summarize_set(clips, windows), "failed_test": failed,
                          "per_clip": {c["clip_id"]: {k: c[k] for k in ("tcn_mae", "tcn_kf_mae", "pos_mae")}
                                       for c in clips}}
    return out


EXTERNAL = RESULTS / "external.json"
EXTERNAL_DATASETS = ("pure", "ubfc_phys")


def test_external() -> dict:
    """Cross-dataset test of every run's checkpoint (no E2 model ever saw PURE or UBFC-Phys)."""
    results = json.loads(EXTERNAL.read_text()) if EXTERNAL.is_file() else {}
    ready = [d for d in EXTERNAL_DATASETS if extract.complete_marker(d, "clean").is_file()]
    for record in load_runs():
        if all(d in results.get(record["run_id"], {}) for d in ready):
            continue
        model, device = evaluate.load_tcn(Path(record["checkpoint"]))
        entry = results.setdefault(record["run_id"], {})
        for dataset in ready:
            clips, windows = [], []
            for _, _, path in datasets.cached_external(dataset):
                summary, rows = evaluate.evaluate_clip(model, device, evaluate.load_features(path))
                clips.append(summary)
                windows += rows
            entry[dataset] = evaluate.summarize_set(clips, windows)
    io.write_json(EXTERNAL, results)
    return results


def data_fingerprint(paths_list: list[Path]) -> str:
    return hashlib.sha256("\n".join(sorted(str(p) for p in paths_list)).encode()).hexdigest()[:12]


def done_runs() -> dict[str, str]:
    """run_id -> train/val data fingerprint of the newest record."""
    return {r["run_id"]: r.get("data_fingerprint", "") for r in load_runs()}


def kf_mae(record: dict, condition: str) -> float:
    return record["test"].get(condition, {}).get("set", {}).get("tcn_kf_mae", np.nan)


def run_one(run_id: str, mode: str, constraint: str | None, loss: str, seed: int, table: dict,
            runs_out: Path = RUNS) -> None:
    train_paths = data_for(mode, constraint, "train", table)
    val_paths = data_for(mode, constraint, "val", table)
    fingerprint = data_fingerprint(train_paths + val_paths)
    if done_runs().get(run_id) == fingerprint:
        return
    cfg = TrainConfig(loss=LOSS_SHORTLIST[loss], seed=seed)
    ckpt = CKPTS / f"{run_id}.pt"
    record = train_model(train_paths, val_paths, cfg, ckpt)
    record.update({"run_id": run_id, "mode": mode, "constraint": constraint, "loss": loss, "seed": seed,
                   "git": io.git_hash(), "split_hash": splits.split_hash(), "data_fingerprint": fingerprint,
                   "time": time.time(),
                   "test": test_all_conditions(ckpt, table)})
    record["history"] = record["history"][-1:]  # keep runs.jsonl small; full curve is not needed later
    k = constraint or "clean"
    message = (f"{run_id}: epoch {record['best_epoch']}/{record['epochs_run']} val {record['val_mae']:.2f} | "
               f"test KF MAE {k} {kf_mae(record, k):.2f}, clean {kf_mae(record, 'clean'):.2f} "
               f"| {record['seconds']:.0f}s")
    RESULTS.mkdir(parents=True, exist_ok=True)
    with runs_out.open("a") as fh:
        fh.write(json.dumps(record, default=float) + "\n")
    print(message, flush=True)


def load_runs() -> list[dict]:
    """Newest record per run_id over all runs*.jsonl (a rerun on changed data supersedes the old one)."""
    latest = {}
    for path in sorted(RESULTS.glob("runs*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                if record["run_id"] not in latest or record.get("time", 0) >= latest[record["run_id"]].get("time", 0):
                    latest[record["run_id"]] = record
    return list(latest.values())


def best_loss(runs: list[dict], constraint: str) -> str:
    """Lowest mean val MAE over seeds in clean+k mode (test is not used to choose)."""
    by_loss = {}
    for r in runs:
        if r["mode"] == "clean+k" and r["constraint"] == constraint:
            by_loss.setdefault(r["loss"], []).append(r["val_mae"])
    if not by_loss:
        raise ValueError(f"no clean+k runs for {constraint}")
    return min(by_loss, key=lambda name: np.mean(by_loss[name]))


def summarize() -> dict:
    runs = load_runs()
    external = json.loads(EXTERNAL.read_text()) if EXTERNAL.is_file() else {}
    groups = {}
    for r in runs:
        groups.setdefault((r["mode"], r["constraint"] or "-", r["loss"]), []).append(r)
    rows = []
    for (mode, constraint, loss), items in sorted(groups.items()):
        row = {"mode": mode, "constraint": constraint, "loss": loss, "seeds": len(items),
               "val_mae_mean": float(np.mean([r["val_mae"] for r in items])),
               "best_epoch_mean": float(np.mean([r["best_epoch"] for r in items]))}
        for condition in EVAL_CONDITIONS:
            vals = [kf_mae(r, condition) for r in items]
            row[f"{condition}_kf_mean"] = float(np.mean(vals))
            row[f"{condition}_kf_std"] = float(np.std(vals))
        for dataset in EXTERNAL_DATASETS:
            for key, name in (("tcn_kf_mae", "kf"), ("tcn_kf_mae_ref_ok", "kf_refok")):
                vals = [external.get(r["run_id"], {}).get(dataset, {}).get(key, np.nan) for r in items]
                row[f"{dataset}_{name}_mean"] = float(np.mean(vals))
                row[f"{dataset}_{name}_std"] = float(np.std(vals))
        rows.append(row)
    io.write_csv(RESULTS / "summary.csv", rows)
    selected = {}
    for constraint in sorted({r["constraint"] for r in runs if r["constraint"]}):
        try:
            selected[constraint] = best_loss(runs, constraint)
        except ValueError:
            pass
    io.write_json(RESULTS / "selected_losses.json", selected)
    plot(rows, selected)
    for row in rows:
        k = row["constraint"] if row["constraint"] != "-" else "clean"
        print(f"{row['mode']:8s} {row['constraint']:18s} {row['loss']:12s} n={row['seeds']} "
              f"val {row['val_mae_mean']:.2f} | test KF {k}: {row[f'{k}_kf_mean']:.2f}±{row[f'{k}_kf_std']:.2f}  "
              f"clean: {row['clean_kf_mean']:.2f}±{row['clean_kf_std']:.2f}")
    print(f"selected (by val): {selected}")
    return selected


def _existing_model_mae() -> dict:
    e1 = HERE.parent / "e01_baseline_constraints" / "results" / "summary.json"
    if not e1.is_file():
        return {}
    conditions = json.loads(e1.read_text())["conditions"]
    return {c: v["test"].get("tcn_kf_mae", np.nan) for c, v in conditions.items()}


def plot(rows: list[dict], selected: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = HERE / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    existing = _existing_model_mae()
    controls = [r for r in rows if r["mode"] == "clean"]

    for k in selected:
        setups = [("existing TCN", existing.get(k, np.nan), 0.0, existing.get("clean", np.nan), 0.0)]
        setups += [(f"clean only {r['loss'][:2]}", r[f"{k}_kf_mean"], r[f"{k}_kf_std"],
                    r["clean_kf_mean"], r["clean_kf_std"]) for r in controls]
        setups += [(f"clean+k {r['loss']}", r[f"{k}_kf_mean"], r[f"{k}_kf_std"],
                    r["clean_kf_mean"], r["clean_kf_std"])
                   for r in rows if r["mode"] == "clean+k" and r["constraint"] == k]
        setups += [(f"k-only {r['loss'][:2]}", r[f"{k}_kf_mean"], r[f"{k}_kf_std"],
                    r["clean_kf_mean"], r["clean_kf_std"])
                   for r in rows if r["mode"] == "k-only" and r["constraint"] == k]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        y = np.arange(len(setups))
        for ax, col, title in ((axes[0], 1, f"test on {k}"), (axes[1], 3, "test on clean")):
            ax.barh(y, [s[col] for s in setups], xerr=[s[col + 1] for s in setups], color="tab:blue")
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("TCN + Kalman MAE (BPM), mean ± sd over 3 seeds", fontsize=8)
        axes[0].set_yticks(y, [s[0] for s in setups], fontsize=8)
        axes[0].invert_yaxis()
        fig.suptitle(f"E2: retraining for {k} (loss chosen by val: {selected[k]})", fontsize=10)
        fig.tight_layout()
        fig.savefig(figures / f"e2_{k}.png", dpi=180)
        plt.close(fig)

    # train setup x test condition (best loss per setup by val)
    lines = [("existing TCN", existing)]
    best_control = min(controls, key=lambda r: r["val_mae_mean"]) if controls else None
    if best_control:
        lines.append((f"clean only ({best_control['loss'][:2]})",
                      {c: best_control[f"{c}_kf_mean"] for c in EVAL_CONDITIONS}))
    for k, loss in selected.items():
        for mode in ("clean+k", "k-only"):
            match = [r for r in rows if r["mode"] == mode and r["constraint"] == k
                     and (mode == "k-only" or r["loss"] == loss)]
            if match:
                name = f"{SHORT.get(k, k)}-only" if mode == "k-only" else f"clean+{SHORT.get(k, k)}"
                lines.append((f"{name} ({match[0]['loss'][:2]})",
                              {c: match[0][f"{c}_kf_mean"] for c in EVAL_CONDITIONS}))
    grid = np.array([[vals.get(c, np.nan) for c in EVAL_CONDITIONS] for _, vals in lines])
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(lines) + 1.5))
    im = ax.imshow(np.log10(grid), cmap="viridis_r", aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=8, color="w")
    ax.set_xticks(range(len(EVAL_CONDITIONS)), EVAL_CONDITIONS, fontsize=8, rotation=20)
    ax.set_yticks(range(len(lines)), [name for name, _ in lines], fontsize=8)
    ax.set_title("Test MAE (BPM, TCN + Kalman): training setup vs test condition", fontsize=9)
    fig.colorbar(im, ax=ax, label="log10 MAE")
    fig.tight_layout()
    fig.savefig(figures / "e2_transfer_matrix.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--constraints", nargs="*", default=[], choices=datasets.UBFC_CONDITIONS)
    parser.add_argument("--losses", nargs="*", default=list(LOSS_SHORTLIST))
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--skip-control", action="store_true")
    parser.add_argument("--tag", help="parallel worker name; results go to runs_<tag>.jsonl")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--external", action="store_true", help="cross-dataset test of all checkpoints")
    args = parser.parse_args()
    if args.external:
        test_external()
    if args.summarize or args.external:
        summarize()
        return

    extract.require_complete(EVAL_CONDITIONS)
    table = splits.load()
    for k in args.constraints:
        for split in ("train", "val"):
            if not clip_paths(k, split, table):
                raise SystemExit(f"{k}: no {split} clips cached")

    plan = []
    if not args.skip_control:
        plan += [("clean", None, loss, s) for loss in CONTROL_LOSSES for s in args.seeds]
    plan += [("clean+k", k, loss, s) for k in args.constraints for loss in args.losses for s in args.seeds]
    runs_out = RESULTS / (f"runs_{args.tag}.jsonl" if args.tag else "runs.jsonl")
    for mode, k, loss, seed in plan:
        run_one(f"{mode}__{k or 'none'}__{loss}__s{seed}", mode, k, loss, seed, table, runs_out)

    runs = load_runs()
    for k in args.constraints:
        chosen = best_loss(runs, k)
        for seed in args.seeds:
            run_one(f"k-only__{k}__{chosen}__s{seed}", "k-only", k, chosen, seed, table, runs_out)
    summarize()


if __name__ == "__main__":
    main()
