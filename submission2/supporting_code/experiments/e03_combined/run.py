"""E3 (plan step 3): one TCN trained on everything usable, UBFC clean + 5 constraints + PURE.

Question: can ONE model match the E2 specialists on their own constraint (TCN+KF test MAE:
C1 14.2, C4 compression 3.7, C7 1.7 BPM) while keeping clean UBFC at <= ~0.7 BPM and PURE
test near the previous model? The specialists are the bar, not the deployed model.

Configs (val always comes from the training datasets only)
  all      UBFC clean, C1, C4c, C4fps, C4res, C7 (train subjects) + PURE 01-07; val UBFC val + PURE 08
  no_pure  the UBFC part only           -> PURE is unseen   (leave-one-dataset-out)
  no_ubfc  PURE 01-07 only, val PURE 08 -> UBFC is unseen   (leave-one-dataset-out)
UBFC-Phys (3 subjects, test only) is unseen by every model.

Losses: the three E2 chose on val (L0, L1, L3) x 3 seeds on "all". The loss with the best
mean val score then runs no_pure and no_ubfc x 3 seeds. Epoch and loss are chosen on the
geometric mean of per-group val MAE (train.val_mae with groups), never on test.
No balanced sampler: the 7 training groups hold 27-41 clips each, already near-uniform.

Test: UBFC test subjects per condition, PURE test persons 09-10 (12 sessions, so NOT
comparable with the 59-session PURE numbers of E1/E2), UBFC-Phys all tasks and T1 rest.
The previous model and the E2 specialists are re-tested on exactly the same sets.

Run: caffeinate -i .venv/bin/python -m experiments.e03_combined.run   (resumes; --summarize)
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import datasets, evaluate, extract, io, paths, splits
from experiments.common.losses_extra import LOSS_SHORTLIST
from experiments.common.train import TrainConfig, train_model
from experiments.e02_per_constraint.run import CKPTS as E2_CKPTS
from experiments.e02_per_constraint.run import RESULTS as E2_RESULTS
from experiments.e02_per_constraint.run import clip_paths, data_fingerprint, test_all_conditions

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RUNS = RESULTS / "runs.jsonl"
REFERENCE = RESULTS / "reference_models.json"
CKPTS = paths.CHECKPOINTS / "e03_combined"
UBFC_SETS = ("clean",) + datasets.UBFC_CONDITIONS
MAIN_LOSSES = ("L0_pearson", "L1_deployed", "L3_freq_ce")
SEEDS = (0, 1, 2)
CONFIGS = {"all": ("ubfc", "pure"), "no_pure": ("ubfc",), "no_ubfc": ("pure",)}
EXPECTED_FS = 30.0  # stage4 WINDOW=300 samples means 10 s only at 30 Hz
SHORT = {"C1_lowlight": "C1", "C4_compression": "C4c", "C7_masked": "C7"}
# (column, metric, header): UBFC-Phys uses the reference-quality-gated MAE (see E1)
COLUMNS = [("clean", "tcn_kf_mae", "UBFC"), ("C1_lowlight", "tcn_kf_mae", "C1"),
           ("C4_compression", "tcn_kf_mae", "C4c"), ("C4_low_fps", "tcn_kf_mae", "C4fps"),
           ("C4_low_resolution", "tcn_kf_mae", "C4res"), ("C7_masked", "tcn_kf_mae", "C7"),
           ("pure_test", "tcn_kf_mae", "PURE-test"), ("ubfc_phys_T1", "tcn_kf_mae_ref_ok", "Phys-rest"),
           ("ubfc_phys", "tcn_kf_mae_ref_ok", "Phys-all")]
CSV_KEYS = ("tcn_kf_mae", "tcn_mae", "tcn_kf_rmse", "tcn_kf_r", "tcn_kf_mae_ref_ok", "waveform_r")


def split_items(config: str, split: str, table: dict) -> list[tuple[str, Path]]:
    """(group, feature path) for one config and split; the group drives balanced val selection."""
    items = []
    if "ubfc" in CONFIGS[config]:
        for condition in UBFC_SETS:
            items += [(f"ubfc:{condition}", p) for p in clip_paths(condition, split, table)]
    if "pure" in CONFIGS[config]:
        items += [("pure", p) for _, s, p in datasets.cached_external("pure") if splits.split_of(s, table) == split]
    return items


def check_inputs(table: dict) -> None:
    extract.require_complete(UBFC_SETS)
    if not extract.complete_marker("pure", "clean").is_file():
        raise SystemExit("PURE extraction not finished; run experiments.common.extract --dataset pure")
    used = {p for c in CONFIGS for s in ("train", "val") for _, p in split_items(c, s, table)}
    wrong = [str(p) for p in sorted(used) if float(evaluate.load_features(p)["fs"]) != EXPECTED_FS]
    if wrong:
        raise SystemExit(f"{len(wrong)} feature files are not at {EXPECTED_FS} Hz, e.g. {wrong[:3]}")


def _set(model, device, items: list[tuple[str, Path]]) -> dict:
    clips, windows, per_clip = [], [], {}
    for clip_id, path in items:
        summary, rows = evaluate.evaluate_clip(model, device, evaluate.load_features(path))
        clips.append(summary)
        windows += rows
        per_clip[clip_id] = {k: summary[k] for k in ("tcn_mae", "tcn_kf_mae", "pos_mae")}
    return {"set": evaluate.summarize_set(clips, windows), "per_clip": per_clip}


def test_everything(ckpt: Path, table: dict) -> dict:
    out = test_all_conditions(ckpt, table)  # UBFC test subjects, every condition, with per-clip rows
    model, device = evaluate.load_tcn(ckpt)
    pure = [(c, p) for c, s, p in datasets.cached_external("pure") if splits.split_of(s, table) == "test"]
    phys = [(c, p) for c, _, p in datasets.cached_external("ubfc_phys")]
    out["pure_test"] = _set(model, device, pure)
    out["ubfc_phys"] = _set(model, device, phys)
    out["ubfc_phys_T1"] = _set(model, device, [x for x in phys if x[0].endswith("T1")])
    return out


def load_runs() -> dict[str, dict]:
    latest = {}
    if RUNS.is_file():
        for line in RUNS.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                latest[record["run_id"]] = record  # appended in time order: newest wins
    return latest


def run_one(config: str, loss: str, seed: int, table: dict) -> None:
    run_id = f"{config}__{loss}__s{seed}"
    train, val = split_items(config, "train", table), split_items(config, "val", table)
    fingerprint = data_fingerprint([p for _, p in train + val])
    if load_runs().get(run_id, {}).get("data_fingerprint") == fingerprint:
        return
    ckpt = CKPTS / f"{run_id}.pt"
    cfg = TrainConfig(loss=LOSS_SHORTLIST[loss], seed=seed)
    record = train_model([p for _, p in train], [p for _, p in val], cfg, ckpt, val_groups=[g for g, _ in val])
    record.update({"run_id": run_id, "config": config, "loss": loss, "seed": seed, "git": io.git_hash(),
                   "split_hash": splits.split_hash(), "data_fingerprint": fingerprint, "time": time.time(),
                   "train_groups": dict(Counter(g for g, _ in train)),
                   "test": test_everything(ckpt, table)})
    RESULTS.mkdir(parents=True, exist_ok=True)
    with RUNS.open("a") as fh:
        fh.write(json.dumps(record, default=float) + "\n")
    test = {name: record["test"][c]["set"].get(k, np.nan) for c, k, name in COLUMNS}
    print(f"{run_id}: epoch {record['best_epoch']}/{record['epochs_run']} val {record['val_mae']:.2f} "
          f"{ {g.split(':')[-1]: round(v, 2) for g, v in record['val_groups'].items()} } | test "
          + " ".join(f"{n} {v:.2f}" for n, v in test.items()) + f" | {record['seconds']:.0f}s", flush=True)


def choose_loss(runs: dict[str, dict]) -> str:
    """Lowest mean val score over seeds on the 'all' config (test is never used)."""
    by_loss = {}
    for r in runs.values():
        if r["config"] == "all":
            by_loss.setdefault(r["loss"], []).append(r["val_mae"])
    if not by_loss:
        raise ValueError("no 'all' runs yet")
    return min(by_loss, key=lambda name: np.mean(by_loss[name]))


def reference_models() -> list[tuple[str, str, int | None, Path]]:
    """(group, label, seed, checkpoint): the deployed model and the val-chosen E2 specialists."""
    models = [("previous", "previous model (deployed)", None, paths.EXISTING_TCN)]
    selected = json.loads((E2_RESULTS / "selected_losses.json").read_text())
    for constraint, loss in sorted(selected.items()):
        label = f"E2 specialist: clean+{SHORT.get(constraint, constraint)} ({loss.split('_')[0]})"
        models += [(f"e2:{constraint}", label, s, E2_CKPTS / f"clean+k__{constraint}__{loss}__s{s}.pt")
                   for s in SEEDS]
    return models


def evaluate_references(table: dict) -> dict:
    done = json.loads(REFERENCE.read_text()) if REFERENCE.is_file() else {}
    for group, label, seed, ckpt in reference_models():
        key = f"{group}__s{seed}"
        if key not in done:
            done[key] = {"group": group, "label": label, "seed": seed, "checkpoint": str(ckpt),
                         "test": test_everything(ckpt, table)}
            io.write_json(REFERENCE, done)
            print(f"tested reference {key}", flush=True)
    return done


def aggregate(groups: list[tuple[str, list[dict]]]) -> list[dict]:
    rows = []
    for label, items in groups:
        if not items:
            continue
        row = {"label": label, "seeds": len(items)}
        for column, _, _ in COLUMNS:
            for key in CSV_KEYS:
                vals = [r["test"][column]["set"].get(key, np.nan) for r in items]
                row[f"{column}:{key}"] = float(np.mean(vals))
                row[f"{column}:{key}:sd"] = float(np.std(vals))
        rows.append(row)
    return rows


def plot(rows: list[dict]) -> None:
    x = np.arange(len(COLUMNS))
    width = 0.85 / len(rows)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    for k, row in enumerate(rows):
        vals = [row[f"{c}:{m}"] for c, m, _ in COLUMNS]
        errs = [row[f"{c}:{m}:sd"] for c, m, _ in COLUMNS]
        ax.bar(x + (k - (len(rows) - 1) / 2) * width, vals, width, yerr=errs, label=row["label"])
    ax.set_xticks(x, [name for _, _, name in COLUMNS], fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("TCN + Kalman MAE (BPM), mean ± sd over seeds")
    ax.set_title("E3: one model on all data vs the deployed model and the E2 specialists")
    ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    (HERE / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(HERE / "figures" / "e3_comparison.png", dpi=180)
    plt.close(fig)


def summarize() -> None:
    runs, refs = load_runs(), (json.loads(REFERENCE.read_text()) if REFERENCE.is_file() else {})
    best = choose_loss(runs)
    groups = [(label, [r for r in refs.values() if r["label"] == label])
              for label in dict.fromkeys(r["label"] for r in refs.values())]
    groups += [(f"E3 all data ({loss.split('_')[0]})", [r for r in runs.values() if r["config"] == "all" and r["loss"] == loss])
               for loss in MAIN_LOSSES]
    groups += [(f"E3 {config} ({best.split('_')[0]})", [r for r in runs.values() if r["config"] == config])
               for config in ("no_pure", "no_ubfc")]
    rows = aggregate(groups)
    io.write_csv(RESULTS / "summary.csv", rows)
    io.write_json(RESULTS / "selected.json", {"loss_for_leave_one_out": best, "val_score_by_loss": {
        loss: float(np.mean([r["val_mae"] for r in runs.values() if r["config"] == "all" and r["loss"] == loss]))
        for loss in MAIN_LOSSES if any(r["config"] == "all" and r["loss"] == loss for r in runs.values())}})
    plot(rows)
    print(f"{'model':44s}" + "".join(f"{name:>12s}" for _, _, name in COLUMNS))
    for row in rows:
        print(f"{row['label']:44s}" + "".join(f"{row[f'{c}:{m}']:7.2f}±{row[f'{c}:{m}:sd']:4.2f}" for c, m, _ in COLUMNS))
    print(f"loss chosen on val: {best}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summarize", action="store_true", help="only rebuild tables/figure from saved runs")
    args = parser.parse_args()
    table = splits.load()
    if not args.summarize:
        check_inputs(table)
        for loss in MAIN_LOSSES:
            for seed in SEEDS:
                run_one("all", loss, seed, table)
        best = choose_loss(load_runs())
        print(f"loss chosen on val for the leave-one-out runs: {best}", flush=True)
        for config in ("no_pure", "no_ubfc"):
            for seed in SEEDS:
                run_one(config, best, seed, table)
        evaluate_references(table)
    summarize()


if __name__ == "__main__":
    main()
