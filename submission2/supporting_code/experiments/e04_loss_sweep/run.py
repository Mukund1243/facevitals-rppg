"""E4 (plan step 7): which loss combination is best for the TCN, on the E3 combined setup?

Setup: identical to E3 "all": UBFC clean + 5 constraints + PURE 01-07; val = UBFC val + PURE 08.
Epoch and config are chosen on the geometric mean of per-group val MAE. E3's L0/L1/L3 runs are
the baselines; they are re-tested here to add per-clip PURE results, and their data fingerprint
must match.

Stage 1, screen (3 seeds): one auxiliary term on top of Pearson each, plus lag-tolerant Pearson.
  Plus MCC warm-started from the E3 L0 checkpoint, with a matched control that continues the
  same checkpoint with Pearson under the same schedule (so MCC gets no credit for extra epochs).
Promotion rule (fixed before any result): a weighted term enters the lambda grid only if its
  3-seed val mean beats L0's by more than L0's seed sd. At most the 2 best are promoted. If none
  passes, the grid is skipped and the answer is "no auxiliary term beats Pearson beyond seed noise".
Stage 2, grid: lambda in {0.01, 0.1, 0.5, 1} for each promoted term (3 seeds).
Stage 3, pair: the two promoted terms together, each at its best lambda.
Final: the config with the best val mean; its best-val seed is the Phase-1 final TCN (no retrain).
The paired Wilcoxon test vs L0 (per condition, over test subjects) is descriptive, never used to choose.

Run: caffeinate -i .venv/bin/python -m experiments.e04_loss_sweep.run [--workers 2] [--summarize]
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from experiments.common import io, paths, splits
from experiments.common.losses_extra import LOSS_SHORTLIST
from experiments.common.train import TrainConfig, train_model
from experiments.e02_per_constraint.run import data_fingerprint
from experiments.e03_combined import run as e3

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CKPTS = paths.CHECKPOINTS / "e04_loss_sweep"
SEEDS = e3.SEEDS
BASELINES = ("L0_pearson", "L1_deployed", "L3_freq_ce")
SCREEN = {  # one term on top of Pearson; the first non-base key is the term the grid scales
    "psd_l1": {"base": "pearson", "psd_l1": 0.1},
    "mse_z": {"base": "pearson", "mse_z": 0.5},
    "freq_target": {"base": "pearson", "freq_target": 0.5},
    "soft_hr": {"base": "pearson", "soft_hr": 0.1},
    "dpearson": {"base": "pearson", "dpearson": 0.5},
    "sinc": {"base": "pearson", "band": 0.5, "sparse": 0.05},
    "ode_smooth": {"base": "pearson", "ode": 1.0},  # in practice a smoothness prior, not an HR anchor
    "motion": {"base": "pearson", "motion": 0.1},
    "lag3": {"base": "pearson", "lag": 3},  # not weighted: excluded from the grid
}
WARM = {"ft_mcc": {"base": "mcc"}, "ft_pearson": {"base": "pearson"}}
GRID_ELIGIBLE = {**{k: v for k, v in SCREEN.items() if k != "lag3"}, "L3_freq_ce": LOSS_SHORTLIST["L3_freq_ce"]}
GRID = (0.01, 0.1, 0.5, 1.0)
MAX_PROMOTED = 2


def all_data(table: dict) -> tuple[list, list, str]:
    train, val = e3.split_items("all", "train", table), e3.split_items("all", "val", table)
    return train, val, data_fingerprint([p for _, p in train + val])


def load_runs() -> dict[str, dict]:
    latest = {}
    for path in sorted(RESULTS.glob("runs_*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                if record.get("time", 0) >= latest.get(record["run_id"], {}).get("time", 0):
                    latest[record["run_id"]] = record
    return latest


def _append(name: str, record: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / f"runs_{name}.jsonl").open("a") as fh:
        fh.write(json.dumps(record, default=float) + "\n")


def import_baselines(table: dict) -> None:
    """E3's L0/L1/L3 'all' runs become E4 baselines, re-tested to add per-clip PURE results."""
    _, _, fingerprint = all_data(table)
    done = load_runs()
    for r in e3.load_runs().values():
        if r["config"] != "all" or r["loss"] not in BASELINES:
            continue
        if r["data_fingerprint"] != fingerprint:
            raise SystemExit(f"E3 run {r['run_id']} used different data; rerun E3 first")
        run_id = f"{r['loss']}__s{r['seed']}"
        if run_id in done:
            continue
        keep = ("val_mae", "val_groups", "best_epoch", "epochs_run", "seconds", "checkpoint", "time",
                "data_fingerprint", "split_hash", "train_windows", "history")
        _append("baseline", {"run_id": run_id, "config": r["loss"], "stage": "baseline", "seed": r["seed"],
                             "spec": LOSS_SHORTLIST[r["loss"]], "init": None, **{k: r[k] for k in keep},
                             "test": e3.test_everything(Path(r["checkpoint"]), table)})
        print(f"imported baseline {run_id}", flush=True)


def job(stage: str, config: str, spec: dict, seed: int, init: Path | None = None) -> dict:
    return {"run_id": f"{config}__s{seed}", "stage": stage, "config": config, "spec": spec, "seed": seed,
            "init": str(init) if init else None}


def screen_jobs() -> list[dict]:
    jobs = [job("screen", name, spec, s) for s in SEEDS for name, spec in SCREEN.items()]
    for name, spec in WARM.items():
        jobs += [job("screen", name, spec, s, e3.CKPTS / f"all__L0_pearson__s{s}.pt") for s in SEEDS]
    return jobs


def scaled(spec: dict, lam: float) -> dict:
    primary = next(k for k in spec if k != "base")
    factor = lam / spec[primary]
    return {k: (v if k == "base" else v * factor) for k, v in spec.items()}


def run_job(j: dict, table: dict, worker: str) -> None:
    train, val, fingerprint = all_data(table)
    old = load_runs().get(j["run_id"], {})
    if old.get("data_fingerprint") == fingerprint and old.get("spec") == j["spec"]:
        return
    ckpt = CKPTS / f"{j['run_id']}.pt"
    record = train_model([p for _, p in train], [p for _, p in val], TrainConfig(loss=j["spec"], seed=j["seed"]),
                         ckpt, val_groups=[g for g, _ in val], init=Path(j["init"]) if j["init"] else None)
    record.update({**j, "git": io.git_hash(), "split_hash": splits.split_hash(), "data_fingerprint": fingerprint,
                   "time": time.time(), "test": e3.test_everything(ckpt, table)})
    _append(worker, record)
    t = record["test"]
    print(f"{j['run_id']}: epoch {record['best_epoch']}/{record['epochs_run']} val {record['val_mae']:.3f} | test "
          + " ".join(f"{name} {t[c]['set'].get(k, np.nan):.2f}" for c, k, name in e3.COLUMNS[:7])
          + f" | {record['seconds']:.0f}s", flush=True)


def run_stage(stage: str, jobs: list[dict], workers: int, table: dict) -> None:
    _, _, fingerprint = all_data(table)
    done = load_runs()
    todo = [j for j in jobs if not (done.get(j["run_id"], {}).get("data_fingerprint") == fingerprint
                                    and done[j["run_id"]].get("spec") == j["spec"])]
    print(f"[{stage}] {len(todo)} runs to train ({len(jobs) - len(todo)} already done), {workers} workers", flush=True)
    (RESULTS / "jobs").mkdir(parents=True, exist_ok=True)
    procs = []
    for k in range(workers):
        shard = todo[k::workers]
        if not shard:
            continue
        jobs_file = RESULTS / "jobs" / f"{stage}_w{k}.json"
        io.write_json(jobs_file, shard)
        procs.append(subprocess.Popen([sys.executable, "-u", "-m", "experiments.e04_loss_sweep.run",
                                       "--jobs", str(jobs_file), "--worker", f"w{k}"]))
    failed = [p.args for p in procs if p.wait() != 0]
    if failed:
        raise SystemExit(f"[{stage}] worker failed: {failed}")


def val_stats(runs: dict, config: str) -> tuple[float, float, int]:
    vals = [r["val_mae"] for r in runs.values() if r["config"] == config]
    return (float(np.mean(vals)), float(np.std(vals)), len(vals)) if vals else (np.nan, np.nan, 0)


def promote(runs: dict) -> tuple[list[str], dict]:
    l0_mean, l0_sd, _ = val_stats(runs, "L0_pearson")
    threshold = l0_mean - l0_sd
    scores = {name: val_stats(runs, name)[0] for name in GRID_ELIGIBLE if val_stats(runs, name)[2] == len(SEEDS)}
    passed = sorted((m, name) for name, m in scores.items() if m < threshold)
    return [name for _, name in passed[:MAX_PROMOTED]], {"l0_mean": l0_mean, "l0_sd": l0_sd,
                                                          "threshold": threshold, "screen_val": scores}


def grid_jobs(promoted: list[str]) -> list[dict]:
    jobs = []
    for name in promoted:
        spec = GRID_ELIGIBLE[name]
        screened = spec[next(k for k in spec if k != "base")]
        jobs += [job("grid", f"{name}@{lam:g}", scaled(spec, lam), s)
                 for lam in GRID if not np.isclose(lam, screened) for s in SEEDS]
    return jobs


def best_variant(runs: dict, name: str) -> tuple[str, dict]:
    """The val-best of a promoted term's screened weight and its grid weights."""
    variants = {c: r["spec"] for r in runs.values() for c in [r["config"]] if c == name or c.startswith(f"{name}@")}
    best = min(variants, key=lambda c: val_stats(runs, c)[0])
    return best, variants[best]


def pair_jobs(promoted: list[str], runs: dict) -> list[dict]:
    if len(promoted) < 2:
        return []
    (a, spec_a), (b, spec_b) = (best_variant(runs, n) for n in promoted)
    return [job("pair", f"pair:{a}+{b}", {**spec_a, **spec_b}, s) for s in SEEDS]


def wilcoxon_vs_l0(runs: dict, config: str) -> dict:
    """Descriptive: per test condition, paired over clips (UBFC: one clip per subject), seed-mean KF MAE."""
    out = {}
    for column in [c for c, _, _ in e3.COLUMNS[:7]]:
        def seed_mean(cfg):
            clips = [r["test"][column].get("per_clip", {}) for r in runs.values() if r["config"] == cfg]
            ids = sorted(set.intersection(*(set(c) for c in clips))) if clips else []
            return ids, {i: float(np.mean([c[i]["tcn_kf_mae"] for c in clips])) for i in ids}
        ids_a, a = seed_mean(config)
        ids_b, b = seed_mean("L0_pearson")
        ids = sorted(set(ids_a) & set(ids_b))
        diff = [a[i] - b[i] for i in ids]
        if len(ids) < 5 or not np.any(diff):
            continue
        out[column] = {"n": len(ids), "median_diff": float(np.median(diff)), "p": float(wilcoxon(diff).pvalue)}
    return out


def summary_rows(runs: dict) -> list[dict]:
    rows = []
    for config in sorted({r["config"] for r in runs.values()}, key=lambda c: val_stats(runs, c)[0]):
        items = [r for r in runs.values() if r["config"] == config]
        mean, sd, n = val_stats(runs, config)
        row = {"config": config, "stage": items[0]["stage"], "spec": json.dumps(items[0]["spec"]), "seeds": n,
               "val": mean, "val:sd": sd, "best_epoch": float(np.mean([r["best_epoch"] for r in items]))}
        for column, key, _ in e3.COLUMNS:
            vals = [r["test"][column]["set"].get(key, np.nan) for r in items]
            row[f"{column}:{key}"], row[f"{column}:{key}:sd"] = float(np.mean(vals)), float(np.std(vals))
        rows.append(row)
    return rows


def plot(rows: list[dict], promotion: dict) -> None:
    (HERE / "figures").mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 0.32 * len(rows) + 1.5))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r["val"] for r in rows], xerr=[r["val:sd"] for r in rows], color="tab:blue")
    ax.axvline(promotion["l0_mean"], color="k", lw=1, label="L0 Pearson (val mean)")
    ax.axvline(promotion["threshold"], color="tab:red", ls="--", lw=1, label="promotion threshold (L0 - sd)")
    ax.set_yticks(y, [r["config"] for r in rows], fontsize=8)
    ax.set_xlabel("val score: geometric mean of per-group raw MAE (BPM), mean ± sd over seeds")
    ax.set_title("E4: loss combinations on the combined setup (lower is better)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "e4_val_scores.png", dpi=180)
    plt.close(fig)

    cols = e3.COLUMNS[:8]
    grid = np.array([[r[f"{c}:{k}"] for c, k, _ in cols] for r in rows])
    fig, ax = plt.subplots(figsize=(10, 0.32 * len(rows) + 1.5))
    image = ax.imshow(np.log10(grid), aspect="auto", cmap="viridis_r")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w")
    ax.set_xticks(range(len(cols)), [name for _, _, name in cols], fontsize=8)
    ax.set_yticks(range(len(rows)), [r["config"] for r in rows], fontsize=8)
    ax.set_title("E4 test TCN+KF MAE (BPM, mean over seeds); rows sorted by val score")
    fig.colorbar(image, ax=ax, label="log10 MAE")
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "e4_test_heatmap.png", dpi=180)
    plt.close(fig)


def summarize() -> None:
    runs = load_runs()
    promoted, promotion = promote(runs)
    rows = summary_rows(runs)
    winner = rows[0]["config"]
    seeds = sorted((r for r in runs.values() if r["config"] == winner), key=lambda r: r["val_mae"])
    l1_mean, l1_sd, _ = val_stats(runs, "L1_deployed")
    selected = {**promotion, "promoted": promoted, "winner": winner, "winner_val": rows[0]["val"],
                "winner_beats_L1_beyond_noise": bool(rows[0]["val"] < l1_mean - l1_sd),
                "final_checkpoint": seeds[0]["checkpoint"], "final_seed": seeds[0]["seed"],
                "wilcoxon_vs_L0": {c: wilcoxon_vs_l0(runs, c) for c in {winner, "L1_deployed", "L3_freq_ce"}}}
    io.write_csv(RESULTS / "summary.csv", rows)
    io.write_json(RESULTS / "selected.json", selected)
    plot(rows, promotion)
    print(f"{'config':34s}{'val':>12s}" + "".join(f"{name:>12s}" for _, _, name in e3.COLUMNS[:8]))
    for r in rows:
        print(f"{r['config']:34s}{r['val']:7.3f}±{r['val:sd']:.3f}"
              + "".join(f"{r[f'{c}:{k}']:7.2f}±{r[f'{c}:{k}:sd']:4.2f}" for c, k, _ in e3.COLUMNS[:8]))
    print(f"promoted to the grid: {promoted or 'none (no term beats Pearson beyond seed noise)'}")
    print(f"winner on val: {winner} -> final checkpoint {selected['final_checkpoint']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--jobs", type=Path, help="internal: run the jobs in this file (worker mode)")
    parser.add_argument("--worker", default="w0")
    args = parser.parse_args()
    table = splits.load()
    if args.jobs:
        for j in json.loads(args.jobs.read_text()):
            run_job(j, table, args.worker)
        return
    if not args.summarize:
        e3.check_inputs(table)
        import_baselines(table)
        run_stage("screen", screen_jobs(), args.workers, table)
        promoted, promotion = promote(load_runs())
        print(f"promotion: {promotion} -> {promoted}", flush=True)
        if promoted:
            run_stage("grid", grid_jobs(promoted), args.workers, table)
            run_stage("pair", pair_jobs(promoted, load_runs()), args.workers, table)
    summarize()


if __name__ == "__main__":
    main()
