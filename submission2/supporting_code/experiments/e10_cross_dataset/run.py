"""E10: cross-dataset test. Train on UBFC only, test on PURE (never seen in training or val).

Question: how well does a TCN trained on UBFC (clean + constraints) carry over to another
dataset, PURE, clean and with the same constraints applied?

Models (the target dataset PURE contributes 0 train and 0 val clips to every one):
  new    UBFC clean + C1/C4c/C4fps/C4res/C7, FINAL loss (Pearson + 0.5 dPearson + 0.1 motion),
         seeds 0-2. This is the final model's recipe minus PURE (e03 "no_pure" data, e04 loss).
  reused, not retrained (their checkpoints already exist):
         e03 no_pure, same data, older loss L1 (seeds 0-2)
         e02 clean-only UBFC, losses L0 / L1 (seeds 0-2): shows what constraint training adds
         previous deployed model (data/stage4_all50.pt, UBFC only)
  in-domain reference: the final model (trained with PURE 01-07) on PURE 09-10 only.

How unseen is PURE? No PURE clip is in any model's train or val set. But the LOSS of the "new"
and "e03" groups was chosen (e04 / e03) on a val set that included PURE 08, among models trained
with PURE 01-07. So PURE 09-10 (subset test_09_10) is the strictly unseen headline; "all" (59
sessions) is reported beside it with that caveat. The e02 clean-only (fixed L0/L1) and the previous
model involved no PURE-informed choice at all.
  POS needs no training: it is the training-free reference on every set.

The epoch of the new runs is chosen on UBFC val only (train.val_mae, per-group geometric mean).
Test sets: every PURE condition folder present under _cache/features/pure/ (clean now; the
constraint folders once extracted), all 60 sessions, plus the 09-10 subset and per PURE task.

Run: caffeinate -i .venv/bin/python -m experiments.e10_cross_dataset.run   (resumes; --summarize)
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import evaluate, io, paths, splits
from experiments.common.train import TrainConfig, train_model
from experiments.e02_per_constraint.run import data_fingerprint
from experiments.e03_combined.run import split_items

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RUNS = RESULTS / "runs.jsonl"
TESTS = RESULTS / "tests.json"
CKPTS = paths.CHECKPOINTS / "e10_cross_dataset"
SEEDS = (0, 1, 2)
FINAL_LOSS = {"base": "pearson", "dpearson": 0.5, "motion": 0.1}
E04_RUNS = sorted((paths.EXPERIMENTS / "e04_loss_sweep" / "results").glob("runs_*.jsonl"))
E03_RUNS = paths.EXPERIMENTS / "e03_combined" / "results" / "runs.jsonl"
E02_RUNS = sorted((paths.EXPERIMENTS / "e02_per_constraint" / "results").glob("runs_w*.jsonl"))
PURE_TASKS = {"01": "steady", "02": "talking", "03": "slow translation", "04": "fast translation",
              "05": "small rotation", "06": "medium rotation"}
PURE_CONDITION_ORDER = ("clean", "C4_low_resolution", "C4_compression", "C4_low_fps",
                        "C5_lowfps_10_skip", "C5_lowfps_10_avg", "C4C5_lowres_lowfps", "C7_masked")
METRICS = ("tcn_mae", "tcn_rmse", "tcn_r", "tcn_kf_mae", "pos_mae", "pos_rmse", "pos_r")


def read_jsonl(files) -> dict[str, dict]:
    out = {}
    for f in files if isinstance(files, list) else [files]:
        if Path(f).is_file():
            for line in Path(f).read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    out[r["run_id"]] = r  # newest wins
    return out


def check_final_loss() -> None:
    """The loss here must be exactly the one the final model was trained with."""
    final = [r for r in read_jsonl(E04_RUNS).values() if r.get("config") == "pair:dpearson+motion"]
    if not final or any(r["spec"] != FINAL_LOSS for r in final):
        raise SystemExit(f"FINAL_LOSS {FINAL_LOSS} does not match the e04 winner's spec")


def models() -> list[dict]:
    """Every UBFC-only model tested on PURE: group label, seed, checkpoint, training record."""
    e03, e02 = read_jsonl(E03_RUNS), read_jsonl(E02_RUNS)
    out = [{"group": "UBFC+constraints, final loss (new)", "seed": s,
            "ckpt": CKPTS / f"ubfc_constraints__final_loss__s{s}.pt", "run": f"new__s{s}"} for s in SEEDS]
    out += [{"group": "UBFC+constraints, loss L1 (e03, reused)", "seed": s,
             "ckpt": paths.CHECKPOINTS / "e03_combined" / f"no_pure__L1_deployed__s{s}.pt",
             "run": f"no_pure__L1_deployed__s{s}", "record": e03.get(f"no_pure__L1_deployed__s{s}")} for s in SEEDS]
    for loss in ("L0_pearson", "L1_deployed"):
        out += [{"group": f"UBFC clean only, loss {loss.split('_')[0]} (e02, reused)", "seed": s,
                 "ckpt": paths.CHECKPOINTS / "e02" / f"clean__none__{loss}__s{s}.pt",
                 "run": f"clean__none__{loss}__s{s}", "record": e02.get(f"clean__none__{loss}__s{s}")} for s in SEEDS]
    out.append({"group": "previous deployed model (UBFC only)", "seed": None, "ckpt": paths.EXISTING_TCN,
                "run": "previous"})
    out.append({"group": "in-domain: final model (trained with PURE 01-07)", "seed": None,
                "ckpt": paths.REPO / "data" / "stage4_final.pt", "run": "final_in_domain", "in_domain": True})
    return out


def train_new(table: dict) -> None:
    train, val = split_items("no_pure", "train", table), split_items("no_pure", "val", table)
    if any(g.startswith("pure") for g, _ in train + val):
        raise SystemExit("PURE leaked into the UBFC-only training/val set")
    fingerprint = data_fingerprint([p for _, p in train + val])
    e03 = read_jsonl(E03_RUNS)
    if fingerprint != e03["no_pure__L1_deployed__s0"]["data_fingerprint"]:
        raise SystemExit("training data differs from e03 no_pure: the L1 comparison would not be like for like")
    done = read_jsonl(RUNS)
    for seed in SEEDS:
        run_id = f"new__s{seed}"
        if done.get(run_id, {}).get("data_fingerprint") == fingerprint:
            continue
        record = train_model([p for _, p in train], [p for _, p in val], TrainConfig(loss=FINAL_LOSS, seed=seed),
                             CKPTS / f"ubfc_constraints__final_loss__s{seed}.pt", val_groups=[g for g, _ in val])
        record.update({"run_id": run_id, "seed": seed, "spec": FINAL_LOSS, "git": io.git_hash(),
                       "split_hash": splits.split_hash(), "data_fingerprint": fingerprint, "time": time.time()})
        RESULTS.mkdir(parents=True, exist_ok=True)
        with RUNS.open("a") as fh:
            fh.write(json.dumps(record, default=float) + "\n")
        print(f"{run_id}: epoch {record['best_epoch']}/{record['epochs_run']} UBFC val {record['val_mae']:.2f} "
              f"| {record['seconds']:.0f}s", flush=True)


def pure_sets() -> dict[str, list[tuple[str, Path]]]:
    """condition -> [(clip_id, path)] for every complete PURE feature folder."""
    out = {}
    for condition in PURE_CONDITION_ORDER:
        folder = paths.FEATURES / "pure" / condition
        if (folder / "_complete.json").is_file():
            out[condition] = [(p.stem, p) for p in sorted(folder.glob("pure_*.npz")) if not p.name.endswith(".tmp.npz")]
    return out


def subsets(clips: list[dict]) -> dict[str, list[dict]]:
    """all sessions, persons 09-10 (the in-domain test split), and each PURE task."""
    out = {"all": clips, "test_09_10": [c for c in clips if c["clip_id"][5:7] in ("09", "10")]}
    for task, name in PURE_TASKS.items():
        out[f"task_{task}_{name.replace(' ', '_')}"] = [c for c in clips if c["clip_id"].endswith(f"-{task}")]
    return out


def summarize_clips(clips: list[dict]) -> dict:
    rows = [w for c in clips for w in c["windows"]]
    return evaluate.summarize_set([c["summary"] for c in clips], rows) if clips else {}


def test_model(model: dict, sets: dict, cache: dict) -> None:
    key = model["run"]
    if not model["ckpt"].is_file():
        print(f"skip {key}: no checkpoint {model['ckpt']}", flush=True)
        if cache.pop(key, None) is not None:
            io.write_json(TESTS, cache)
        return
    net, device = None, None
    for condition, items in sets.items():
        if not items:
            print(f"skip {key} on {condition}: no clips", flush=True)
            continue
        ids = [c for c, _ in items]
        # a retrained checkpoint or re-extracted folder must be re-tested, not served from the cache
        stamp = [model["ckpt"].stat().st_mtime_ns,
                 (paths.FEATURES / "pure" / condition / "_complete.json").stat().st_mtime_ns]
        entry = cache.get(key, {}).get(condition, {})
        if entry.get("clip_ids") == ids and entry.get("stamp") == stamp:
            continue
        if net is None:
            net, device = evaluate.load_tcn(model["ckpt"])
        clips = []
        for clip_id, path in items:
            summary, rows = evaluate.evaluate_clip(net, device, evaluate.load_features(path))
            clips.append({"clip_id": clip_id, "summary": summary, "windows": rows})
        result = {name: summarize_clips(sub) for name, sub in subsets(clips).items()}
        cache.setdefault(key, {})[condition] = {
            "clip_ids": ids, "stamp": stamp, "sets": result,
            "per_clip": {c["clip_id"]: {k: c["summary"][k] for k in ("tcn_mae", "tcn_kf_mae", "pos_mae")} for c in clips}}
        io.write_json(TESTS, cache)
        s = result["all"]
        print(f"tested {key} on PURE {condition}: TCN MAE {s['tcn_mae']:.2f} r {s['tcn_r']:.2f} | POS {s['pos_mae']:.2f}",
              flush=True)


def aggregate(cache: dict) -> list[dict]:
    rows = []
    groups = {}
    for m in models():
        if m["run"] in cache:
            groups.setdefault(m["group"], []).append(m)
    for group, members in groups.items():
        conditions = cache[members[0]["run"]].keys()
        for condition in conditions:
            for subset in cache[members[0]["run"]][condition]["sets"]:
                vals = [cache[m["run"]][condition]["sets"][subset] for m in members if condition in cache[m["run"]]]
                row = {"model": group, "seeds": len(vals), "condition": condition, "subset": subset,
                       "clips": vals[0].get("clips", 0)}
                for k in METRICS:
                    v = [x.get(k, np.nan) for x in vals]
                    row[k], row[f"{k}_sd"] = float(np.mean(v)), float(np.std(v))
                rows.append(row)
    return rows


def curve_runs() -> list[tuple[str, dict]]:
    """(group, training record) for every model whose per-epoch history exists."""
    out = [("UBFC+constraints, final loss (new)", r) for r in read_jsonl(RUNS).values()]
    # e02 records kept only their last epoch, so only full histories are drawn
    out += [(m["group"], m["record"]) for m in models()
            if m.get("record") and len(m["record"]["history"]) == m["record"]["epochs_run"]]
    return out


def plot_curves() -> None:
    runs = curve_runs()
    groups = list(dict.fromkeys(g for g, _ in runs))
    fig, axes = plt.subplots(2, len(groups), figsize=(4.2 * len(groups), 6), squeeze=False)
    for j, group in enumerate(groups):
        for _, r in [x for x in runs if x[0] == group]:
            h = r["history"]
            ep = [e["epoch"] for e in h]
            seed = r.get("seed", r["run_id"][-1])
            axes[0, j].plot(ep, [e["train_loss"] for e in h], label=f"seed {seed}")
            axes[1, j].plot(ep, [e["val_mae"] for e in h])
            axes[1, j].axvline(r["best_epoch"], ls=":", lw=0.8, color=axes[1, j].lines[-1].get_color())
        axes[0, j].set_title(group, fontsize=8)
        axes[0, j].set_ylabel("train loss")
        axes[1, j].set_ylabel("UBFC val MAE (BPM, geo-mean)" if "constraints" in group else "UBFC val MAE (BPM)")
        axes[1, j].set_xlabel("epoch (dotted = chosen on UBFC val)")
        axes[0, j].legend(fontsize=7)
    fig.suptitle("E10: training on UBFC only (no PURE clip in train/val); losses differ per group, so compare shapes, not levels",
                 fontsize=9)
    fig.tight_layout()
    (RESULTS).mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "loss_curves.png", dpi=170)
    plt.close(fig)


def curve_table() -> list[dict]:
    rows = []
    for group, r in curve_runs():
        h = r["history"]
        cfg = r.get("config")
        loss = r.get("spec") or (cfg.get("loss") if isinstance(cfg, dict) else r.get("loss"))
        rows.append({"model": group, "run": r["run_id"], "loss": json.dumps(loss),
                     "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"],
                     "train_loss_epoch1": h[0]["train_loss"], "train_loss_best": h[r["best_epoch"] - 1]["train_loss"],
                     "train_loss_last": h[-1]["train_loss"], "val_mae_best": r["val_mae"]})
    return rows


def summarize() -> None:
    cache = json.loads(TESTS.read_text()) if TESTS.is_file() else {}
    rows = aggregate(cache)
    io.write_csv(RESULTS / "summary.csv", rows)
    io.write_csv(RESULTS / "loss_curves.csv", curve_table())
    plot_curves()
    print(f"{'model':52s} {'condition':20s} {'subset':10s} {'n':>3s} {'TCN MAE':>12s} {'RMSE':>7s} {'r':>5s} {'POS MAE':>8s}")
    for r in rows:
        if r["subset"] in ("all", "test_09_10"):
            print(f"{r['model']:52s} {r['condition']:20s} {r['subset']:10s} {r['clips']:3d} "
                  f"{r['tcn_mae']:6.2f}±{r['tcn_mae_sd']:4.2f} {r['tcn_rmse']:7.2f} {r['tcn_r']:5.2f} {r['pos_mae']:8.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summarize", action="store_true", help="only rebuild tables/figures from saved results")
    parser.add_argument("--no-train", action="store_true", help="test existing checkpoints only")
    args = parser.parse_args()
    if not args.summarize:
        check_final_loss()
        table = splits.load()
        if not args.no_train:
            train_new(table)
        sets = pure_sets()
        if "clean" not in sets:
            raise SystemExit("clean PURE features missing")
        cache = json.loads(TESTS.read_text()) if TESTS.is_file() else {}
        for m in models():
            usable = {c: (items if not m.get("in_domain") else
                          [x for x in items if splits.split_of(x[0][:7], table) == "test"])
                      for c, items in sets.items()}
            test_model(m, usable, cache)
    summarize()


if __name__ == "__main__":
    main()
