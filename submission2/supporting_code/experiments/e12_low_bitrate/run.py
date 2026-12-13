"""E12: a route for low-bitrate video (<= 500 kbps H.264), added AFTER the C5 test (E9) failed its bar.

Why: at 400 kbps x264 deletes most of the colour-difference pulse that POS and the TCN's POS input
rely on (diagnosis on subject3, Dec 6). Question: what is the best estimator for those streams?

Low-bitrate conditions (all H.264 400 kbps): C4_compression (30 fps), C5_lowfps_10_skip,
C5_lowfps_10_avg, C4C5_lowres_lowfps. Data are the cached features only (no drive).

Candidates (each scored raw and with the stage-5 Kalman tracker):
  final         the deployed final TCN, unchanged
  mix_ft        final TCN fine-tuned on its own training mix + PURE 01-07 low-bitrate clips
  lowbr_ft      final TCN fine-tuned on low-bitrate clips only (UBFC train C4c + PURE 01-07 x 4 sets)
                (both: final loss, AdamW lr 3e-4, cosine 40 epochs, patience 8, seeds 0-2)
  <method>/<combine>  7 training-free methods x 2 region combinations (experiments/common/classical.py)

Selection (fixed before any test number is looked at): every choice is made on VAL only,
  val = UBFC val subjects + PURE 08, the 4 low-bitrate sets as 8 groups, score = geometric mean of
  the per-group clip-mean MAE (as train.val_mae). The epoch is chosen on that score; a seeded
  variant's score is its 3-seed mean and its deployed checkpoint is its best-val seed (as E4).
  The route = the candidate output with the lowest val score. The test sets are then scored once.
Test: UBFC test subjects (the E9 subjects) + PURE 09-10, each low-bitrate set.
Bar (E9's, unchanged; applied post hoc to the route): C5 skip, MAE <= 6, r >= 0.7, beats POS.

Run: caffeinate -i .venv/bin/python -m experiments.e12_low_bitrate.run --train mix_ft   (one per variant)
     .venv/bin/python -m experiments.e12_low_bitrate.run --evaluate
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiments.common import classical, datasets, evaluate, io, paths, splits
from experiments.common.train import TrainConfig, train_model
from experiments.e02_per_constraint.run import data_fingerprint
from experiments.e03_combined.run import split_items
from experiments.e10_cross_dataset.run import FINAL_LOSS, check_final_loss, read_jsonl

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CKPTS = paths.CHECKPOINTS / "e12_low_bitrate"
FINAL = paths.REPO / "data" / "stage4_final.pt"
CONDITIONS = ("C4_compression", "C5_lowfps_10_skip", "C5_lowfps_10_avg", "C4C5_lowres_lowfps")
VARIANTS = ("mix_ft", "lowbr_ft")
SEEDS = (0, 1, 2)
OUTPUTS = {"raw": "tcn", "kf": "tcn_kf"}
BAR = {"group": "ubfc:C5_lowfps_10_skip", "mae_max": 6.0, "r_min": 0.7}


def ft_config(seed: int) -> TrainConfig:
    return TrainConfig(loss=FINAL_LOSS, seed=seed, lr=3e-4, epochs=40, patience=8)


def low_bitrate_items(split: str, table: dict) -> list[tuple[str, str, Path]]:
    """(group, clip_id, path) for every cached low-bitrate clip of one split, UBFC and PURE."""
    items = []
    for cond in CONDITIONS:
        items += [(f"ubfc:{cond}", c, p) for c, s, p in datasets.cached_features(cond)
                  if splits.split_of(s, table) == split]
        folder = paths.FEATURES / "pure" / cond
        if not (folder / "_complete.json").is_file():
            raise SystemExit(f"PURE {cond} features incomplete: {folder}")
        items += [(f"pure:{cond}", p.stem, p) for p in sorted(folder.glob("pure_*.npz"))
                  if not p.name.endswith(".tmp.npz") and splits.split_of(p.stem[:7], table) == split]
    return items


def train_paths(variant: str, table: dict) -> list[Path]:
    low = [p for _, _, p in low_bitrate_items("train", table)]
    if variant == "lowbr_ft":
        return low
    base = [p for _, p in split_items("all", "train", table)]  # the final model's own training mix
    return base + [p for p in low if p not in set(base)]


def check_no_leak(train: list[Path], val: list[Path], table: dict) -> None:
    test = {p for _, _, p in low_bitrate_items("test", table)}
    if test & (set(train) | set(val)):
        raise SystemExit("a test clip is in train/val")


def train_variant(variant: str, table: dict) -> None:
    check_final_loss()
    val_items = low_bitrate_items("val", table)
    train, val = train_paths(variant, table), [p for _, _, p in val_items]
    check_no_leak(train, val, table)
    fingerprint = data_fingerprint(train + val)
    runs_file = RESULTS / f"runs_{variant}.jsonl"
    for seed in SEEDS:
        run_id = f"{variant}__s{seed}"
        if read_jsonl(runs_file).get(run_id, {}).get("data_fingerprint") == fingerprint:
            continue
        record = train_model(train, val, ft_config(seed), CKPTS / f"{run_id}.pt",
                             val_groups=[g for g, _, _ in val_items], init=FINAL)
        record.update({"run_id": run_id, "variant": variant, "seed": seed, "spec": FINAL_LOSS, "git": io.git_hash(),
                       "split_hash": splits.split_hash(), "data_fingerprint": fingerprint, "time": time.time()})
        RESULTS.mkdir(parents=True, exist_ok=True)
        with runs_file.open("a") as fh:
            fh.write(json.dumps(record, default=float) + "\n")
        print(f"{run_id}: epoch {record['best_epoch']}/{record['epochs_run']} val {record['val_mae']:.2f} "
              f"| {record['train_windows']} windows | {record['seconds']:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", choices=VARIANTS)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    table = splits.load()
    if args.train:
        train_variant(args.train, table)
    if args.evaluate:
        from experiments.e12_low_bitrate import score
        score.run(table)


if __name__ == "__main__":
    main()
