# Experiments: TCN constraint study (Phase 1)

Each folder answers one question. Only the folders behind the reported results are shipped here.
Run everything from `supporting_code/` with `python -m ...` (the paths below are relative to it).
The stage modules (`stage1.py`-`stage5.py`) and `data/stage4_all50.pt` are imported, never modified.

| Folder | Question | Command |
|---|---|---|
| `common/` | shared code: paths, clip discovery, extraction, splits, training, losses, metrics | - |
| `splits/` | subject-wise train/val/test split (`splits_v1.json`) | `-m experiments.common.splits` |
| `e02_per_constraint/` | does retraining with constraint data, or another loss, fix each constraint? (constraint specialists) | `-m experiments.e02_per_constraint.run --constraints C1_lowlight C7_masked` |
| `e03_combined/` | can ONE model trained on UBFC + all constraints + PURE match the specialists? | `caffeinate -i python -m experiments.e03_combined.run` |
| `e04_loss_sweep/` | which loss combination is best for the combined TCN? Screen, weight grid, pair; the winner's best-val seed = FINAL model | `caffeinate -i python -m experiments.e04_loss_sweep.run --workers 2` |
| `e05b_kalman/` | is the stage-5 Kalman tracker important; which output post-processing to ship? (chosen on val) | `-m experiments.e05b_kalman.run` |
| `e05_final_compare/` | final model vs previous model, POS and specialists on every test set; CPU cost | `-m experiments.e05_final_compare.run` |
| `e09_c5/` | C5 (<= 10 fps and <= 500 kbps together) on held-out subjects, with a pass bar fixed before the test | `-m experiments.e09_c5.run` |
| `e10_cross_dataset/` | does a model trained on UBFC only carry over to PURE, clean and constrained? | `-m experiments.e10_cross_dataset.run` |
| `e12_low_bitrate/` | after C5 failed its bar: which estimator is best for <= 500 kbps H.264 streams? | `-m experiments.e12_low_bitrate.run` |

Feature extraction (one drive job at a time):

```bash
caffeinate -i python -m experiments.common.extract --conditions C1_lowlight C7_masked
caffeinate -i python -m experiments.common.extract --dataset pure
```

Features and checkpoints go to `experiments/_cache/` (git-ignored, about 1 MB per clip) and are
copied to `/Volumes/My Passport/EXPERIMENTS/` with `--backup`.

Test set: the 10 UBFC Dataset-2 subjects that `stage4_all50.pt` never trained on. Every
constraint version of a subject stays in that subject's split. Epochs are chosen on val only.
