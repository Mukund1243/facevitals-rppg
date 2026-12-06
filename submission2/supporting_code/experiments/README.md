# Experiments: TCN constraint study (Phase 1)

Each folder answers one question. Run everything from the repo root with `.venv/bin/python -m ...`.
The original `stage1-5.py` files and `data/stage4_all50.pt` are imported, never modified.

| Folder | Question | Command |
|---|---|---|
| `common/` | shared code: paths, clip discovery, extraction, splits, training, losses, metrics | - |
| `splits/` | subject-wise train/val/test split (`splits_v1.json`) | `-m experiments.common.splits` |
| `e01_baseline_constraints/` | how does the deployed TCN degrade under each constraint? | `-m experiments.e01_baseline_constraints.run` |
| `e02_per_constraint/` | does retraining with constraint data, or another loss, fix it? | `-m experiments.e02_per_constraint.run --constraints C1_lowlight C7_masked` |
| `e02b_no_pearson/` | does training WITHOUT the Pearson loss work? (no: keep Pearson) | `-m experiments.e02b_no_pearson.run` |
| `e03_combined/` | can ONE model trained on UBFC + all constraints + PURE match the E2 specialists? Pass = within the specialists' MAE on C1 (14.2), C4c (3.7), C7 (1.7), clean UBFC <= ~0.7, PURE test (09-10) near the previous model (0.40) | `caffeinate -i .venv/bin/python -m experiments.e03_combined.run` |
| `e04_loss_sweep/` | which loss combination is best for the combined TCN? Screen → weight grid → pair; winner's best-val seed = FINAL model | `caffeinate -i .venv/bin/python -m experiments.e04_loss_sweep.run --workers 2` |
| `e05b_kalman/` | is the stage-5 Kalman tracker important; which output post-processing to ship? (chosen on val) | `-m experiments.e05b_kalman.run` |
| `e05_final_compare/` | final model vs previous model, POS and specialists on every test set; CPU cost | `-m experiments.e05_final_compare.run` |
| `e06_srmc/` | how do our models do on the organiser's clinical phone videos (SRMC, one spot PR per clip), and does training on them help (5-fold CV by person)? | `-m experiments.e06_srmc.run labels\|extract\|evaluate`, then `-m experiments.e06_srmc.train_srmc` |
| `report/` | PDF reports: interim (`build_report`) and Phase-1 final (`build_final_report`) | `-m experiments.report.build_final_report` |
| `tests/` | plain assert checks | `.venv/bin/python experiments/tests/<file>.py` |

Feature extraction (one drive job at a time):

```bash
caffeinate -i .venv/bin/python -m experiments.common.extract --conditions C1_lowlight C7_masked
caffeinate -i .venv/bin/python -m experiments.common.extract --dataset pure
```

Features and checkpoints go to `experiments/_cache/` (git-ignored, about 1 MB per clip) and are
copied to `/Volumes/My Passport/EXPERIMENTS/` with `--backup`.

Test set: the 10 UBFC Dataset-2 subjects that `stage4_all50.pt` never trained on. Every
constraint version of a subject stays in that subject's split. Epochs are chosen on val only.
