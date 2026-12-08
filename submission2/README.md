# Team Sinister Six: Round 1 code submission (IEEE SP Cup 2027, heart rate from RGB facial video)

Technical report: `Round1_Report_Team_Sinister_Six.pdf`. Presentation slides: `Round1_Presentation_Team_Sinister_Six.pdf`. Demo video: `Round1_Demo_Video_Team_Sinister_Six.mp4`.

## What is in here

| Folder | Content |
|---|---|
| `Round1_Baseline/` | Base pipeline, no constraint (official Round-1 package) |
| `Round1_LowResolution_C4/` | C4: 320x240 detail; tiers `Compressed/` (400 kbps) and `LowFrameRate/` (~7.8 fps) |
| `Round1_LowBandwidth_C5/` | C5: <= 10 fps and <= 500 kbps together (status: **partial**); tiers `FrameAverage/`, `NativeQVGA/` |
| `Round1_MultiPerson_C3/` | C3: designated target among bystanders; tiers `SideBySide/`, `MovingBystander/` |
| `Round1_Masked_C7/` | C7: lower-face mask |
| `supporting_code/` | everything that is not a package: the model files (`data/stage4_final.pt`, see `data/MODEL_CARD.md`; `data/stage4_all50.pt`, the previous model, kept only as a comparison baseline; `models/face_landmarker.task`, Google MediaPipe, Apache 2.0), the stage modules used for training (`stage1.py`-`stage5.py`, `losses.py`), the C3 tracker modules (`multiface_constraint/`), dataset generators (`build_constraints.py`, `scripts/`), training and evaluation (`experiments/`) and `tests/` |

Every package folder holds the official file set, including `process_round1.py`: one self-contained Python script with the whole pipeline (Stages 1-5 and the C3 multi-face tracker). All copies are the same script; only its `CONFIG` block (condition, constraint, description, and for some packages `params` or `multi_face`) differs, and the test checks this. Each top-level constraint folder also has `results/` (the whole test set for that condition; tier sub-folders share their parent's) and `dataset_creation/` (Baseline has `results/` only) (how the test clips were made: command, parameters, seed, encoder, verbatim code, per-clip measurements).

## Naming

| Name | Where it comes from |
|---|---|
| `Round1_Baseline/`, `Round1_Baseline_None.mat`, `process_round1`, `target_video.mp4`, `reference_signal.csv`, `processed_output.csv` | official document, section 1.2 (Round 1 files) |
| `.mat` variables `facial_video, roi_data, reference_signal, processed_signal, metrics, params` | official |
| `RoundX_Condition_Constraint.mat`; conditions Baseline, LowResolution, LowBandwidth; tags C1-C7 / None | official |
| `Round1_LowResolution_C4/`, `Round1_LowBandwidth_C5/` | the document defines no Round-1 constraint folders; we apply its naming rule with its own condition words |
| `MultiPerson` (C3), `Masked` (C7), tier names (`Compressed`, `LowFrameRate`, ...) | ours: the document gives no condition word for them |
| `results/per_subject/<dataset>/Subject{ID}_Unknown_{Condition}_HR.csv` (Baseline: under `results/controlled/` and `results/uncontrolled/`; C4 uses the tag `LowRes`; C3 has per-clip results in `results/heldout_targets/c3_per_clip.csv` instead) | the document's recommended `Subject{ID}_{SkinTone}_{Condition}_{Parameter}` (UBFC records no skin type, hence Unknown) |

## One model

All packages use the same trained model, `supporting_code/data/stage4_final.pt`. It was trained on clean and constraint clips together. The constraint-specific parts are in the front end: the multi-face tracker (C3), the Stage-3 gate that re-weights toward exposed regions (C7), and the frame clock for low frame rates (C5).

## Results (held-out test subjects; final model, raw output)

| Set | clips | MAE (BPM) | RMSE | Pearson r | Bland-Altman bias [95% LoA] |
|---|---|---|---|---|---|
| UBFC-rPPG clean | 10 | 0.72 | 1.41 | 0.993 | 0.20 [-3.40, 3.80] |
| PURE | 12 | 0.28 | 0.41 | 0.999 | -0.03 [-1.15, 1.09] |
| C4 320x240 | 10 | 1.14 | 1.92 | 0.989 | 0.27 [-4.25, 4.78] |
| C4 400 kbps | 7 | 4.73 | 8.11 | 0.848 | 0.20 [-18.36, 18.76] |
| C4 ~7.8 fps | 7 | 5.14 | 9.13 | 0.799 | 0.53 [-21.49, 22.54] |
| C7 mask | 10 | 2.28 | 5.04 | 0.868 | -0.14 [-16.18, 15.89] |
| UBFC-Phys rest (unseen dataset) | 3 | 5.83 | 9.02 | 0.811 | 0.68 [-20.99, 22.34] |
| C5 frame skip | 10 | 11.56 | 17.23 | 0.418 | 0.17 [-36.31, 36.64] |
| C5 frame average | 10 | 7.94 | 12.69 | 0.619 | 1.32 [-26.84, 29.48] |
| C5 native 320x240 | 10 | 12.64 | 16.73 | 0.367 | 4.07 [-32.54, 40.68] |
| C3 multi-person (held-out targets) | 30 | 5.76 | 7.89 | 0.893 | 0.40 [-17.51, 18.32] |

C3 is scored as the multi-face pipeline's raw output for the designated target (r and Bland-Altman pooled over 1,631 windows); with the Kalman tracker the MAE is 5.20 BPM. Inside the three C3 packages, `metrics` and `processed_signal.window_hr_bpm` (and `hr_bpm` in `processed_output.csv`) hold the Kalman-tracked output; the raw output is in `metrics.raw`, `processed_signal.raw_window_hr_bpm` and the `raw_hr_bpm` column. Identity switches: 0; mean bystander leak fraction 0.072. Uncontrolled hospital data (organiser's SRMC set, aggregate only) is in `Round1_Baseline/results/uncontrolled/`.

C5 pass bar, fixed before the test: skip tier MAE <= 6.0 BPM, r >= 0.7, and better than POS. Result: MAE 11.56, r 0.418, POS 42.88: **not passed**.

## Run

```bash
pip install -r requirements.txt          # plus ffmpeg/ffprobe on PATH
python Round1_Baseline/process_round1.py  # any package: regenerates its files from its own video
python supporting_code/tests/test_packages.py   # names, files, .mat variables, hashes, metrics, identical scripts
```

Regenerating the constraint test sets, the features, training and the full evaluation needs the UBFC-rPPG / PURE / UBFC-Phys data (set `FACEVITALS_DATA` to their root). Run those scripts from the submission root (paths start with `supporting_code/`); the exact commands are in each `dataset_creation/README.md` and `supporting_code/data/MODEL_CARD.md`.

## Data, ethics and licences

- Public datasets: UBFC-rPPG, PURE, UBFC-Phys, used under their terms. The packages show three UBFC-rPPG participants because the document asks for `target_video.mp4`: Dataset 2 subject3 (the target in every package, a held-out test subject) and, in the C3 videos only, the bystanders Dataset 2 subject20 and Dataset 1 8-gt. In `SideBySide/` and `MovingBystander/` only subject20 is on screen; their `sidecar.json` and `bystander_reference.csv` still list 8-gt from the build, but its columns are unused (`b2_present` is 0 in `tracks.csv`). UBFC subjects 21 and 27, whose images may not be published, appear in no video or image.
- Organiser's Sri Ramachandra (SRMC) data: aggregate metrics only (no video, IDs or names), under the team's data agreement.
- No data were collected from human participants by the team.

## Deviations from the document, stated openly

- `facial_video` links `target_video.mp4` by SHA-256 and per-frame times instead of embedding raw frames (about 1.7 GB per minute of VGA video).
- UBFC-rPPG is 640x480 at ~30 fps, below the 1280x720 Task-1 baseline; illuminance, distance, Fitzpatrick type and age are not recorded by the dataset (`params` says so).
- Constraint clips were simulated in Python (OpenCV, ffmpeg) following the document's MATLAB recipes. C4 downsamples from VGA (INTER_AREA) because no HD source exists.

