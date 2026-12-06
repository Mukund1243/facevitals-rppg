# Multi-face C3 evaluation

Checkpoint: `experiments/_cache/checkpoints/e08_roi_subsets/ubfc_only/seven_regions.pt`

Targets are the 10 UBFC Dataset 2 test subjects, never used to train the checkpoint or to
choose its epoch, loss or output. Bystanders come from the privacy-safe UBFC pool and may
include training subjects; only the target's heart rate is scored as the result.

The target box is taken from `tracks.csv` frame 0. `target_init.json` stores the
pre-composite box and is wrong for the side-by-side and three-face layouts.
Reference BPM is the FFT of the contact PPG, not the oximeter display column.

| Layout | Subject | KF MAE | Raw MAE | r | Center | ID changes | Swaps | Leak | B1 MAE | B2 MAE | FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| moving_bystander | subject14 | 10.97 | 12.38 | 0.478 | 1.000 | 0 | 0 | 0.054 | 2.42 | n/a | 77.3 |
| moving_bystander | subject18 | 2.68 | 3.28 | 0.969 | 1.000 | 0 | 0 | 0.000 | 5.29 | n/a | 74.4 |
| moving_bystander | subject22 | 2.18 | 2.16 | 0.953 | 1.000 | 0 | 0 | 0.000 | 2.30 | n/a | 78.7 |
| moving_bystander | subject3 | 5.52 | 5.62 | 0.482 | 1.000 | 0 | 0 | 0.091 | 1.48 | n/a | 77.1 |
| moving_bystander | subject30 | 2.27 | 2.52 | 0.919 | 1.000 | 0 | 0 | 0.029 | 2.73 | n/a | 74.9 |
| moving_bystander | subject34 | 1.90 | 2.51 | 0.492 | 1.000 | 0 | 0 | 0.000 | 23.67 | n/a | 75.2 |
| moving_bystander | subject36 | 2.43 | 2.60 | 0.957 | 1.000 | 0 | 0 | 0.000 | 2.34 | n/a | 75.5 |
| moving_bystander | subject42 | 1.23 | 1.22 | 0.988 | 1.000 | 0 | 0 | 0.000 | 2.32 | n/a | 71.5 |
| moving_bystander | subject48 | 14.76 | 13.52 | 0.403 | 1.000 | 0 | 0 | 0.350 | 11.11 | n/a | 73.3 |
| moving_bystander | subject8 | 2.45 | 2.56 | 0.302 | 1.000 | 0 | 0 | 0.118 | 1.34 | n/a | 55.7 |
| side_by_side | subject14 | 11.16 | 11.52 | 0.589 | 1.000 | 0 | 0 | 0.038 | 2.11 | n/a | 52.3 |
| side_by_side | subject18 | 2.71 | 2.70 | 0.966 | 1.000 | 0 | 0 | 0.000 | 4.65 | n/a | 64.5 |
| side_by_side | subject22 | 6.32 | 3.67 | 0.277 | 1.000 | 0 | 0 | 0.102 | 0.94 | n/a | 60.0 |
| side_by_side | subject3 | 6.85 | 7.45 | 0.076 | 1.000 | 0 | 0 | 0.062 | 2.39 | n/a | 63.4 |
| side_by_side | subject30 | 3.82 | 2.62 | 0.579 | 1.000 | 0 | 0 | 0.064 | 3.01 | n/a | 63.4 |
| side_by_side | subject34 | 1.82 | 1.82 | 0.449 | 1.000 | 0 | 0 | 0.000 | 21.44 | n/a | 59.9 |
| side_by_side | subject36 | 2.52 | 2.52 | 0.952 | 1.000 | 0 | 0 | 0.000 | 1.83 | n/a | 64.1 |
| side_by_side | subject42 | 1.24 | 1.23 | 0.995 | 1.000 | 0 | 0 | 0.000 | 0.78 | n/a | 64.8 |
| side_by_side | subject48 | 15.40 | 14.43 | -0.171 | 1.000 | 0 | 0 | 0.517 | 8.04 | n/a | 67.3 |
| side_by_side | subject8 | 1.85 | 1.85 | 0.766 | 1.000 | 0 | 0 | 0.031 | 1.56 | n/a | 65.6 |
| three_face | subject14 | 10.92 | 12.09 | 0.669 | 1.000 | 0 | 0 | 0.055 | 2.16 | 2.16 | 47.4 |
| three_face | subject18 | 2.65 | 2.65 | 0.969 | 1.000 | 0 | 0 | 0.000 | 4.46 | 1.52 | 46.7 |
| three_face | subject22 | 6.31 | 3.90 | 0.288 | 1.000 | 0 | 0 | 0.089 | 3.24 | 2.84 | 47.0 |
| three_face | subject3 | 3.51 | 3.36 | 0.768 | 1.000 | 0 | 0 | 0.000 | 2.60 | 3.78 | 46.9 |
| three_face | subject30 | 2.00 | 1.99 | 0.966 | 1.000 | 0 | 0 | 0.000 | 3.45 | 1.96 | 46.1 |
| three_face | subject34 | 1.92 | 1.91 | 0.485 | 1.000 | 0 | 0 | 0.000 | 21.66 | 1.82 | 46.4 |
| three_face | subject36 | 5.41 | 8.42 | 0.575 | 1.000 | 0 | 0 | 0.000 | 1.84 | 3.11 | 47.3 |
| three_face | subject42 | 1.20 | 1.20 | 0.997 | 1.000 | 0 | 0 | 0.000 | 1.30 | 3.41 | 46.9 |
| three_face | subject48 | 13.36 | 13.35 | 0.846 | 1.000 | 0 | 0 | 0.296 | 9.33 | 3.20 | 47.4 |
| three_face | subject8 | 1.76 | 1.76 | 0.825 | 1.000 | 0 | 0 | 0.000 | 1.45 | 2.06 | 47.2 |

## By layout

- `C3_side_by_side`: Kalman MAE 5.37 BPM, raw MAE 4.98 BPM, center-inside 1.000, IoU@0.5 0.000, ID changes 0, swap frames 0, leak 0.081
- `C3_moving_bystander`: Kalman MAE 4.64 BPM, raw MAE 4.84 BPM, center-inside 1.000, IoU@0.5 0.000, ID changes 0, swap frames 0, leak 0.064
- `C3_three_face`: Kalman MAE 4.90 BPM, raw MAE 5.06 BPM, center-inside 1.000, IoU@0.5 0.000, ID changes 0, swap frames 0, leak 0.044

## Overall

- Clips: 30
- Mean Kalman MAE: 4.97 BPM
- Mean raw TCN MAE: 4.96 BPM
- Mean Kalman Pearson r: 0.660
- Mean center-inside: 1.000
- Mean IoU@0.5 recall: 0.000
- Total target ID changes: 0
- Total swap frames: 0
- Mean leak fraction: 0.063

Center-inside is the fair tracking score: the ground-truth box is the pasted
face crop, while the tracker box is the tighter landmark hull inside that crop.
A hull that sits fully inside a larger crop tops out near 0.4 IoU, so IoU@0.5
stays low even when the correct person is tracked on every frame.

A bystander heart rate is emitted only after one track has 11.6 uninterrupted
seconds. Time on screen can add up across several short visits; those visits are
skipped instead of stitching the pulse across the gap.
