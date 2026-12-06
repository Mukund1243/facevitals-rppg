# Multi-face C3 evaluation

Checkpoint: `experiments/_cache/checkpoints/e04_loss_sweep/pair:dpearson+motion__s1.pt`

Targets are the 10 UBFC Dataset 2 test subjects, never used to train the checkpoint or to
choose its epoch, loss or output. Bystanders come from the privacy-safe UBFC pool and may
include training subjects; only the target's heart rate is scored as the result.

The target box is taken from `tracks.csv` frame 0. `target_init.json` stores the
pre-composite box and is wrong for the side-by-side and three-face layouts.
Reference BPM is the FFT of the contact PPG, not the oximeter display column.

| Layout | Subject | KF MAE | Raw MAE | r | Center | ID changes | Swaps | Leak | B1 MAE | B2 MAE | FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| moving_bystander | subject14 | 11.24 | 13.06 | 0.221 | 1.000 | 0 | 0 | 0.081 | 2.90 | n/a | 73.0 |
| moving_bystander | subject18 | 10.13 | 9.75 | 0.403 | 1.000 | 0 | 0 | 0.209 | 6.29 | n/a | 80.3 |
| moving_bystander | subject22 | 2.01 | 2.94 | 0.957 | 1.000 | 0 | 0 | 0.000 | 0.77 | n/a | 81.8 |
| moving_bystander | subject3 | 4.34 | 3.06 | 0.498 | 1.000 | 0 | 0 | 0.091 | 1.57 | n/a | 83.5 |
| moving_bystander | subject30 | 4.20 | 4.31 | 0.629 | 1.000 | 0 | 0 | 0.029 | 2.58 | n/a | 81.5 |
| moving_bystander | subject34 | 3.58 | 4.19 | -0.095 | 1.000 | 0 | 0 | 0.024 | 20.80 | n/a | 80.8 |
| moving_bystander | subject36 | 2.85 | 3.31 | 0.934 | 1.000 | 0 | 0 | 0.000 | 2.31 | n/a | 73.3 |
| moving_bystander | subject42 | 1.24 | 1.24 | 0.982 | 1.000 | 0 | 0 | 0.000 | 0.65 | n/a | 76.2 |
| moving_bystander | subject48 | 13.86 | 14.13 | 0.788 | 1.000 | 0 | 0 | 0.375 | 11.32 | n/a | 81.9 |
| moving_bystander | subject8 | 1.89 | 2.55 | 0.771 | 1.000 | 0 | 0 | 0.000 | 1.11 | n/a | 76.1 |
| side_by_side | subject14 | 12.60 | 14.42 | 0.432 | 1.000 | 0 | 0 | 0.132 | 2.82 | n/a | 52.8 |
| side_by_side | subject18 | 2.76 | 6.35 | 0.946 | 1.000 | 0 | 0 | 0.000 | 5.13 | n/a | 51.5 |
| side_by_side | subject22 | 1.79 | 1.80 | 0.966 | 1.000 | 0 | 0 | 0.000 | 1.07 | n/a | 66.8 |
| side_by_side | subject3 | 3.87 | 4.11 | 0.577 | 1.000 | 0 | 0 | 0.000 | 1.86 | n/a | 68.2 |
| side_by_side | subject30 | 3.71 | 3.84 | 0.839 | 1.000 | 0 | 0 | 0.000 | 2.91 | n/a | 66.8 |
| side_by_side | subject34 | 2.00 | 2.88 | 0.444 | 1.000 | 0 | 0 | 0.000 | 21.45 | n/a | 65.0 |
| side_by_side | subject36 | 2.94 | 3.44 | 0.932 | 1.000 | 0 | 0 | 0.000 | 1.72 | n/a | 62.0 |
| side_by_side | subject42 | 1.30 | 1.30 | 0.989 | 1.000 | 0 | 0 | 0.000 | 1.26 | n/a | 60.7 |
| side_by_side | subject48 | 15.78 | 15.37 | -0.196 | 1.000 | 0 | 0 | 0.552 | 7.81 | n/a | 65.9 |
| side_by_side | subject8 | 1.70 | 1.94 | 0.809 | 1.000 | 0 | 0 | 0.000 | 1.58 | n/a | 65.6 |
| three_face | subject14 | 11.78 | 13.66 | 0.515 | 1.000 | 0 | 0 | 0.091 | 2.81 | 2.64 | 46.8 |
| three_face | subject18 | 6.94 | 8.04 | 0.607 | 1.000 | 0 | 0 | 0.161 | 4.24 | 1.42 | 47.1 |
| three_face | subject22 | 1.94 | 2.39 | 0.955 | 1.000 | 0 | 0 | 0.000 | 0.70 | 2.83 | 47.1 |
| three_face | subject3 | 3.38 | 3.06 | 0.773 | 1.000 | 0 | 0 | 0.020 | 2.34 | 5.70 | 47.4 |
| three_face | subject30 | 2.40 | 4.17 | 0.956 | 1.000 | 0 | 0 | 0.000 | 3.09 | 2.06 | 46.9 |
| three_face | subject34 | 2.08 | 3.51 | 0.420 | 1.000 | 0 | 0 | 0.000 | 22.07 | 2.50 | 45.9 |
| three_face | subject36 | 7.12 | 6.10 | 0.846 | 1.000 | 0 | 0 | 0.105 | 1.79 | 3.11 | 46.8 |
| three_face | subject42 | 1.24 | 1.24 | 0.987 | 1.000 | 0 | 0 | 0.000 | 1.62 | 3.19 | 46.4 |
| three_face | subject48 | 13.20 | 13.20 | 0.864 | 1.000 | 0 | 0 | 0.296 | 14.80 | 1.55 | 47.0 |
| three_face | subject8 | 2.22 | 3.60 | 0.661 | 1.000 | 0 | 0 | 0.000 | 1.68 | 1.88 | 46.1 |

## By layout

- `C3_side_by_side`: Kalman MAE 4.85 BPM, raw MAE 5.54 BPM, center-inside 1.000, IoU@0.5 0.000, ID changes 0, swap frames 0, leak 0.068
- `C3_moving_bystander`: Kalman MAE 5.53 BPM, raw MAE 5.85 BPM, center-inside 1.000, IoU@0.5 0.000, ID changes 0, swap frames 0, leak 0.081
- `C3_three_face`: Kalman MAE 5.23 BPM, raw MAE 5.90 BPM, center-inside 1.000, IoU@0.5 0.000, ID changes 0, swap frames 0, leak 0.067

## Overall

- Clips: 30
- Mean Kalman MAE: 5.20 BPM
- Mean raw TCN MAE: 5.76 BPM
- Mean Kalman Pearson r: 0.680
- Mean center-inside: 1.000
- Mean IoU@0.5 recall: 0.000
- Total target ID changes: 0
- Total swap frames: 0
- Mean leak fraction: 0.072

Center-inside is the fair tracking score: the ground-truth box is the pasted
face crop, while the tracker box is the tighter landmark hull inside that crop.
A hull that sits fully inside a larger crop tops out near 0.4 IoU, so IoU@0.5
stays low even when the correct person is tracked on every frame.

A bystander heart rate is emitted only after one track has 11.6 uninterrupted
seconds. Time on screen can add up across several short visits; those visits are
skipped instead of stitching the pulse across the gap.
