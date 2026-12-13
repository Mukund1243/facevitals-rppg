# Multi-face C3 evaluation

Checkpoint: `experiments/_cache/checkpoints/e04_loss_sweep/pair:dpearson+motion__s1.pt`

All nine exported clips use UBFC Dataset 1 subjects 5-gt, 10-gt, and 11-gt.
Those identities are in the training split of this checkpoint, so the BPM errors
below are not a held-out subject test. Tracking, identity switches, and bystander
leakage do not depend on that split. Bystander faces can still be held-out people;
their ids are listed per clip in `c3_summary.json`.

The target box is taken from `tracks.csv` frame 0. `target_init.json` stores the
pre-composite box and is wrong for the side-by-side and three-face layouts.
Reference BPM is the FFT of the contact PPG, not the oximeter display column.

| Layout | Subject | KF MAE | Raw MAE | r | Center | ID changes | Swaps | Leak | B1 MAE | B2 MAE | FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| moving_bystander | 10-gt | 0.81 | 0.81 | 0.970 | 1.000 | 0 | 0 | 0.000 | n/a | n/a | 91.4 |
| moving_bystander | 11-gt | 0.81 | 0.81 | 0.944 | 1.000 | 0 | 0 | 0.000 | 5.50 | n/a | 87.2 |
| moving_bystander | 5-gt | 1.29 | 2.45 | 0.829 | 1.000 | 0 | 0 | 0.000 | 17.79 | n/a | 75.8 |
| side_by_side | 10-gt | 1.07 | 1.07 | 0.928 | 1.000 | 0 | 0 | 0.000 | 5.45 | n/a | 64.7 |
| side_by_side | 11-gt | 1.42 | 2.09 | 0.607 | 1.000 | 0 | 0 | 0.000 | 4.60 | n/a | 64.4 |
| side_by_side | 5-gt | 1.82 | 1.92 | 0.720 | 1.000 | 0 | 0 | 0.021 | 13.88 | n/a | 64.6 |
| three_face | 10-gt | 0.59 | 0.59 | 0.981 | 1.000 | 0 | 0 | 0.000 | 6.80 | 3.32 | 45.4 |
| three_face | 11-gt | 0.88 | 1.06 | 0.915 | 1.000 | 0 | 0 | 0.000 | 4.37 | 8.84 | 45.5 |
| three_face | 5-gt | 1.86 | 2.23 | 0.699 | 1.000 | 0 | 0 | 0.034 | 9.51 | 2.82 | 45.6 |

## By layout

- `C3_side_by_side`: Kalman MAE 1.44 BPM, raw MAE 1.69 BPM, center-inside 1.000, IoU@0.5 0.000, ID changes 0, swap frames 0, leak 0.007
- `C3_moving_bystander`: Kalman MAE 0.97 BPM, raw MAE 1.36 BPM, center-inside 1.000, IoU@0.5 0.000, ID changes 0, swap frames 0, leak 0.000
- `C3_three_face`: Kalman MAE 1.11 BPM, raw MAE 1.29 BPM, center-inside 1.000, IoU@0.5 0.000, ID changes 0, swap frames 0, leak 0.011

## Overall

- Clips: 9
- Mean Kalman MAE: 1.17 BPM
- Mean raw TCN MAE: 1.45 BPM
- Mean Kalman Pearson r: 0.844
- Mean center-inside: 1.000
- Mean IoU@0.5 recall: 0.000
- Total target ID changes: 0
- Total swap frames: 0
- Mean leak fraction: 0.006

Center-inside is the fair tracking score: the ground-truth box is the pasted
face crop, while the tracker box is the tighter landmark hull inside that crop.
A hull that sits fully inside a larger crop tops out near 0.4 IoU, so IoU@0.5
stays low even when the correct person is tracked on every frame.

A bystander heart rate is emitted only after one track has 11.6 uninterrupted
seconds. Time on screen can add up across several short visits; those visits are
skipped instead of stitching the pulse across the gap.
