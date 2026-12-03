# FaceVitals: Contactless Heart Rate from Face Video

A five-stage **remote photoplethysmography (rPPG)** pipeline that recovers the pulse waveform and heart rate from an ordinary RGB face video. No contact sensor is needed. Built for the **IEEE Signal Processing Cup (FaceVitals)**.

It combines classical signal processing (landmark ROIs, POS projection, spectral quality gating, Kalman tracking) with a physics-informed temporal convolutional network trained against contact PPG.

## Results (UBFC-rPPG)

| Setup | MAE (bpm) | RMSE (bpm) | Pearson r |
|:--|--:|--:|--:|
| Stage 4 TCN, Dataset 2, 10 held-out subjects | 0.57 | 1.00 | 0.957 |
| **+ Stage 5 quality-gated Kalman tracker** | **0.55** | **0.92** | **0.964** |
| Cross-dataset: trained on Dataset 2, tested on Dataset 1 (8 clips) | 7.83 | 11.08 | 0.49 |

The Kalman tracker helps most on the hardest clip: subject 14's MAE drops from 1.76 to 1.48 bpm and its r rises from 0.77 to 0.83.

Cross-dataset generalisation is the open problem. Half of the Dataset 1 clips are within about 1 bpm. The rest, including the after-exercise clip, are off by 6–26 bpm.

**Stage 4 loss ablation** (3 validation subjects):

| Loss | MAE | RMSE | r |
|:--|--:|--:|--:|
| Supervised Pearson (zero lag) | 0.56 | 0.81 | 0.983 |
| Pearson, PTT lag-aligned (±3 samples) | 0.70 | 1.07 | 0.978 |
| Pearson + SiNC bandwidth | 0.56 | 0.82 | 0.986 |
| Pearson + SiNC bandwidth + sparsity | 0.56 | 0.83 | 0.986 |
| + physics ODE | 0.56 | 0.82 | 0.986 |
| + motion decorrelation (full composite) | 0.56 | 0.83 | 0.986 |
| + HR-anchored spectral target | 0.85 | 1.51 | 0.958 |

Unsupervised spectral (SiNC) terms slightly improve correlation. Lag alignment and an HR-anchored spectral target hurt. Raw results are in [`data/`](data/).

## Pipeline

```
RGB video
  │
  ├─ Stage 1  Geometric optical front end          stage1.py
  │           MediaPipe Face Landmarker → 7 skin ROIs, 15 % inward erosion,
  │           specular-highlight rejection → per-frame mean RGB + nose-tip track
  │
  ├─ Stage 2  Local POS preprocessing               stage2.py
  │           cubic-spline resampling to 30 Hz, AC/DC normalisation,
  │           Plane-Orthogonal-to-Skin pulse per ROI → 28 channels (7 ROIs × R,G,B,POS)
  │
  ├─ Stage 3  Spectral–spatial gate                 stage3.py
  │           10 s Hann periodogram per ROI, spectral purity in 0.7–3.0 Hz,
  │           softmax weights that down-rank masked, bearded or moving regions
  │
  ├─ Stage 4  Physics-grounded causal TCN           stage4.py, losses.py
  │           8 dilated causal conv blocks, trained on contact PPG with a
  │           multi-task loss (Pearson, SiNC bandwidth/sparsity, ODE, motion)
  │
  └─ Stage 5  Quality-gated Kalman tracker          stage5.py
              4096-pt FFT + parabolic peak interpolation, spectral SQI,
              2-state [HR, dHR/dt] Kalman filter whose measurement noise
              grows as signal quality drops → smooth, robust heart rate
```

## Setup

```bash
git clone https://github.com/Mukund1243/facevitals-rppg.git
cd facevitals-rppg
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install torch          # Stage 4 and 5
```

The MediaPipe model is included at `models/face_landmarker.task`.

**Data:** the pipeline expects the [UBFC-rPPG](https://sites.google.com/view/ybenezeth/ubfcrppg) dataset, which is not redistributed here.
- Edit the `DRIVE` / `DRIVE_1` paths at the top of `stage4.py` to point at `DATASET_2` and `DATASET_1`.
- For the single-subject demo, place the video at `subject3/vid.avi`.

## Usage

```bash
python stage1.py           # ROI extraction       → subject3/stage1_roi.npz
python stage2.py           # POS preprocessing    → subject3/stage2_pos.npz
python stage3.py           # spectral gating      → subject3/stage3_gated.npz
python stage4.py           # train the TCN on UBFC Dataset 2
python stage5.py           # Kalman tracking + evaluation
python ablation_stage4.py  # loss ablation
```

`subject3/roi_preview/` shows the ROI masks drawn on sample frames.

## Repository layout

| path | contents |
|:--|:--|
| `stage1.py` … `stage5.py` | the five pipeline stages |
| `losses.py` | composite multi-task loss (Pearson, SiNC, ODE, motion, spectral target) |
| `ablation_stage4.py` | systematic loss ablation |
| `data/` | trained checkpoints (`*.pt`) and result JSONs |
| `docs/` | Stage 1 project summary (PDF) and its generator |
| `subject3/` | cached intermediate outputs and ROI previews for one subject |

## References

- W. Wang, A. C. den Brinker, S. Stuijk, G. de Haan. *Algorithmic Principles of Remote PPG.* IEEE TBME, 2017 (POS).
- J. Speth, N. Vance, P. Flynn, A. Czajka. *Non-Contrastive Unsupervised Learning of Physiological Signals from Video.* CVPR 2023 (SiNC).
- S. Bobbia, R. Macwan, Y. Benezeth, A. Mansouri, J. Dubois. *Unsupervised skin tissue segmentation for remote photoplethysmography.* Pattern Recognition Letters, 2019 (UBFC-rPPG).
