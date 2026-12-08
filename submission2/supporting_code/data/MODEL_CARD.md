# Trained model: data/stage4_final.pt

One model serves every package (Baseline, C3, C4, C5, C7). There are no per-constraint models.
A low-bitrate fine-tune and 14 training-free methods were tried for <= 500 kbps video after the C5 test
(experiments/e12_low_bitrate) and not adopted: none beat this model on the held-out UBFC subjects.

- sha256: `72839aeabfd582c0dda41d872b7ca305eade9c7f307fa732947581b25a5cc72d`
- Architecture: dilated temporal convolutional network (stage4.PhysicsGroundedTCN), 8 residual blocks,
  receptive field 1023 samples (34 s at 30 Hz), 204,161 parameters. Input: 28 Stage-3 gated channels
  (7 facial ROIs x [normalised R, G, B, POS]). Output: a pulse waveform at 30 Hz.
- Loss: Pearson + 0.5 x derivative-Pearson + 0.1 x motion term (experiments/common/losses_extra.py),
  chosen by a pre-set promotion rule on validation (experiments/e04_loss_sweep).
- Training data: 231 clips, 13,893 windows. UBFC-rPPG Dataset 1 + Dataset 2 training subjects in clean form
  and in five constraint versions (C1 low light, C4 low resolution, C4 compression, C4 low fps, C7 mask),
  plus PURE persons 01-07. Split: experiments/splits/splits_v1.json (subject-wise; every constraint version
  of a person stays on that person's side).
- Selection: epoch 28 of 40 (best validation score), seed 1 = best of 3 seeds on validation. Validation
  score = geometric mean of per-condition MAE over the 6 UBFC validation subjects and PURE person 08.
- Test subjects (UBFC D2 subjects 3, 8, 14, 18, 22, 30, 34, 36, 42, 48; PURE 09-10; UBFC-Phys s23, s25, s35)
  were never used for training or for any choice.
- Retrain: `python -m experiments.e03_combined.run` then `python -m experiments.e04_loss_sweep.run`
  (needs the Stage 1-3 feature cache, made by `python -m experiments.common.extract`).

data/stage4_all50.pt is the previous model, kept only as the comparison baseline in the results.
