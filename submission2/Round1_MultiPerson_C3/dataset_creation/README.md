# How the C3 multi-person composites test set was made

Source: UBFC-rPPG (Dataset 1 + 2). Sources are only read; every derived clip gets the original ground truth copied byte-for-byte and a sidecar.json with the exact parameters, seed and encoder.

## Command (from the submission root; data root = $FACEVITALS_DATA, default /Volumes/My Passport)

```
caffeinate -i python supporting_code/build_constraints.py run --passes M --only DATASET_2/subject3 ...
python supporting_code/constraint_report.py export
python supporting_code/multiface_constraint/eval_c3.py --source DATASET_2
```

## Parameters (copied from the code)

```json
{
 "side_by_side": {
  "layout": "side_by_side",
  "bystander_scale_when_larger": 1.1,
  "seam_px": 16,
  "min_hr_gap_bpm": 15,
  "encoder": "libx264 crf 12"
 },
 "moving_bystander": {
  "layout": "moving_bystander",
  "crop_width_frac": 0.42,
  "min_crop_frac": 0.28,
  "gap_px": 15,
  "absent": [
   0,
   4
  ],
  "enter": [
   4,
   8
  ],
  "drift": [
   8,
   22
  ],
  "exit": [
   22,
   26
  ],
  "reenter_s": 28,
  "min_hr_gap_bpm": 15,
  "encoder": "libx264 crf 12"
 },
 "three_face": {
  "layout": "three_face",
  "bystanders": 2,
  "min_hr_gap_bpm": 15,
  "min_bystander_gap_bpm": 10,
  "encoder": "libx264 crf 12"
 },
 "encoder": [
  "-c:v",
  "libx264",
  "-preset",
  "fast",
  "-crf",
  "12",
  "-pix_fmt",
  "yuv420p"
 ],
 "privacy": "UBFC readme: facial images of DATASET_2 subjects 21 and 27 must not be included in any publication, presentation, or report."
}
```

## Code

Verbatim excerpts (header = file and line range in this submission):

- `code_c3_layouts.py`
- `code_encoder.py`

## Test clips (30 rows in `test_clips.csv`, measured by ffprobe in each sidecar)

