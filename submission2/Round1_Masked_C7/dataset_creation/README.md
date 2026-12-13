# How the C7 lower-face mask test set was made

Source: UBFC-rPPG (Dataset 1 + 2). Sources are only read; every derived clip gets the original ground truth copied byte-for-byte and a sidecar.json with the exact parameters, seed and encoder.

## Command (from the submission root; data root = $FACEVITALS_DATA, default /Volumes/My Passport)

```
python supporting_code/scripts/generate_c7_masked.py
```

## Parameters (copied from the code)

```json
{
 "global_seed": 202707,
 "encoder": "libx264 CRF 12, yuv420p"
}
```

## Code

Verbatim excerpts (header = file and line range in this submission):

- `code_c7_mask.py`

## Test clips (10 rows in `test_clips.csv`, measured by ffprobe in each sidecar)

