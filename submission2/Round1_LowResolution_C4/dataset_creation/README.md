# How the C4 low resolution / compression / low frame rate test set was made

Source: UBFC-rPPG (Dataset 1 + 2). Sources are only read; every derived clip gets the original ground truth copied byte-for-byte and a sidecar.json with the exact parameters, seed and encoder.

## Command (from the submission root; data root = $FACEVITALS_DATA, default /Volumes/My Passport)

```
caffeinate -i python supporting_code/build_constraints.py run --passes A   # makes C1 and the three C4 sets
```

## Parameters (copied from the code)

```json
{
 "C4_low_resolution": {
  "down_width": 320,
  "down_height": 240,
  "down_interp": "cv2.INTER_AREA",
  "up_interp": "cv2.INTER_LINEAR"
 },
 "C4_compression": {
  "codec": "libx264",
  "bitrate_kbps": 400,
  "maxrate_kbps": 400,
  "bufsize_kbps": 800,
  "preset": "veryfast",
  "pix_fmt": "yuv420p"
 },
 "C4_low_fps": {
  "keep_every": 3,
  "extra_drop_window_s": 0.5,
  "extra_drops_per_window": 1,
  "random_seed": 0,
  "rng": "numpy.random.default_rng(0); one uniformly chosen stride-3 candidate dropped per 0.5 s window",
  "timing": "VFR: kept frames keep their original video-clock PTS"
 },
 "encoder_hq": [
  "-c:v",
  "libx264",
  "-preset",
  "fast",
  "-crf",
  "12",
  "-pix_fmt",
  "yuv420p"
 ],
 "encoder_400k": [
  "-c:v",
  "libx264",
  "-preset",
  "veryfast",
  "-b:v",
  "400k",
  "-maxrate",
  "400k",
  "-bufsize",
  "800k",
  "-pix_fmt",
  "yuv420p"
 ]
}
```

## Code

Verbatim excerpts (header = file and line range in this submission):

- `code_c_params.py`
- `code_c4_resolution.py`
- `code_c4_lowfps.py`
- `code_encoder.py`

## Test clips (24 rows in `test_clips.csv`, measured by ffprobe in each sidecar)

