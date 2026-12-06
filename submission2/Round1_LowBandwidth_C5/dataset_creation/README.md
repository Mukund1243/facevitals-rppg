# How the C5 low bandwidth (<= 10 fps AND <= 500 kbps in the same clip) test set was made

Source: UBFC-rPPG (Dataset 1 + 2). Sources are only read; every derived clip gets the original ground truth copied byte-for-byte and a sidecar.json with the exact parameters, seed and encoder.

## Command (from the submission root; data root = $FACEVITALS_DATA, default /Volumes/My Passport)

```
caffeinate -i python supporting_code/build_constraints.py run --passes L --only DATASET_2/subject3 ...
```

## Parameters (copied from the code)

```json
{
 "C5_lowfps_10_skip": {
  "keep_every": 3,
  "timing": "CFR: output frame k is source frame 3k at time 3k/fps_in, played at fps/3",
  "bitrate_kbps": 400,
  "maxrate_kbps": 400,
  "bufsize_kbps": 800,
  "gop_frames": 100,
  "codec": "libx264",
  "pix_fmt": "yuv420p"
 },
 "C5_lowfps_10_avg": {
  "group": 3,
  "aggregate": "mean of 3 source frames, rounded to uint8",
  "timestamp": "center frame (group_start + 1) / fps_in",
  "bitrate_kbps": 400,
  "maxrate_kbps": 400,
  "bufsize_kbps": 800,
  "gop_frames": 100,
  "codec": "libx264",
  "pix_fmt": "yuv420p"
 },
 "C4C5_lowres_lowfps": {
  "down_width": 320,
  "down_height": 240,
  "down_interp": "cv2.INTER_AREA",
  "upscale": false,
  "keep_every": 3,
  "timing": "CFR 10 fps after native 320x240 downsample",
  "bitrate_kbps": 400,
  "maxrate_kbps": 400,
  "bufsize_kbps": 800,
  "gop_frames": 100,
  "codec": "libx264",
  "pix_fmt": "yuv420p"
 },
 "encoder": [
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
  "yuv420p",
  "-g",
  "100",
  "-keyint_min",
  "100",
  "-sc_threshold",
  "0"
 ]
}
```

## Code

Verbatim excerpts (header = file and line range in this submission):

- `code_c_params.py`
- `code_c5_pass_l.py`
- `code_encoder.py`

## Test clips (30 rows in `test_clips.csv`, measured by ffprobe in each sidecar)

