# build_constraints.py:50-50
SEED = 0

# build_constraints.py:52-54
C1_PARAMS = {"gain": 0.18, "poisson_scale": 255, "gaussian_sigma": 0.02, "random_seed": SEED,
             "rng": f"numpy Generator.poisson / standard_normal; frame split into {C1_THREADS} row bands, "
                    f"band b uses default_rng(SeedSequence(0).spawn({C1_THREADS})[b]); fresh per clip"}

# build_constraints.py:55-56
C4R_PARAMS = {"down_width": 320, "down_height": 240, "down_interp": "cv2.INTER_AREA",
              "up_interp": "cv2.INTER_LINEAR"}

# build_constraints.py:57-60
C4F_PARAMS = {"keep_every": 3, "extra_drop_window_s": 0.5, "extra_drops_per_window": 1,
              "random_seed": SEED,
              "rng": "numpy.random.default_rng(0); one uniformly chosen stride-3 candidate dropped per 0.5 s window",
              "timing": "VFR: kept frames keep their original video-clock PTS"}

# build_constraints.py:61-62
C4C_PARAMS = {"codec": "libx264", "bitrate_kbps": 400, "maxrate_kbps": 400, "bufsize_kbps": 800,
              "preset": "veryfast", "pix_fmt": "yuv420p"}

# build_constraints.py:63-63
GOP_FRAMES = 100  # at ~10 fps this is a 10 s keyframe, 0.1 Hz, below the 0.7 Hz HR band

# build_constraints.py:64-66
C5S_PARAMS = {"keep_every": 3, "timing": "CFR: output frame k is source frame 3k at time 3k/fps_in, played at fps/3",
              "bitrate_kbps": 400, "maxrate_kbps": 400, "bufsize_kbps": 800, "gop_frames": GOP_FRAMES,
              "codec": "libx264", "pix_fmt": "yuv420p"}

# build_constraints.py:67-70
C5A_PARAMS = {"group": 3, "aggregate": "mean of 3 source frames, rounded to uint8",
              "timestamp": "center frame (group_start + 1) / fps_in",
              "bitrate_kbps": 400, "maxrate_kbps": 400, "bufsize_kbps": 800, "gop_frames": GOP_FRAMES,
              "codec": "libx264", "pix_fmt": "yuv420p"}

# build_constraints.py:71-74
C45_PARAMS = {"down_width": 320, "down_height": 240, "down_interp": "cv2.INTER_AREA", "upscale": False,
              "keep_every": 3, "timing": "CFR 10 fps after native 320x240 downsample",
              "bitrate_kbps": 400, "maxrate_kbps": 400, "bufsize_kbps": 800, "gop_frames": GOP_FRAMES,
              "codec": "libx264", "pix_fmt": "yuv420p"}

# build_constraints.py:86-86
HQ_ENC = ["-c:v", "libx264", "-preset", "fast", "-crf", "12", "-pix_fmt", "yuv420p"]

# build_constraints.py:87-88
COMP_ENC = ["-c:v", "libx264", "-preset", "veryfast", "-b:v", "400k", "-maxrate", "400k",
            "-bufsize", "800k", "-pix_fmt", "yuv420p"]

# build_constraints.py:89-89
LOWFPS_ENC = COMP_ENC + ["-g", str(GOP_FRAMES), "-keyint_min", str(GOP_FRAMES), "-sc_threshold", "0"]
