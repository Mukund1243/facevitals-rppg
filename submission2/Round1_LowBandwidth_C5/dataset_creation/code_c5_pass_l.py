# build_constraints.py:330-332
def third_rate(fps_str: str) -> str:
    rate = Fraction(fps_str) / 3
    return f"{rate.numerator}/{rate.denominator}"

# build_constraints.py:646-696
def run_pass_l(src: Source) -> None:
    """C5 skip, C5 exposure-average, and C4+C5 QVGA, all at fps/3 and <= 400 kbps."""
    todo = [k for k in PASS_L if (_KIND_FILTER is None or k in _KIND_FILTER) and not is_done(k, src)]
    if not todo:
        log(f"pass L skip {src.key}: all done")
        return
    ctx = source_ctx(src)
    log(f"pass L {src.key}: {todo} ({ctx.n} frames @ {ctx.fps:.3f})")
    encs = {}
    for k in todo:
        try:
            encs[k] = open_job(k, ctx)
        except Exception as e:
            record_failure(f"{JOBS[k].folder}/{src.key}", e)
    if not encs:
        return
    cap = cv2.VideoCapture(str(src.video))
    skip_rows, c45_rows, avg_rows, group = [], [], [], []
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % 3 == 0:
                clock = (i, i / ctx.fps)
                if "C5S" in encs:
                    encs["C5S"].write(frame)
                    skip_rows.append(clock)
                if "C45" in encs:
                    encs["C45"].write(low_resolution_native(frame))
                    c45_rows.append(clock)
            if "C5A" in encs:
                group.append(frame)
                if len(group) == 3:
                    averaged = np.rint(np.mean(group, axis=0)).astype(np.uint8)
                    encs["C5A"].write(averaged)
                    center = i - 1
                    avg_rows.append((center, center / ctx.fps))
                    group = []
            i += 1
    finally:
        cap.release()
    notes = {
        "C5S": "Uniform stride-3 CFR. video_time_s = src_frame_index / fps_in. No pulse samples invented.",
        "C45": "Stride-3 frame, then 320x240 with no upscale. video_time_s = src_frame_index / fps_in.",
        "C5A": "Mean of three frames. src_frame_index is the center frame; video_time_s = (group_start + 1) / fps_in.",
    }
    rows = {"C5S": skip_rows, "C45": c45_rows, "C5A": avg_rows}
    extras = {k: _clock_extra(k, src, rows[k], i, notes[k]) for k in encs}
    finalize_all(encs, ctx, i, {k: len(rows[k]) for k in encs}, extras)
