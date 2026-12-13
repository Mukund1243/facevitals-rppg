# build_constraints.py:181-182
C3S_PARAMS = {"layout": "side_by_side", "bystander_scale_when_larger": 1.10, "seam_px": 16,
              "min_hr_gap_bpm": 15, "encoder": "libx264 crf 12"}

# build_constraints.py:183-185
C3M_PARAMS = {"layout": "moving_bystander", "crop_width_frac": 0.42, "min_crop_frac": 0.28,
              "gap_px": 15, "absent": [0, 4], "enter": [4, 8], "drift": [8, 22], "exit": [22, 26],
              "reenter_s": 28, "min_hr_gap_bpm": 15, "encoder": "libx264 crf 12"}

# build_constraints.py:186-187
C3G_PARAMS = {"layout": "three_face", "bystanders": 2, "min_hr_gap_bpm": 15,
              "min_bystander_gap_bpm": 10, "encoder": "libx264 crf 12"}

# build_constraints.py:963-978
def pair_bystanders(target: Source, pool: list[Source], bpms: dict[str, float], n: int) -> list[Source]:
    """Pick n other clips whose contact PPG is >= 15 BPM from the target and >= 10 BPM from each other."""
    target_bpm = bpms[target.key]
    eligible = [src for src in pool
                if src.key != target.key and np.isfinite(bpms.get(src.key, np.nan))
                and abs(bpms[src.key] - target_bpm) >= C3S_PARAMS["min_hr_gap_bpm"]]
    order = _stable_rng(target.key).permutation(len(eligible))
    chosen: list[Source] = []
    gap = C3G_PARAMS["min_bystander_gap_bpm"]
    for index in order:
        src = eligible[int(index)]
        if all(abs(bpms[src.key] - bpms[other.key]) >= gap for other in chosen):
            chosen.append(src)
        if len(chosen) == n:
            return chosen
    raise RuntimeError(f"no {n} bystanders >= {C3S_PARAMS['min_hr_gap_bpm']} BPM from {target.key}")

# build_constraints.py:1045-1086
def moving_box(t: float, w: int, h: int, target: tuple) -> tuple | None:
    """Largest bystander crop that stays >= 15 px off the target face, or None while absent."""
    if t < 4 or 26 <= t < 28:
        return None
    tx, ty, tw, th = target
    gap = C3M_PARAMS["gap_px"]
    size = int(round(w * C3M_PARAMS["crop_width_frac"]))
    floor = int(round(w * C3M_PARAMS["min_crop_frac"]))
    home = None
    while size >= floor and home is None:
        candidates = (
            (int(tx + tw + gap), int(ty)),
            (int(tx - gap - size), int(ty)),
            (int(tx), int(ty - gap - size)),
            (int(tx), int(ty + th + gap)),
        )
        for x, y in candidates:
            if 0 <= x and x + size <= w and 0 <= y and y + size <= h and rect_intersection((x, y, size, size), target) == 0:
                home = (x, y, size, size)
                break
        if home is None:
            size -= 4
    if home is None:
        return None
    x, y, size, _ = home
    if t < 8:
        start = w if x >= w / 2 else -size
        x = int((1 - (t - 4) / 4) * start + ((t - 4) / 4) * x)
    elif t < 22:
        x = int(x + 8 * np.sin((t - 8) * 0.9))
    elif t < 26:
        end = w if x >= w / 2 else -size
        x = int((1 - (t - 22) / 4) * x + ((t - 22) / 4) * end)
    else:
        start = -size if x < w / 2 else w
        p = min(1.0, (t - 28) / 4)
        x = int((1 - p) * start + p * x)
    y = int(np.clip(y, 0, max(0, h - size)))
    box = (int(x), y, size, size)
    if rect_intersection(box, target) > 0:
        box = home
    return box

# build_constraints.py:1089-1095
def layout_three(w: int, h: int) -> tuple[tuple, tuple, tuple]:
    tw, th = int(w * 0.40), int(h * 0.52)
    bw, bh = int(w * 0.28), int(h * 0.36)
    target = ((w - tw) // 2, h - th - 8, tw, th)
    left = (12, 12, bw, bh)
    right = (w - bw - 12, 12, bw, bh)
    return target, left, right
