# scripts/generate_c7_masked.py:34-34
GLOBAL_SEED = 202707

# scripts/generate_c7_masked.py:38-38
UPPER_MASK_INDICES = [137, 123, 50, 101, 36, 198, 197, 420, 266, 330, 280, 352, 361]

# scripts/generate_c7_masked.py:39-39
LOWER_MASK_INDICES = [288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132]

# scripts/generate_c7_masked.py:45-45
JITTER_CONTROL_INDICES = [50, 101, 36, 198, 197, 420, 266, 330, 280]

# scripts/generate_c7_masked.py:137-160
def assign_clip_configs(clips: list[dict], seed: int = GLOBAL_SEED) -> dict[tuple[str, str], dict]:
    """Balanced black (0) / white (255) fill plus per-clip geometry, all seeded."""
    count = len(clips)
    master_rng = np.random.default_rng(np.random.SeedSequence(seed))
    fill_pool = np.array(([0] * (count // 2)) + ([255] * (count - count // 2)), dtype=np.int32)
    master_rng.shuffle(fill_pool)

    configs: dict[tuple[str, str], dict] = {}
    for index, clip in enumerate(clips):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        fill_val = int(fill_pool[index])
        configs[(clip["dataset"], clip["subject"])] = {
            "clip_index": index,
            "seed_tuple": [seed, index],
            "fill_value": fill_val,
            "fill_mode": "black_0" if fill_val == 0 else "white_255",
            "nose_fit_t": float(rng.uniform(-0.45, 0.55)),
            "cheek_offset_frac": float(rng.uniform(-0.040, 0.040)),
            "asymmetry_frac": float(rng.uniform(-0.025, 0.025)),
            "jaw_pad_frac": float(rng.uniform(0.030, 0.055)),
            "edge_noise_prob": float(rng.uniform(0.18, 0.32)),
            "scatter_prob": float(rng.uniform(0.02, 0.06)),
        }
    return configs

# scripts/generate_c7_masked.py:163-206
def build_mask_polygon(
    coords: np.ndarray,
    clip_cfg: dict,
    frame_rng: np.random.Generator,
) -> np.ndarray:
    """Lower-face mask polygon with nose/cheek fit variation and small edge jitter."""
    face_h = max(float(np.linalg.norm(coords[10] - coords[152])), 20.0)
    poly = coords[FULL_MASK_INDICES].astype(np.float64).copy()

    t = clip_cfg["nose_fit_t"]
    if t < 0:
        nose_pt = coords[197] + (-t) * (coords[6] - coords[197])
    else:
        nose_pt = coords[197] + t * (coords[195] - coords[197])
    delta_nose_y = float(nose_pt[1] - coords[197, 1])
    poly[INDEX_POS[197], 1] = nose_pt[1]
    for flank in NOSE_BRIDGE_FLANKS:
        poly[INDEX_POS[flank], 1] += 0.55 * delta_nose_y

    base_cheek_dy = clip_cfg["cheek_offset_frac"] * face_h
    asym_dy = clip_cfg["asymmetry_frac"] * face_h
    for landmark in LEFT_CHEEK_UPPER:
        poly[INDEX_POS[landmark], 1] += base_cheek_dy + asym_dy
    for landmark in RIGHT_CHEEK_UPPER:
        poly[INDEX_POS[landmark], 1] += base_cheek_dy - asym_dy

    jaw_center = np.mean(coords[LOWER_MASK_INDICES], axis=0)
    jaw_pad = clip_cfg["jaw_pad_frac"] * face_h
    for landmark in LOWER_MASK_INDICES:
        pos = INDEX_POS[landmark]
        vec = poly[pos] - jaw_center
        norm = float(np.linalg.norm(vec))
        if norm > 1e-3:
            poly[pos] += (vec / norm) * jaw_pad
        poly[pos, 1] += 0.35 * jaw_pad

    jitter_sigma = min(2.0, 0.008 * face_h)
    for landmark in JITTER_CONTROL_INDICES:
        pos = INDEX_POS[landmark]
        dx, dy = np.clip(frame_rng.normal(0.0, jitter_sigma, size=2), -3.0, 3.0)
        poly[pos, 0] += dx
        poly[pos, 1] += dy

    return poly
