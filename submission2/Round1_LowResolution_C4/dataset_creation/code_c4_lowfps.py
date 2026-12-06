# build_constraints.py:343-348
def low_fps_kept(n_frames: int, fps: float, seed: int = SEED) -> list[int]:
    cand = np.arange(0, n_frames, C4F_PARAMS["keep_every"])
    window = np.floor(cand / fps / C4F_PARAMS["extra_drop_window_s"]).astype(int)
    rng = np.random.default_rng(seed)
    dropped = {int(rng.choice(cand[window == w])) for w in np.unique(window)}
    return [int(c) for c in cand if int(c) not in dropped]

# build_constraints.py:359-363
def select_expr(kept: list[int], n_frames: int) -> str:
    stride = C4F_PARAMS["keep_every"]
    dropped = sorted(set(range(0, n_frames, stride)) - set(kept))
    drop_terms = balanced_sum([f"eq(n\\,{d})" for d in dropped]) if dropped else "0"
    return f"select=not(mod(n\\,{stride}))*not({drop_terms})"
