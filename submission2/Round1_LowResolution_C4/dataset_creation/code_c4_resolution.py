# build_constraints.py:308-312
def low_resolution(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (C4R_PARAMS["down_width"], C4R_PARAMS["down_height"]),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

# build_constraints.py:315-318
def low_resolution_native(frame: np.ndarray) -> np.ndarray:
    """320x240 with no upscale, so the file really has QVGA pixels."""
    return cv2.resize(frame, (C45_PARAMS["down_width"], C45_PARAMS["down_height"]),
                      interpolation=cv2.INTER_AREA)
