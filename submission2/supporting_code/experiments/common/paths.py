"""Every filesystem location the experiments use, in one place."""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXPERIMENTS = REPO / "experiments"

DRIVE = Path(os.environ.get("FACEVITALS_DATA", "/Volumes/My Passport"))  # data root; override with FACEVITALS_DATA
UBFC = DRIVE / "UBFC"
CONSTRAINTS = UBFC / "CONSTRAINTS"
PURE_DATA = DRIVE / "PURE" / "data"
PURE_AS_UBFC = DRIVE / "PURE" / "AS_UBFC"  # PURE sessions as UBFC-D2 layout + their constraint clips
UBFC_PHYS_DATA = DRIVE / "UBFC-Phys" / "data"
DRIVE_BACKUP = DRIVE / "EXPERIMENTS"

# Feature caches are ~1 MB per clip, so they live on the local SSD (fast, and
# training never touches the fragile USB drive). backup_to_drive() copies them
# to DRIVE_BACKUP after each extraction batch.
CACHE = EXPERIMENTS / "_cache"
FEATURES = CACHE / "features"
CHECKPOINTS = CACHE / "checkpoints"

# Clean UBFC features made by the original stage4 pipeline (labels subjectN / d1_name).
CLEAN_UBFC_FEATURES = REPO / "data" / "ubfc_features"
EXISTING_TCN = REPO / "data" / "stage4_all50.pt"
EXISTING_TCN_JSON = REPO / "data" / "stage4_all50.json"
LANDMARKER = REPO / "models" / "face_landmarker.task"
SPLITS = EXPERIMENTS / "splits" / "splits_v1.json"
