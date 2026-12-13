#!/bin/bash
# Constrained PURE, end to end, one drive job at a time (exFAT drive: never run two of these at once).
# Each step must succeed before the next starts. Re-running resumes: every step skips finished work.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
export FACEVITALS_SOURCE_ROOT="${FACEVITALS_DATA:-/Volumes/My Passport}/PURE/AS_UBFC"
step() { echo "=== $(date '+%H:%M:%S') $*"; }

step "1/7 convert PURE sessions (persons 09-10 first)"
$PY scripts/pure_to_ubfc_layout.py --only 09-01 09-02 09-03 09-04 09-05 09-06 10-01 10-02 10-03 10-04 10-05 10-06
$PY scripts/pure_to_ubfc_layout.py
step "2/7 C4 clips (pass A: low resolution, compression, low fps)"
$PY build_constraints.py run --passes A --kinds C4R C4C C4F --workers 1
step "3/7 C5 clips (pass L: skip, frame average, native QVGA)"
$PY build_constraints.py run --passes L --workers 1
step "4/7 C7 masked clips (after all sessions exist: per-clip settings depend on the full list)"
$PY scripts/generate_c7_masked.py --source-root "$FACEVITALS_SOURCE_ROOT"
step "5/7 verify every clip read its whole source"
$PY scripts/verify_pure_constraints.py
step "6/7 features"
$PY -m experiments.common.extract --dataset pure_layout --conditions C4_low_resolution C4_compression C4_low_fps \
    C5_lowfps_10_skip C5_lowfps_10_avg C4C5_lowres_lowfps C7_masked
step "7/7 test the UBFC-trained models on constrained PURE (no training)"
$PY -m experiments.e10_cross_dataset.run --no-train
step "done"
