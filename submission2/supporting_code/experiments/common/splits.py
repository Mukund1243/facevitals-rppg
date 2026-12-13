"""Subject-wise train / val / test split shared by every experiment.

Rules
  * UBFC Dataset 2 test = the 10 subjects the deployed TCN (stage4_all50.pt) never
    trained on, so the existing model and every new model meet the same test set.
  * UBFC Dataset 1 (identities unknown) stays in train, as in the existing model.
  * Every condition (clean, C1, C4, C7, ...) of a subject inherits its split.
  * PURE: persons 01-07 train, 08 val, 09-10 test. UBFC-Phys subset: test only.

Build once:  .venv/bin/python -m experiments.common.splits
"""

import hashlib
import json

import numpy as np

from experiments.common import paths

SPLIT_SEED = 2027
UBFC_D2_VAL_COUNT = 6
PURE_TRAIN = [f"{p:02d}" for p in range(1, 8)]
PURE_VAL = ["08"]
PURE_TEST = ["09", "10"]
UBFC_PHYS_TEST = ["s23", "s25", "s35"]


def _clean_ubfc_labels() -> list[str]:
    return sorted(
        p.stem
        for p in paths.CLEAN_UBFC_FEATURES.glob("*.npz")
        if not p.stem.endswith(("_stage1", "_stage2"))
    )


def build() -> dict:
    labels = _clean_ubfc_labels()
    d2 = sorted(l for l in labels if not l.startswith("d1_"))
    d1 = sorted(l for l in labels if l.startswith("d1_"))
    existing = json.loads(paths.EXISTING_TCN_JSON.read_text())
    test_d2 = sorted(l for l in existing["val_labels"] if not l.startswith("d1_"))
    if len(test_d2) != 10 or any(l not in d2 for l in test_d2):
        raise ValueError(f"unexpected held-out list in {paths.EXISTING_TCN_JSON}: {test_d2}")

    rest = [l for l in d2 if l not in test_d2]
    order = np.random.RandomState(SPLIT_SEED).permutation(len(rest))
    val_d2 = sorted(rest[i] for i in order[:UBFC_D2_VAL_COUNT])
    train_d2 = sorted(rest[i] for i in order[UBFC_D2_VAL_COUNT:])

    subjects = {}
    for split, names in (("train", train_d2), ("val", val_d2), ("test", test_d2)):
        for name in names:
            subjects[f"ubfc_d2_{name}"] = split
    for label in d1:
        subjects[f"ubfc_{label}"] = "train"  # label is d1_<name>
    for split, persons in (("train", PURE_TRAIN), ("val", PURE_VAL), ("test", PURE_TEST)):
        for person in persons:
            subjects[f"pure_{person}"] = split
    for subject in UBFC_PHYS_TEST:
        subjects[f"phys_{subject}"] = "test"
    return {"version": 1, "seed": SPLIT_SEED, "subjects": subjects}


def load() -> dict:
    return json.loads(paths.SPLITS.read_text())


def split_hash() -> str:
    return hashlib.sha256(paths.SPLITS.read_bytes()).hexdigest()[:12]


def split_of(subject: str, splits: dict | None = None) -> str:
    table = (splits or load())["subjects"]
    if subject not in table:
        raise KeyError(f"subject {subject!r} is not in {paths.SPLITS}")
    return table[subject]


def main() -> None:
    splits = build()
    paths.SPLITS.parent.mkdir(parents=True, exist_ok=True)
    paths.SPLITS.write_text(json.dumps(splits, indent=2, sort_keys=True))
    counts = {}
    for subject, split in splits["subjects"].items():
        key = (subject.split("_")[0] + ("_d1" if "_d1_" in subject else ""), split)
        counts[key] = counts.get(key, 0) + 1
    print(f"wrote {paths.SPLITS} (hash {split_hash()})")
    for (group, split), n in sorted(counts.items()):
        print(f"  {group:8s} {split:5s} {n}")


if __name__ == "__main__":
    main()
