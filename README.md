# FaceVitals rPPG (IEEE SP Cup)

Contactless pulse pipeline from RGB face video: Stage 1–5 modules (`stage1.py` … `stage5.py`).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place `subject3/vid.avi` locally (not in git due to size). MediaPipe model: `models/face_landmarker.task`.

## Run Stage 1

```bash
python stage1.py
```

Writes `subject3/stage1_roi.npz`.

## Docs

See `docs/FaceVitals_Project_Stage1_Summary.pdf` and `docs/generate_summary_pdf.py`.
