#!/usr/bin/env python3
"""Generate PDF documenting only what is implemented in this repo (Stage 1)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "docs" / "FaceVitals_Project_Stage1_Summary.pdf"


def _ascii(text: str) -> str:
    """FPDF core fonts are Latin-1 only; strip common Unicode punctuation."""
    return (
        text.replace("\u2014", " - ")
        .replace("\u2013", "-")
        .replace("\u2192", "->")
        .replace("\u00d7", "x")
        .replace("\u2264", "<=")
        .replace("\u2265", ">=")
        .replace("\u2026", "...")
    )


class SummaryPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(80, 80, 80)
        self.cell(0, 8, _ascii("FaceVitals rPPG - Stage 1 (implemented)"), align="L")
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def h1(self, text: str):
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(20, 40, 100)
        w = self.w - self.l_margin - self.r_margin
        self.multi_cell(w, 9, _ascii(text))
        self.ln(2)

    def h2(self, text: str):
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(30, 60, 120)
        w = self.w - self.l_margin - self.r_margin
        self.multi_cell(w, 8, _ascii(text))
        self.ln(1)

    def h3(self, text: str):
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(40, 40, 40)
        w = self.w - self.l_margin - self.r_margin
        self.multi_cell(w, 7, _ascii(text))

    def body(self, text: str):
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "", 10)
        self.set_text_color(30, 30, 30)
        w = self.w - self.l_margin - self.r_margin
        self.multi_cell(w, 5.5, _ascii(text))
        self.ln(2)

    def bullet(self, text: str):
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "", 10)
        self.set_text_color(30, 30, 30)
        w = self.w - self.l_margin - self.r_margin
        self.multi_cell(w, 5.5, _ascii(f"  - {text}"))
        self.ln(0.5)

    def code_block(self, text: str):
        self.set_x(self.l_margin)
        self.set_font("Courier", "", 9)
        self.set_fill_color(245, 245, 245)
        w = self.w - self.l_margin - self.r_margin
        self.multi_cell(w, 4.8, _ascii(text), fill=True)
        self.ln(2)


def build_pdf() -> Path:
    pdf = SummaryPDF()
    pdf.alias_nb_pages()
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    pdf.h1("What Is Implemented in This Repo")
    pdf.body(
        "Only Stage 1 is built: read an RGB face video, track landmarks with MediaPipe, "
        "extract seven facial skin regions (ROIs), filter non-skin pixels, and save per-frame "
        "mean R,G,B plus nose-tip coordinates. Heart rate is not computed in this codebase yet."
    )

    pdf.h2("1. Repository Files (current)")
    pdf.bullet("stage.py - GeometricOpticalFrontEnd + extract_subject_video() CLI.")
    pdf.bullet("models/face_landmarker.task - MediaPipe Face Landmarker model.")
    pdf.bullet("subject3/vid.avi - test video (640x480, ~29.55 FPS, 1801 frames).")
    pdf.bullet("subject3/ground_truth.txt - row 0 BVP, row 1 HR BPM, row 2 timestamps (s).")
    pdf.bullet("subject3/stage1_roi.npz - output from running stage.py on subject3.")
    pdf.bullet("subject3/roi_preview/*.png - visual ROI overlays on sample frames.")
    pdf.bullet("requirements.txt - numpy, opencv-python, mediapipe.")
    pdf.ln(1)

    pdf.h2("2. Stage 1 Inputs and Outputs")
    pdf.h3("Inputs")
    pdf.bullet("Video: subject3/vid.avi (example: 640×480, ~29.55 FPS, 1801 frames).")
    pdf.bullet("Model: models/face_landmarker.task (MediaPipe Face Landmarker).")
    pdf.bullet("Optional: subject3/ground_truth.txt row 3 = per-frame timestamps (seconds).")
    pdf.h3("Outputs (subject3/stage1_roi.npz)")
    pdf.code_block(
        "roi_rgb   : (T, 7, 3) float32 — mean R,G,B per ROI per frame\n"
        "nose_xy   : (T, 2) float32 - pixel coords of landmark 4 (nose tip)\n"
        "timestamps: (T,) float64\n"
        "roi_names : 7 strings (forehead … mentalis)\n"
        "fps       : scalar"
    )
    pdf.body(
        "If an ROI fails the skin-quality gate, that frame stores [0,0,0] for that ROI "
        "(observed for mentalis on subject3 due to beard)."
    )

    pdf.add_page()
    pdf.h2("3. MediaPipe (as used in stage.py)")
    pdf.body(
        "BlazeFace finds a face box → a CNN regresses 468 3D landmarks (+ optional 10 iris). "
        "Coordinates are normalized [0,1] × image width/height. VIDEO mode requires strictly "
        "monotonic timestamp_ms per call (stage.py enforces this in extract_subject_video)."
    )
    pdf.bullet("num_faces=1: Only the primary face is landmarked (saves time).")
    pdf.bullet("Detection confidences: 0.35 / 0.40 / 0.50 (tuned for harder videos).")
    pdf.bullet("Typical jitter: 0.5–1.5 px/frame → addressed by EMA smoothing (alpha=0.80).")
    pdf.bullet("On detection failure: reuse previous landmarks for up to 3 consecutive frames.")

    pdf.h2("4. Seven ROIs (MediaPipe landmark index polygons in stage.py)")
    pdf.code_block(
        "forehead         — supraorbital skin (above brows)\n"
        "glabella         — between eyebrows (also skin reference)\n"
        "left_periocular  — infraorbital strip under left eye\n"
        "right_periocular — under right eye\n"
        "left_malar       — left cheek pad\n"
        "right_malar      — right cheek pad\n"
        "mentalis         — chin pad (often beard → may be all zeros)"
    )
    pdf.body(
        "Each polygon is shrunk 15% toward its centroid (shrink_factor = 1 - sqrt(0.85)) "
        "to avoid edge leakage from landmark jitter into hair or background."
    )

    pdf.h2("5. Per-Frame Algorithm (implemented in process_frame)")
    pdf.bullet("Detect landmarks; EMA-smooth coordinates; carry-forward up to 3 missed frames.")
    pdf.bullet("Reference skin: median Y, Cr, Cb from glabella + forehead pixels inside polygon.")
    pdf.bullet("Per ROI: local bounding-box mask, 15% erosion, then pixel filters:")
    pdf.bullet("  Luminance: keep pixels between P10 and P95 of Y inside polygon (per ROI).")
    pdf.bullet("  Skin: chroma_dist = hypot(Cr-ref_cr, Cb-ref_cb) < 18 AND Y > 0.70*ref_y.")
    pdf.bullet("  Coverage: if valid skin < 30% of polygon area → output [0,0,0].")
    pdf.bullet("Mean RGB via cv2.mean on valid_mask (fast local crop).")

    pdf.h3("Tunable constructor parameters")
    pdf.code_block(
        "smooth_alpha=0.80      # landmark EMA\n"
        "low_percentile=10.0    # drop dark hair/shadows\n"
        "high_percentile=95.0   # drop specular glare\n"
        "max_chroma_dist=18.0   # non-skin / background rejection\n"
        "min_skin_ratio=0.30    # mute ROI if too little skin"
    )

    pdf.h2("6. Measured Run on subject3 (after current stage.py)")
    pdf.bullet("Runtime: ~7.9 ms/frame (~130 FPS) on local test; full video ~14 s.")
    pdf.bullet("Face detected: 1801/1801 frames written to stage1_roi.npz.")
    pdf.bullet("Active ROIs (non-zero mean): forehead, glabella, both periocular, both malar - all 1801 frames.")
    pdf.bullet("mentalis: 0/1801 frames (all [0,0,0] - beard fails skin/brightness filters).")
    pdf.bullet("ground_truth.txt HR row: approximately 95-108 BPM (not used by stage.py except timestamps).")

    pdf.h2("7. Debugging (Stage 1 only)")
    pdf.bullet("process_frame returns None: no face for >3 frames, or missing models/face_landmarker.task.")
    pdf.bullet("ValueError monotonic timestamp: extract_subject_video fixes this via last_timestamp_ms + 1.")
    pdf.bullet("All seven ROIs zero: wrong video, face out of frame, or thresholds too strict.")
    pdf.bullet("mentalis always zero: check roi_preview; lower min_skin_ratio or 0.70*ref_y only if needed.")
    pdf.bullet("Stale npz with NaN rows: delete stage1_roi.npz and re-run python stage.py.")
    pdf.bullet("Inspect ROIs visually: subject3/roi_preview/frame_*.png.")

    pdf.h2("8. How to Run")
    pdf.code_block(
        "cd ieee hackathon2\n"
        ".venv/bin/python stage.py\n\n"
        "import numpy as np\n"
        "d = np.load('subject3/stage1_roi.npz')\n"
        "roi_rgb = d['roi_rgb']   # shape (T, 7, 3)\n"
        "nose_xy = d['nose_xy']   # shape (T, 2)\n"
        "names = d['roi_names']"
    )

    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.body(f"Generated {date.today().isoformat()} from stage.py in ieee hackathon2.")

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT_PDF))
    return OUT_PDF


if __name__ == "__main__":
    path = build_pdf()
    print(f"Wrote {path}")
