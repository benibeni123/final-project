"""
paths.py — single source of truth for every path Phase 2 touches.

Everything outside PHASE2 is READ-ONLY for Phase 2 code. All writes go through
common.safe_io, which refuses any path that does not resolve inside PHASE2.
"""
from pathlib import Path

FINAL   = Path(r"C:\final_project")
PO      = FINAL / "project_organized"
PHASE2  = PO / "phase2"

# ---- original project (read-only) ----
TAG_IMAGE_FINAL = FINAL / "tag_image_final"          # training images (native res), used by training
TAGS_RESIZED    = FINAL / "tags_resized"             # 224x224 squashed, source of the pose CSVs
CV_OUTPUTS      = FINAL / "cv_outputs"               # duplicate of PO/models/* (predict_video default)
PO_SCRIPTS      = PO / "scripts"                     # authoritative original code
PO_DATA         = PO / "data"                        # authoritative CSVs
MODELS_HYBRID   = PO / "models" / "hybrid"           # authoritative checkpoints

FOLDS_CSV          = PO_DATA / "dataset_folds.csv"
SQUAT_CSV          = PO_DATA / "squat_features.csv"
BENCH_CSV          = PO_DATA / "bench_features.csv"
MATCHED_IMAGES_CSV = PO_DATA / "matched_images.csv"
CV_SUMMARY_HYBRID  = MODELS_HYBRID / "cv_summary_hybrid.json"

YOLO_DET_WEIGHTS  = PO / "weights" / "yolov8n.pt"
YOLO_POSE_WEIGHTS = PO / "weights" / "yolov8n-pose.pt"

KAGGLE_DATASET   = Path(r"C:\Users\בן\OneDrive - Holon Institute of Technology\שולחן העבודה\dataset")

# ---- Phase 2 (the only writable tree) ----
PROTECTION  = PHASE2 / "protection"
P2_DATA     = PHASE2 / "data"
P2_MODELS   = PHASE2 / "models"
P2_RESULTS  = PHASE2 / "results"
P2_EXPORTS  = PHASE2 / "exports"
BASELINE_MANIFEST = PROTECTION / "baseline_manifest.csv"
KAGGLE_SNAPSHOT   = PROTECTION / "kaggle_snapshot_manifest.csv"

# ---- protected-tree definition (used by protection/verify_integrity.py) ----
# Everything under FINAL is protected except these directory names / paths.
PROTECT_ROOT = FINAL
PROTECT_EXCLUDE_DIRS = {
    str(FINAL / "venv"),
    str(FINAL / ".claude"),
    str(FINAL / ".vscode"),
    str(PHASE2),
}
PROTECT_EXCLUDE_DIRNAMES = {"__pycache__"}   # derived bytecode, never original content

N_FOLDS = 5
SQUAT_DIM, BENCH_DIM = 184, 27
POSE_PAD = max(SQUAT_DIM, BENCH_DIM)
EX2ID = {"squat": 0, "bench": 1}
IMG_SIZE = 384
SEED = 42
