# src/pc3d/config_3d.py
import os

# ---------- project root: .../ulcer_segmentation_2025 ----------

# Project root: .../ulcer_segmentation_2025
ROOT_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

# ---------- foot-ulcer dataset root: .../data_foot_ulcer ----------
FOOT_ROOT = os.path.join(ROOT_DIR, "data_foot_ulcer")

# ---------- mask folders (for 2D masks) ----------
# e.g. /.../data_foot_ulcer/masks_seed/16.png
MASK_SEED_DIR = os.path.join(FOOT_ROOT, "masks_seed")
MASK_PSEUDO_DIR = os.path.join(FOOT_ROOT, "masks_pseudo")

# ---------- output dir for 3D point clouds ----------
# e.g. /.../outputs/pc3d
PC3D_OUT_DIR = os.path.join(ROOT_DIR, "outputs", "pc3d")
os.makedirs(PC3D_OUT_DIR, exist_ok=True)

# ---------- all grade folders (Grade1 ~ Grade6) ----------
GRADE_FOLDERS = [f"Grade{i}" for i in range(1, 7)]

# ---------- OPTIONAL: a default example (for old single-image demo) ----------
# We keep these only for backward compatibility, some scripts
# (like an older ulcer_pc_demo) may still import IMG_PATH / MASK_PATH.
DEFAULT_GRADE = "Grade4"
DEFAULT_ID = "16"   # means 16.jpg / 16.png

IMG_PATH = os.path.join(FOOT_ROOT, DEFAULT_GRADE, f"{DEFAULT_ID}.jpg")
MASK_PATH = os.path.join(MASK_SEED_DIR, f"{DEFAULT_ID}.png")