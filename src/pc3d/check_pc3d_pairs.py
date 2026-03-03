# src/pc3d/check_pc3d_pairs.py

import os

def numeric_stem(fname: str):
    """Return numeric filename stem (e.g. '11' from '11.jpg'), or None."""
    stem, _ = os.path.splitext(fname)
    return stem if stem.isdigit() else None


# ---- resolve paths ----
import os

# ---- resolve project paths (pc3d -> src -> project root) ----
PC3D_DIR = os.path.dirname(os.path.abspath(__file__))   # .../src/pc3d
SRC_DIR  = os.path.dirname(PC3D_DIR)                    # .../src
ROOT_DIR = os.path.dirname(SRC_DIR)                     # .../ulcer_segmentation_2025

FOOT_ROOT       = os.path.join(ROOT_DIR, "data_foot_ulcer")
MASK_SEED_DIR   = os.path.join(FOOT_ROOT, "masks_seed")
MASK_PSEUDO_DIR = os.path.join(FOOT_ROOT, "masks_pseudo")

GRADE_DIRS = [f"Grade{i}" for i in range(1, 7)]


print("ROOT_DIR        :", ROOT_DIR)
print("FOOT_ROOT       :", FOOT_ROOT)
print("MASK_SEED_DIR   :", MASK_SEED_DIR)
print("MASK_PSEUDO_DIR :", MASK_PSEUDO_DIR)

# ---- collect all image ids from Grade1–6 ----
img_ids = set()
img_paths_by_id = {}

for grade in GRADE_DIRS:
    gdir = os.path.join(FOOT_ROOT, grade)
    if not os.path.isdir(gdir):
        continue

    for fname in os.listdir(gdir):
        if not fname.lower().endswith(".jpg"):
            continue
        stem = numeric_stem(fname)
        if stem is None:
            continue

        img_ids.add(stem)
        img_paths_by_id.setdefault(stem, []).append(os.path.join(gdir, fname))

print(f"\nTotal image ids in Grade1–6: {len(img_ids)}")

# ---- collect mask ids ----
seed_ids = set()
if os.path.isdir(MASK_SEED_DIR):
    for fname in os.listdir(MASK_SEED_DIR):
        if not fname.lower().endswith(".png"):
            continue
        stem = numeric_stem(fname)
        if stem is not None:
            seed_ids.add(stem)

pseudo_ids = set()
if os.path.isdir(MASK_PSEUDO_DIR):
    for fname in os.listdir(MASK_PSEUDO_DIR):
        if not fname.lower().endswith(".png"):
            continue
        stem = numeric_stem(fname)
        if stem is not None:
            pseudo_ids.add(stem)

print(f"Seed mask ids   : {len(seed_ids)}")
print(f"Pseudo mask ids : {len(pseudo_ids)}")

# ---- intersections ----
img_and_seed   = img_ids & seed_ids
img_and_pseudo = img_ids & pseudo_ids

print(f"\nImages with SEED masks   : {len(img_and_seed)} ids")
print(f"Images with PSEUDO masks : {len(img_and_pseudo)} ids")

# show a few examples
def preview_ids(name, ids):
    ids_sorted = sorted(ids, key=int)
    print(f"\n{name} (up to 20 examples):")
    for i in ids_sorted[:20]:
        print("  id =", i, "  images:", img_paths_by_id.get(i, []))

preview_ids("IMG + SEED pairs", img_and_seed)
preview_ids("IMG + PSEUDO pairs", img_and_pseudo)