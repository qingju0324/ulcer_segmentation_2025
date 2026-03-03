# src/pc3d/build_pc3d_dataset.py
"""
Build a small pseudo-3D point-cloud dataset from all available
(image, mask) pairs in Grade1–6.

- Images are taken from data_foot_ulcer/Grade1..Grade6
- Masks are taken from either masks_pseudo/ or masks_seed/
- For each (image, mask) pair we create a depth map via distance transform
  and convert it into a coloured point cloud.
"""

import os
from typing import Dict, List, Tuple

import cv2
import numpy as np
import open3d as o3d

from config_3d import (
    FOOT_ROOT,
    MASK_SEED_DIR,
    MASK_PSEUDO_DIR,
    PC3D_OUT_DIR,
    GRADE_FOLDERS,
)

# ---------------------------------------------------------------------
# Config: choose whether to use pseudo masks or seed masks
# ---------------------------------------------------------------------
USE_PSEUDO_MASKS = True  # set False if you want to use masks_seed instead


# ---------------------------------------------------------------------
# Helper functions to collect image / mask ids
# ---------------------------------------------------------------------
def extract_id(filename: str) -> str:
    """
    Get the numeric id from a filename.

    Examples:
        "11.jpg"                        -> "11"
        "5.png.sb-xxxx.png"            -> "5"
    We simply take the substring before the first dot.
    """
    return filename.split(".")[0]


def get_image_index() -> Dict[str, Dict[str, str]]:
    """
    Scan Grade1..Grade6 and build a mapping:

        image_index[grade][img_id] = absolute_image_path
    """
    image_index: Dict[str, Dict[str, str]] = {}

    for grade in GRADE_FOLDERS:
        grade_dir = os.path.join(FOOT_ROOT, grade)
        if not os.path.isdir(grade_dir):
            continue

        id_to_path: Dict[str, str] = {}
        for fname in os.listdir(grade_dir):
            lower = fname.lower()
            if lower.endswith(".jpg") or lower.endswith(".jpeg") or lower.endswith(".png"):
                img_id = extract_id(fname)
                img_path = os.path.join(grade_dir, fname)
                id_to_path[img_id] = img_path

        image_index[grade] = id_to_path

    return image_index


def get_mask_ids(mask_dir: str) -> set:
    """
    Return a set of ids which have masks under mask_dir.
    """
    ids = set()
    if not os.path.isdir(mask_dir):
        return ids

    for fname in os.listdir(mask_dir):
        lower = fname.lower()
        if lower.endswith(".png") or lower.endswith(".jpg"):
            ids.add(extract_id(fname))
    return ids


def collect_cases(use_pseudo: bool = True) -> List[Tuple[str, str, str, str]]:
    """
    Collect all (grade, img_id, img_path, mask_path) tuples.

    If use_pseudo=True  -> use masks from MASK_PSEUDO_DIR
    If use_pseudo=False -> use masks from MASK_SEED_DIR
    """
    image_index = get_image_index()
    seed_ids = get_mask_ids(MASK_SEED_DIR)
    pseudo_ids = get_mask_ids(MASK_PSEUDO_DIR)

    cases: List[Tuple[str, str, str, str]] = []

    for grade, id_to_path in image_index.items():
        for img_id, img_path in id_to_path.items():
            # decide which mask dir to use
            mask_dir = None
            if use_pseudo:
                if img_id in pseudo_ids:
                    mask_dir = MASK_PSEUDO_DIR
            else:
                if img_id in seed_ids:
                    mask_dir = MASK_SEED_DIR

            if mask_dir is None:
                continue

            # assume mask filename is "<id>.png"
            mask_path = os.path.join(mask_dir, f"{img_id}.png")
            if not os.path.isfile(mask_path):
                # sometimes mask might be jpg; try that as a fallback
                mask_jpg = os.path.join(mask_dir, f"{img_id}.jpg")
                if os.path.isfile(mask_jpg):
                    mask_path = mask_jpg
                else:
                    continue

            cases.append((grade, img_id, img_path, mask_path))

    return cases


# ---------------------------------------------------------------------
# Image / mask -> depth map -> point cloud
# ---------------------------------------------------------------------
def load_image_and_mask(img_path: str, mask_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load RGB image and binary mask."""
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read image: {img_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    mask_gray = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask_gray is None:
        raise RuntimeError(f"Failed to read mask: {mask_path}")
    mask_bin = (mask_gray > 127).astype(np.uint8)

    return img_rgb, mask_bin


def make_pseudo_depth(mask_bin: np.ndarray, max_depth: float = 5.0) -> np.ndarray:
    """
    Create a pseudo depth map using distance transform inside the mask.
    """
    dist = cv2.distanceTransform(mask_bin, distanceType=cv2.DIST_L2, maskSize=5)
    if dist.max() > 0:
        dist_norm = dist / dist.max()
    else:
        dist_norm = dist
    depth = dist_norm * max_depth
    return depth


def mask_to_point_cloud(
    depth: np.ndarray,
    img_rgb: np.ndarray,
    mask_bin: np.ndarray,
    pixel_size: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert depth + mask into point cloud arrays (points, colours).
    """
    ys, xs = np.where(mask_bin > 0)
    if len(xs) == 0:
        raise RuntimeError("Empty ulcer mask; cannot build point cloud.")

    zs = depth[ys, xs]

    xs_3d = xs.astype(np.float32) * pixel_size
    ys_3d = ys.astype(np.float32) * pixel_size

    points = np.stack([xs_3d, ys_3d, zs.astype(np.float32)], axis=1)
    colors = img_rgb[ys, xs].astype(np.float32) / 255.0
    return points, colors


def build_and_denoise_pc(points: np.ndarray, colors: np.ndarray) -> o3d.geometry.PointCloud:
    """
    Build Open3D point cloud and apply simple radius outlier removal.
    """
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(points)
    pc.colors = o3d.utility.Vector3dVector(colors)

    # radius outlier removal
    _, ind = pc.remove_radius_outlier(nb_points=16, radius=1.0)
    pc_clean = pc.select_by_index(ind)
    return pc_clean


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main() -> None:
    print("=== Build pseudo-3D dataset for all available cases ===")
    print(f" FOOT_ROOT     : {FOOT_ROOT}")
    print(f" MASK_SEED_DIR : {MASK_SEED_DIR}")
    print(f" MASK_PSEUDO_DIR: {MASK_PSEUDO_DIR}")
    print(f" PC3D_OUT_DIR  : {PC3D_OUT_DIR}")
    print(f" Using pseudo masks: {USE_PSEUDO_MASKS}")

    cases = collect_cases(use_pseudo=USE_PSEUDO_MASKS)
    print(f"Found {len(cases)} (image, mask) pairs.")

    if not cases:
        print("No cases processed, nothing to save.")
        return

    os.makedirs(PC3D_OUT_DIR, exist_ok=True)

    for idx, (grade, img_id, img_path, mask_path) in enumerate(cases, start=1):
        print(f"[{idx}/{len(cases)}] {grade} id={img_id} "
              f"img={os.path.basename(img_path)} mask={os.path.basename(mask_path)}")

        img_rgb, mask_bin = load_image_and_mask(img_path, mask_path)
        depth = make_pseudo_depth(mask_bin, max_depth=5.0)
        points, colors = mask_to_point_cloud(depth, img_rgb, mask_bin)
        pc_clean = build_and_denoise_pc(points, colors)

        out_name = f"{grade}_id{img_id}_pc_clean.ply"
        out_path = os.path.join(PC3D_OUT_DIR, out_name)
        o3d.io.write_point_cloud(out_path, pc_clean)

    print(f"Done. Saved {len(cases)} point clouds into {PC3D_OUT_DIR}")


if __name__ == "__main__":
    main()