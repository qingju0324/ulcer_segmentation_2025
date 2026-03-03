import os
from typing import Tuple

import cv2
import numpy as np
import open3d as o3d

from config_3d import IMG_PATH, MASK_PATH, PC3D_OUT_DIR


def load_image_and_mask() -> Tuple[np.ndarray, np.ndarray]:
    """Load RGB image and binary ulcer mask."""
    img_bgr = cv2.imread(IMG_PATH)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read image: {IMG_PATH}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    mask_gray = cv2.imread(MASK_PATH, cv2.IMREAD_GRAYSCALE)
    if mask_gray is None:
        raise RuntimeError(f"Failed to read mask: {MASK_PATH}")

    # Binarise mask: 0 / 1
    mask_bin = (mask_gray > 127).astype(np.uint8)

    print(f"Loaded image shape: {img_rgb.shape}, mask shape: {mask_bin.shape}")
    return img_rgb, mask_bin


def make_pseudo_depth(mask_bin: np.ndarray, max_depth: float = 5.0) -> np.ndarray:
    """
    Create a pseudo depth map inside the ulcer region.

    Idea: use distance transform inside the mask.
    Larger distance to boundary -> larger depth.
    """
    # distanceTransform expects 8-bit single-channel, non-zero region as foreground
    dist = cv2.distanceTransform(mask_bin, distanceType=cv2.DIST_L2, maskSize=5)

    if dist.max() > 0:
        dist_norm = dist / dist.max()
    else:
        dist_norm = dist

    depth = dist_norm * max_depth  # depth in arbitrary units
    return depth


def mask_to_point_cloud(
    depth: np.ndarray,
    img_rgb: np.ndarray,
    mask_bin: np.ndarray,
    pixel_size: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert masked depth map to point cloud.

    Returns:
        points: (N, 3) array of XYZ
        colors: (N, 3) array of RGB in [0, 1]
    """
    ys, xs = np.where(mask_bin > 0)
    if len(xs) == 0:
        raise RuntimeError("Ulcer mask is empty; cannot build point cloud.")

    zs = depth[ys, xs]

    # Simple pinhole model: x,y are just scaled pixel coordinates
    xs_3d = xs.astype(np.float32) * pixel_size
    ys_3d = ys.astype(np.float32) * pixel_size

    points = np.stack([xs_3d, ys_3d, zs.astype(np.float32)], axis=1)

    colors = img_rgb[ys, xs].astype(np.float32) / 255.0
    return points, colors


def build_and_denoise_point_cloud(
    points: np.ndarray,
    colors: np.ndarray,
) -> Tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud]:
    """
    Build Open3D point cloud and apply a simple radius outlier removal.
    """
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(points)
    pc.colors = o3d.utility.Vector3dVector(colors)

    # Simple denoising: remove sparse outliers
    # nb_points: minimum neighbors; radius: search radius
    cl, ind = pc.remove_radius_outlier(nb_points=16, radius=1.0)
    pc_clean = pc.select_by_index(ind)

    return pc, pc_clean


def main() -> None:
    print("=== Ulcer pseudo-3D demo (image + mask -> point cloud) ===")
    print(f"Image path: {IMG_PATH}")
    print(f"Mask  path: {MASK_PATH}")
    print(f"Output dir: {PC3D_OUT_DIR}")

    img_rgb, mask_bin = load_image_and_mask()
    depth = make_pseudo_depth(mask_bin, max_depth=5.0)

    points, colors = mask_to_point_cloud(depth, img_rgb, mask_bin)
    print(f"Point cloud size: {points.shape[0]} points")

    pc_raw, pc_clean = build_and_denoise_point_cloud(points, colors)

    raw_path = os.path.join(PC3D_OUT_DIR, "ulcer_pc_raw.ply")
    clean_path = os.path.join(PC3D_OUT_DIR, "ulcer_pc_clean.ply")

    o3d.io.write_point_cloud(raw_path, pc_raw)
    o3d.io.write_point_cloud(clean_path, pc_clean)

    print(f"Saved raw point cloud   to: {raw_path}")
    print(f"Saved cleaned point cloud to: {clean_path}")

    # Visualise denoised point cloud
    o3d.visualization.draw_geometries(
        [pc_clean],
        window_name="Ulcer pseudo-3D (denoised)",
        width=800,
        height=600,
    )


if __name__ == "__main__":
    main()