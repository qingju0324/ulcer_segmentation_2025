# src/pc3d/pc3d_stats.py

import os
import csv
import re
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import open3d as o3d

from config_3d import ROOT_DIR, PC3D_OUT_DIR


def parse_grade_and_id(name: str):
    """
    Try to parse grade number and image id from a filename.

    Examples that will work:
        'grade1_id64_clean'  -> grade=1, img_id=64
        'Grade5_img36_raw'   -> grade=5, img_id=36
    If pattern is not found, returns (None, None).
    """
    grade = None
    img_id = None

    # case-insensitive search for 'grade<number>'
    m_grade = re.search(r"[Gg]rade(\d+)", name)
    if m_grade:
        try:
            grade = int(m_grade.group(1))
        except ValueError:
            grade = None

    # search for 'id<number>' or '<number>.jpg/.png'
    m_id = re.search(r"[Ii][Dd](\d+)", name)
    if m_id:
        try:
            img_id = int(m_id.group(1))
        except ValueError:
            img_id = None

    return grade, img_id


def collect_clean_ply_files(pc3d_dir: str) -> List[Path]:
    """
    Collect all denoised point clouds.

    By convention we use '*_clean.ply' as the suffix,
    but if nothing matches we fall back to '*.ply'.
    """
    pc_dir = Path(pc3d_dir)
    clean_files = sorted(pc_dir.glob("*_clean.ply"))

    if not clean_files:
        # Fallback: use all .ply files
        clean_files = sorted(pc_dir.glob("*.ply"))

    return clean_files


def compute_stats_for_cloud(ply_path: Path) -> Dict[str, Any]:
    """
    Load one point cloud and compute basic statistics.
    """
    pc = o3d.io.read_point_cloud(str(ply_path))
    pts = np.asarray(pc.points)

    if pts.size == 0:
        raise RuntimeError(f"Point cloud is empty: {ply_path}")

    n_points = pts.shape[0]
    z_vals = pts[:, 2]

    # Axis-aligned bounding box
    bbox = pc.get_axis_aligned_bounding_box()
    extent = np.asarray(bbox.get_extent(), dtype=float)  # (dx, dy, dz)
    bbox_volume = float(extent.prod())

    mean_depth = float(z_vals.mean())
    max_depth = float(z_vals.max())

    grade, img_id = parse_grade_and_id(ply_path.stem)

    return {
        "filename": ply_path.name,
        "grade": grade,
        "img_id": img_id,
        "n_points": n_points,
        "bbox_dx": extent[0],
        "bbox_dy": extent[1],
        "bbox_dz": extent[2],
        "bbox_volume": bbox_volume,
        "mean_depth": mean_depth,
        "max_depth": max_depth,
    }


def main() -> None:
    print("=== pc3d_stats: compute statistics over denoised ulcer point clouds ===")
    print(f"ROOT_DIR    : {ROOT_DIR}")
    print(f"PC3D_OUT_DIR: {PC3D_OUT_DIR}")

    ply_files = collect_clean_ply_files(PC3D_OUT_DIR)

    if not ply_files:
        print("No .ply files found in PC3D_OUT_DIR. "
              "Run build_pc3d_dataset.py first.")
        return

    print(f"Found {len(ply_files)} point clouds to analyse.\n")

    stats: List[Dict[str, Any]] = []

    for i, ply_path in enumerate(ply_files, start=1):
        print(f"[{i}/{len(ply_files)}] Processing {ply_path.name} ...")
        try:
            row = compute_stats_for_cloud(ply_path)
            stats.append(row)
        except Exception as e:
            print(f"  !! Failed to process {ply_path.name}: {e}")

    if not stats:
        print("No valid point clouds processed, nothing to save.")
        return

    # Output CSV
    csv_path = Path(PC3D_OUT_DIR) / "pc3d_stats.csv"
    fieldnames = [
        "filename",
        "grade",
        "img_id",
        "n_points",
        "bbox_dx",
        "bbox_dy",
        "bbox_dz",
        "bbox_volume",
        "mean_depth",
        "max_depth",
    ]

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in stats:
            writer.writerow(row)

    print(f"\nSaved statistics for {len(stats)} clouds to: {csv_path}")

    # Simple global summary
    n_points_all = [r["n_points"] for r in stats]
    volumes_all = [r["bbox_volume"] for r in stats]

    print("\n==== Global summary ====")
    print(f"Mean #points : {np.mean(n_points_all):.1f}")
    print(f"Min  #points : {np.min(n_points_all)}")
    print(f"Max  #points : {np.max(n_points_all)}")
    print(f"Mean bbox volume: {np.mean(volumes_all):.3f}")


if __name__ == "__main__":
    main()