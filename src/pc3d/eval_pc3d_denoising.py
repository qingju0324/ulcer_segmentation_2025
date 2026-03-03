# src/pc3d/eval_pc3d_denoising.py

import os
import csv
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import open3d as o3d

from config_3d import ROOT_DIR, PC3D_OUT_DIR


# List of parameter settings to evaluate
# Each entry: (tag, nb_points, radius)
DENOISE_PARAMS: List[Tuple[str, int, float]] = [
    ("n8_r0.5", 8, 0.5),
    ("n16_r1.0", 16, 1.0),
    ("n24_r1.5", 24, 1.5),
]


def collect_raw_ply_files(pc3d_dir: str) -> List[Path]:
    """
    Collect raw point clouds. By convention we use '*_raw.ply'.

    If none are found, we fall back to all '.ply' files.
    """
    pc_dir = Path(pc3d_dir)
    raw_files = sorted(pc_dir.glob("*_raw.ply"))
    if not raw_files:
        raw_files = sorted(pc_dir.glob("*.ply"))
    return raw_files


def eval_one_cloud(ply_path: Path) -> List[Dict]:
    """
    Evaluate all denoising parameter settings on a single raw point cloud.

    Returns a list of result dictionaries, one row per parameter.
    """
    pc_raw = o3d.io.read_point_cloud(str(ply_path))
    pts_raw = np.asarray(pc_raw.points)

    if pts_raw.size == 0:
        raise RuntimeError(f"Point cloud is empty: {ply_path}")

    n_before = pts_raw.shape[0]
    bbox_raw = pc_raw.get_axis_aligned_bounding_box()
    vol_before = float(np.prod(bbox_raw.get_extent()))

    rows: List[Dict] = []

    for tag, nb_points, radius in DENOISE_PARAMS:
        # Work on a copy of the raw cloud
        pc = deepcopy(pc_raw)

        # Radius outlier removal
        _, ind = pc.remove_radius_outlier(
            nb_points=nb_points,
            radius=radius,
        )
        pc_clean = pc.select_by_index(ind)
        pts_clean = np.asarray(pc_clean.points)

        n_after = pts_clean.shape[0]
        if n_after == 0:
            vol_after = 0.0
        else:
            bbox_clean = pc_clean.get_axis_aligned_bounding_box()
            vol_after = float(np.prod(bbox_clean.get_extent()))

        keep_ratio = n_after / n_before
        vol_ratio = vol_after / vol_before if vol_before > 0 else 0.0

        rows.append(
            {
                "filename": ply_path.name,
                "param_tag": tag,
                "nb_points": nb_points,
                "radius": radius,
                "n_before": n_before,
                "n_after": n_after,
                "keep_ratio": keep_ratio,
                "vol_before": vol_before,
                "vol_after": vol_after,
                "vol_ratio": vol_ratio,
            }
        )

    return rows


def main() -> None:
    print("=== eval_pc3d_denoising: parameter study for 3D denoising ===")
    print(f"ROOT_DIR    : {ROOT_DIR}")
    print(f"PC3D_OUT_DIR: {PC3D_OUT_DIR}")
    print(f"Params to evaluate: {DENOISE_PARAMS}\n")

    ply_files = collect_raw_ply_files(PC3D_OUT_DIR)
    if not ply_files:
        print("No raw .ply files found. "
              "Run build_pc3d_dataset.py first (it should save *_raw.ply).")
        return

    all_rows: List[Dict] = []

    for i, ply_path in enumerate(ply_files, start=1):
        print(f"[{i}/{len(ply_files)}] {ply_path.name}")
        try:
            rows = eval_one_cloud(ply_path)
            all_rows.extend(rows)
        except Exception as e:
            print(f"  !! Failed to process {ply_path.name}: {e}")

    if not all_rows:
        print("No results to save.")
        return

    # Save per-cloud results
    csv_path = Path(PC3D_OUT_DIR) / "pc3d_denoise_eval.csv"
    fieldnames = [
        "filename",
        "param_tag",
        "nb_points",
        "radius",
        "n_before",
        "n_after",
        "keep_ratio",
        "vol_before",
        "vol_after",
        "vol_ratio",
    ]

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)

    print(f"\nSaved denoising evaluation to: {csv_path}")

    # Aggregate summary per parameter setting
    summary: Dict[str, Dict[str, List[float]]] = {}
    for row in all_rows:
        tag = row["param_tag"]
        if tag not in summary:
            summary[tag] = {"keep_ratios": [], "vol_ratios": []}
        summary[tag]["keep_ratios"].append(row["keep_ratio"])
        summary[tag]["vol_ratios"].append(row["vol_ratio"])

    print("\n==== Global summary per parameter ====")
    for tag, agg in summary.items():
        keep_arr = np.asarray(agg["keep_ratios"])
        vol_arr = np.asarray(agg["vol_ratios"])
        print(
            f"{tag}: "
            f"mean keep_ratio={keep_arr.mean():.3f}, "
            f"mean vol_ratio={vol_arr.mean():.3f}"
        )


if __name__ == "__main__":
    main()