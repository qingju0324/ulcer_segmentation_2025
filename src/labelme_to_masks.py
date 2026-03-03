import os
import json

import numpy as np
import cv2
from labelme.utils import shapes_to_label

# Project root: .../ulcer_segmentation_2025
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Foot ulcer data root (parallel to "data" folder)
# i.e. ROOT_DIR/data_foot_ulcer
FOOT_ROOT = os.path.join(ROOT_DIR, "data_foot_ulcer")

GRADES = ["Grade1", "Grade2", "Grade3", "Grade4", "Grade5", "Grade6"]

# Output directory for generated masks
OUT_MASK_DIR = os.path.join(FOOT_ROOT, "masks_seed")
os.makedirs(OUT_MASK_DIR, exist_ok=True)


def process_one_json(json_path: str):
    """
    Convert a single labelme JSON file to a binary mask PNG.
    Assumes there is a label named 'ulcer'.
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    img_h = data["imageHeight"]
    img_w = data["imageWidth"]
    shapes = data["shapes"]

    # Map label names to integer values
    # background = 0, ulcer = 1
    label_name_to_value = {"_background_": 0, "ulcer": 1}

    label_img, _ = shapes_to_label(
        img_shape=(img_h, img_w),
        shapes=shapes,
        label_name_to_value=label_name_to_value,
    )

    # Binary mask for ulcer class
    mask = (label_img == 1).astype(np.uint8) * 255

    # Use the original image filename (without extension) as mask name
    image_path = data["imagePath"]  # e.g. "4.jpg"
    base_name, _ = os.path.splitext(os.path.basename(image_path))
    out_path = os.path.join(OUT_MASK_DIR, f"{base_name}.png")

    cv2.imwrite(out_path, mask)
    print(f"Saved mask: {out_path}")


def main():
    print(f"ROOT_DIR: {ROOT_DIR}")
    print(f"FOOT_ROOT: {FOOT_ROOT}")
    print(f"Writing masks to: {OUT_MASK_DIR}")

    for grade in GRADES:
        grade_dir = os.path.join(FOOT_ROOT, grade)
        if not os.path.isdir(grade_dir):
            print(f"[Warning] Grade dir not found: {grade_dir}, skipping.")
            continue

        for fname in os.listdir(grade_dir):
            if fname.lower().endswith(".json"):
                json_path = os.path.join(grade_dir, fname)
                print(f"Processing: {json_path}")
                process_one_json(json_path)

    print("Done.")


if __name__ == "__main__":
    main()
