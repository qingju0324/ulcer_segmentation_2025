import os
import random

import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch

from segment_anything import sam_model_registry, SamPredictor

# -------------------------------------------------------------
# Paths
# -------------------------------------------------------------

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ROOT_DIR = ".../ulcer_segmentation_2025"

FOOT_ROOT = os.path.join(ROOT_DIR, "data_foot_ulcer")
MASK_SEED_DIR = os.path.join(FOOT_ROOT, "masks_seed")
MASK_PSEUDO_DIR = os.path.join(FOOT_ROOT, "masks_pseudo")

SAM_CHECKPOINT = os.path.join(ROOT_DIR, "models", "sam_vit_b_01ec64.pth")
SAM_MODEL_TYPE = "vit_b"


# -------------------------------------------------------------
# Helpers
# -------------------------------------------------------------

def get_device() -> torch.device:
    """Select best available device (MPS on Apple, then CUDA, then CPU)."""
    if torch.backends.mps.is_available():
        print("Using device: MPS (Apple Silicon)")
        return torch.device("mps")
    if torch.cuda.is_available():
        print("Using device: CUDA")
        return torch.device("cuda")
    print("Using device: CPU")
    return torch.device("cpu")


def compute_bbox_from_mask(mask: np.ndarray):
    """
    Compute a tight bounding box [x0, y0, x1, y1] from a binary mask.
    Returns None if the mask is empty.
    """
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    return np.array([x0, y0, x1, y1])


def collect_ulcer_samples():
    """
    Scan all Grade folders under data_foot_ulcer and collect samples that
    have either a seed mask or a pseudo mask.

    Returns:
        samples: list of (grade, image_name, mask_path, mask_type)
                 mask_type in {"seed", "pseudo"}
    """
    if not os.path.isdir(FOOT_ROOT):
        raise RuntimeError(f"Foot-ulcer root not found: {FOOT_ROOT}")

    grade_folders = [
        d for d in os.listdir(FOOT_ROOT)
        if d.lower().startswith("grade")
        and os.path.isdir(os.path.join(FOOT_ROOT, d))
    ]
    grade_folders.sort()

    samples = []

    for grade in grade_folders:
        grade_dir = os.path.join(FOOT_ROOT, grade)
        image_names = [
            f for f in os.listdir(grade_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        image_names.sort()

        for img_name in image_names:
            stem, _ = os.path.splitext(img_name)

            seed_mask_path = os.path.join(MASK_SEED_DIR, stem + ".png")
            pseudo_mask_path = os.path.join(MASK_PSEUDO_DIR, stem + ".png")

            # Priority: seed mask > pseudo mask
            if os.path.exists(seed_mask_path):
                samples.append((grade, img_name, seed_mask_path, "seed"))
            elif os.path.exists(pseudo_mask_path):
                samples.append((grade, img_name, pseudo_mask_path, "pseudo"))

    if not samples:
        raise RuntimeError(
            "No image with seed/pseudo masks found. "
            "Check masks_seed/ and masks_pseudo/ directories."
        )

    print(f"[sam_ulcer_demo] Collected {len(samples)} samples "
          f"(seed+pseudo) across grades: {grade_folders}")
    return samples


def overlay_mask(img_rgb: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    """
    Overlay a boolean mask on top of the RGB image using red color.
    """
    overlay = img_rgb.copy().astype(np.float32) / 255.0
    overlay[mask_bool] = [1.0, 0.0, 0.0]  # red
    return overlay


# -------------------------------------------------------------
# Main
# -------------------------------------------------------------

def main():
    device = get_device()

    # Load SAM model
    sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
    sam.to(device=device)
    predictor = SamPredictor(sam)

    # Collect all possible (image, mask) pairs
    samples = collect_ulcer_samples()

    # Randomly pick one sample each time you run this script
    grade, img_name, mask_path, mask_type = random.choice(samples)

    img_path = os.path.join(FOOT_ROOT, grade, img_name)
    print(f"Selected sample: grade={grade}, image={img_name}, "
          f"mask_type={mask_type}, mask_path={mask_path}")

    # Load image and mask
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read image: {img_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if gt_mask is None:
        raise RuntimeError(f"Failed to read mask: {mask_path}")

    # Ensure sizes match
    if gt_mask.shape != img_rgb.shape[:2]:
        gt_mask = cv2.resize(
            gt_mask,
            (img_rgb.shape[1], img_rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    # Compute bounding box from GT mask
    bbox = compute_bbox_from_mask(gt_mask)
    if bbox is None:
        raise RuntimeError("Mask is empty, cannot compute bounding box.")

    print(f"Using bbox prompt: {bbox}")

    # Run SAM
    predictor.set_image(img_rgb)
    masks, scores, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=bbox[None, :],  # (1, 4)
        multimask_output=True,
    )

    best_idx = int(np.argmax(scores))
    sam_mask = masks[best_idx]          # bool array (H, W)
    sam_overlay = overlay_mask(img_rgb, sam_mask)

    # For display: binarise GT mask too
    gt_mask_bool = (gt_mask > 127)

    # ---------------------------------------------------------
    # Visualisation
    # ---------------------------------------------------------
    plt.figure(figsize=(14, 4))

    plt.subplot(1, 4, 1)
    plt.title("Input ulcer image")
    plt.imshow(img_rgb)
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.title(f"GT mask ({mask_type})")
    plt.imshow(gt_mask_bool, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.title("SAM predicted mask")
    plt.imshow(sam_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.title("Prediction overlay")
    plt.imshow(sam_overlay)
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

