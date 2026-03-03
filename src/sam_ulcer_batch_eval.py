import os

import cv2
import numpy as np
import torch

from segment_anything import sam_model_registry, SamPredictor

# -------------------------------------------------------------
# Paths
# -------------------------------------------------------------

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def dice_score(gt: np.ndarray, pred: np.ndarray, eps: float = 1e-6) -> float:
    """
    Compute Dice score between two boolean masks.
    """
    gt_bool = gt.astype(bool)
    pred_bool = pred.astype(bool)

    intersection = np.logical_and(gt_bool, pred_bool).sum()
    union = gt_bool.sum() + pred_bool.sum()

    if union == 0:
        # Edge case: no positive pixels in either mask
        return 1.0

    return (2.0 * intersection + eps) / (union + eps)


def collect_ulcer_samples():
    """
    Collect all (image, mask) pairs across Grade folders that have either
    a seed mask or a pseudo mask.

    Returns:
        samples: list of (img_path, mask_path, mask_type)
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

            img_path = os.path.join(grade_dir, img_name)

            # Priority: seed mask > pseudo mask
            if os.path.exists(seed_mask_path):
                samples.append((img_path, seed_mask_path, "seed"))
            elif os.path.exists(pseudo_mask_path):
                samples.append((img_path, pseudo_mask_path, "pseudo"))

    if not samples:
        raise RuntimeError(
            "No image with seed/pseudo masks found. "
            "Check masks_seed/ and masks_pseudo/ directories."
        )

    print(f"[sam_ulcer_batch_eval] Found {len(samples)} images with masks.")
    return samples


# -------------------------------------------------------------
# Main evaluation
# -------------------------------------------------------------

def main():
    device = get_device()

    # Load SAM model
    sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
    sam.to(device=device)
    predictor = SamPredictor(sam)

    samples = collect_ulcer_samples()

    dice_all = []
    dice_seed = []
    dice_pseudo = []

    for img_path, mask_path, mask_type in samples:
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"[Warning] Failed to read image: {img_path}, skip.")
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if gt_mask is None:
            print(f"[Warning] Failed to read mask: {mask_path}, skip.")
            continue

        # Ensure same size
        if gt_mask.shape != img_rgb.shape[:2]:
            gt_mask = cv2.resize(
                gt_mask,
                (img_rgb.shape[1], img_rgb.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        bbox = compute_bbox_from_mask(gt_mask)
        if bbox is None:
            print(f"[Warning] Empty mask for {img_path}, skip.")
            continue

        predictor.set_image(img_rgb)
        masks, scores, _ = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=bbox[None, :],  # (1, 4)
            multimask_output=True,
        )

        best_idx = int(np.argmax(scores))
        sam_mask = masks[best_idx]  # bool array (H, W)

        d = dice_score(gt_mask > 127, sam_mask)
        dice_all.append(d)
        if mask_type == "seed":
            dice_seed.append(d)
        else:
            dice_pseudo.append(d)

    if not dice_all:
        print("No valid samples were evaluated.")
        return

    mean_all = float(np.mean(dice_all))
    mean_seed = float(np.mean(dice_seed)) if dice_seed else None
    mean_pseudo = float(np.mean(dice_pseudo)) if dice_pseudo else None

    print("\n========== SAM batch evaluation ==========")
    print(f"Total evaluated samples : {len(dice_all)}")
    print(f"Mean Dice (all masks)   : {mean_all:.4f}")
    if mean_seed is not None:
        print(f"Mean Dice (seed masks)  : {mean_seed:.4f} "
              f"(n={len(dice_seed)})")
    if mean_pseudo is not None:
        print(f"Mean Dice (pseudo masks): {mean_pseudo:.4f} "
              f"(n={len(dice_pseudo)})")
    print("==========================================\n")


if __name__ == "__main__":
    main()
