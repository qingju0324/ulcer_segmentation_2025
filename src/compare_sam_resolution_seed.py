# src/compare_sam_resolution_seed.py

import os
import csv
import numpy as np
import cv2
import torch

from segment_anything import sam_model_registry, SamPredictor


# ---------------------- Paths & config ----------------------

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FOOT_ROOT = os.path.join(ROOT_DIR, "data_foot_ulcer")
MASK_SEED_DIR = os.path.join(FOOT_ROOT, "masks_seed")

SAM_CHECKPOINT = os.path.join(ROOT_DIR, "models", "sam_vit_b_01ec64.pth")
SAM_MODEL_TYPE = "vit_b"

# low-resolution size for the experiment
LOW_SIZE = (256, 256)  # (H, W)


# ---------------------- Utils ----------------------

def get_device() -> torch.device:
    """Select best available device."""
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
    Compute tight bounding box [x0, y0, x1, y1] from a binary mask.
    Returns None if mask is empty.
    """
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def compute_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = pred.sum() + gt.sum()
    if union == 0:
        return 1.0
    return 2.0 * inter / union


def compute_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return inter / union


def find_image_for_id(image_id: str):
    """
    Given an image id (e.g. '20'), search Grade1..Grade6 folders
    and return (image_path, grade_name).
    """
    for i in range(1, 7):
        grade = f"Grade{i}"
        path = os.path.join(FOOT_ROOT, grade, f"{image_id}.jpg")
        if os.path.exists(path):
            return path, grade
    raise FileNotFoundError(f"Image {image_id}.jpg not found in any Grade folder")


def load_sam(device: torch.device) -> SamPredictor:
    """Load SAM model and create predictor."""
    if not os.path.exists(SAM_CHECKPOINT):
        raise RuntimeError(f"SAM checkpoint not found: {SAM_CHECKPOINT}")

    sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
    sam.to(device)
    predictor = SamPredictor(sam)
    print(f"Loaded SAM from: {SAM_CHECKPOINT}")
    return predictor


# ---------------------- Core evaluation ----------------------

def eval_one_image(image_id: str, predictor: SamPredictor):
    """
    Evaluate SAM at high and low input resolution on a single seed image.
    Returns a dict with metrics.
    """
    img_path, grade = find_image_for_id(image_id)

    # load image (BGR) and convert to RGB
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read image: {img_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # load GT seed mask
    gt_path = os.path.join(MASK_SEED_DIR, f"{image_id}.png")
    gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    if gt_mask is None:
        raise RuntimeError(f"Failed to read GT mask: {gt_path}")

    # make sure GT mask has same size as image
    H, W, _ = img_rgb.shape
    if gt_mask.shape != (H, W):
        gt_mask = cv2.resize(gt_mask, (W, H), interpolation=cv2.INTER_NEAREST)

    gt_bin = (gt_mask > 0).astype(np.uint8)
    gt_area = int(gt_bin.sum())

    # ===== High-resolution SAM =====
    bbox_high = compute_bbox_from_mask(gt_bin)
    if bbox_high is None:
        # no GT ulcer, skip
        sam_high_mask = np.zeros_like(gt_bin, dtype=np.uint8)
    else:
        predictor.set_image(img_rgb)
        masks, scores, _ = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=bbox_high[None, :],
            multimask_output=True,
        )
        best_idx = int(np.argmax(scores))
        sam_high_mask = masks[best_idx].astype(np.uint8)

    high_area = int(sam_high_mask.sum())
    high_area_err = (
        (high_area - gt_area) / gt_area * 100.0 if gt_area > 0 else 0.0
    )
    high_dice = compute_dice(sam_high_mask, gt_bin)
    high_iou = compute_iou(sam_high_mask, gt_bin)

    # ===== Low-resolution SAM =====
    # resize image & GT to LOW_SIZE
    low_H, low_W = LOW_SIZE
    img_low = cv2.resize(
        img_rgb, (low_W, low_H), interpolation=cv2.INTER_LINEAR
    )
    gt_low = cv2.resize(
        gt_bin.astype(np.uint8) * 255,
        (low_W, low_H),
        interpolation=cv2.INTER_NEAREST,
    )
    gt_low_bin = (gt_low > 0).astype(np.uint8)

    bbox_low = compute_bbox_from_mask(gt_low_bin)
    if bbox_low is None:
        sam_low_big = np.zeros_like(gt_bin, dtype=np.uint8)
    else:
        predictor.set_image(img_low)
        masks_low, scores_low, _ = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=bbox_low[None, :],
            multimask_output=True,
        )
        best_low_idx = int(np.argmax(scores_low))
        sam_low_small = masks_low[best_low_idx].astype(np.uint8)

        # resize low-res mask back to original image size
        sam_low_big = cv2.resize(
            sam_low_small.astype(np.uint8) * 255,
            (W, H),
            interpolation=cv2.INTER_NEAREST,
        )
        sam_low_big = (sam_low_big > 0).astype(np.uint8)

    low_area = int(sam_low_big.sum())
    low_area_err = (
        (low_area - gt_area) / gt_area * 100.0 if gt_area > 0 else 0.0
    )
    low_dice = compute_dice(sam_low_big, gt_bin)
    low_iou = compute_iou(sam_low_big, gt_bin)

    print(f"Image {image_id} ({grade})")
    print(f"  GT area        : {gt_area}")
    print(f"  High area      : {high_area} (error {high_area_err:+.2f} %)")
    print(f"  Low  area      : {low_area} (error {low_area_err:+.2f} %)")
    print(f"  High Dice/IoU  : {high_dice:.4f} / {high_iou:.4f}")
    print(f"  Low  Dice/IoU  : {low_dice:.4f} / {low_iou:.4f}")
    print("-" * 60)

    return {
        "image_id": image_id,
        "grade": grade,
        "gt_area": gt_area,
        "high_area": high_area,
        "high_area_err": high_area_err,
        "high_dice": high_dice,
        "high_iou": high_iou,
        "low_area": low_area,
        "low_area_err": low_area_err,
        "low_dice": low_dice,
        "low_iou": low_iou,
    }


# ---------------------- Main ----------------------

def main():
    device = get_device()
    predictor = load_sam(device)

    # collect all seed mask ids
    mask_files = [
        f for f in os.listdir(MASK_SEED_DIR)
        if f.lower().endswith(".png")
    ]
    image_ids = sorted(
        [os.path.splitext(f)[0] for f in mask_files],
        key=lambda x: int(x)  # sort numerically
    )

    print(f"Found {len(image_ids)} seed masks.")

    rows = []

    sum_high_dice = 0.0
    sum_low_dice = 0.0
    sum_high_iou = 0.0
    sum_low_iou = 0.0
    sum_high_area_err = 0.0
    sum_low_area_err = 0.0

    for idx, img_id in enumerate(image_ids, start=1):
        print(f"[{idx}/{len(image_ids)}] Processing {img_id} ...")
        res = eval_one_image(img_id, predictor)
        rows.append(res)

        sum_high_dice += res["high_dice"]
        sum_low_dice += res["low_dice"]
        sum_high_iou += res["high_iou"]
        sum_low_iou += res["low_iou"]
        sum_high_area_err += abs(res["high_area_err"])
        sum_low_area_err += abs(res["low_area_err"])

    n = len(image_ids)
    mean_high_dice = sum_high_dice / n
    mean_low_dice = sum_low_dice / n
    mean_high_iou = sum_high_iou / n
    mean_low_iou = sum_low_iou / n
    mean_high_area_err = sum_high_area_err / n
    mean_low_area_err = sum_low_area_err / n

    print("========== Global summary over seed images (SAM @ two resolutions) ==========")
    print(f"Samples evaluated        : {n}")
    print(f"High-res mean Dice       : {mean_high_dice:.4f}")
    print(f"Low-res  mean Dice       : {mean_low_dice:.4f}")
    print(f"High-res mean IoU        : {mean_high_iou:.4f}")
    print(f"Low-res  mean IoU        : {mean_low_iou:.4f}")
    print(f"High-res mean |area err| : {mean_high_area_err:.2f} %")
    print(f"Low-res  mean |area err| : {mean_low_area_err:.2f} %")

    # save CSV
    out_dir = os.path.join(ROOT_DIR, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "sam_resolution_seed_comparison.csv")

    fieldnames = [
        "image_id", "grade", "gt_area",
        "high_area", "high_area_err", "high_dice", "high_iou",
        "low_area", "low_area_err", "low_dice", "low_iou",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()