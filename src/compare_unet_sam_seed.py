import os
import csv

import cv2
import numpy as np
import torch

from unet import UNet
from segment_anything import sam_model_registry, SamPredictor


# ----------------------------- Paths -----------------------------

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FOOT_ROOT = os.path.join(ROOT_DIR, "data_foot_ulcer")
MASK_SEED_DIR = os.path.join(FOOT_ROOT, "masks_seed")

# U-Net checkpoint: you MAY need to change this filename
UNET_CKPT = os.path.join(
    ROOT_DIR,
    "outputs",
    "ulcer_unet_full",
    "ulcer_unet_full_epoch_40.pth",   # <--- change to your actual best U-Net model
)

# SAM checkpoint (same as in your sam_ulcer_demo.py)
SAM_CHECKPOINT = os.path.join(ROOT_DIR, "models", "sam_vit_b_01ec64.pth")
SAM_MODEL_TYPE = "vit_b"

# Image size used for U-Net input (must match your training)
IMAGE_SIZE = (256, 256)  

# Optional: limit number of images for quick testing; set to None to use all
MAX_SAMPLES = None

# CSV output file
CSV_PATH = os.path.join(ROOT_DIR, "outputs", "unet_sam_seed_comparison.csv")


# --------------------------- Utilities ---------------------------

def get_device() -> torch.device:
    """Return the best available device."""
    if torch.backends.mps.is_available():
        print("Using device: MPS (Apple Silicon)")
        return torch.device("mps")
    if torch.cuda.is_available():
        print("Using device: CUDA")
        return torch.device("cuda")
    print("Using device: CPU")
    return torch.device("cpu")


def dice_score(gt: np.ndarray, pred: np.ndarray, eps: float = 1e-6) -> float:
    """Compute Dice score between two boolean masks."""
    gt = gt.astype(bool)
    pred = pred.astype(bool)

    intersection = np.logical_and(gt, pred).sum()
    union = gt.sum() + pred.sum()

    if union == 0:
        # no positive pixels in both masks
        return 1.0
    return float((2.0 * intersection + eps) / (union + eps))


def iou_score(gt: np.ndarray, pred: np.ndarray, eps: float = 1e-6) -> float:
    """Compute IoU (Jaccard index) between two boolean masks."""
    gt = gt.astype(bool)
    pred = pred.astype(bool)

    intersection = np.logical_and(gt, pred).sum()
    union = np.logical_or(gt, pred).sum()

    if union == 0:
        return 1.0
    return float((intersection + eps) / (union + eps))


def compute_bbox_from_mask(mask: np.ndarray):
    """
    Compute a tight bounding box [x0, y0, x1, y1] from a binary mask.
    Returns None if mask is empty.
    """
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def find_image_for_stem(stem: str) -> str:
    """
    Given a stem like '4', search all Grade folders for 4.jpg / 4.JPG / 4.png etc.
    Returns the full image path or raises RuntimeError if not found.
    """
    exts = [".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"]
    grade_folders = [
        d for d in os.listdir(FOOT_ROOT)
        if d.lower().startswith("grade")
        and os.path.isdir(os.path.join(FOOT_ROOT, d))
    ]
    grade_folders.sort()

    for grade in grade_folders:
        gdir = os.path.join(FOOT_ROOT, grade)
        for ext in exts:
            candidate = os.path.join(gdir, stem + ext)
            if os.path.exists(candidate):
                return candidate

    raise RuntimeError(f"No image found for stem '{stem}' in any Grade folder.")


def collect_seed_samples():
    """
    Collect all (image_path, mask_path, stem) pairs for manually labelled seed masks.
    """
    mask_files = [
        f for f in os.listdir(MASK_SEED_DIR)
        if f.lower().endswith(".png")
    ]
    mask_files.sort()

    samples = []
    for mf in mask_files:
        stem, _ = os.path.splitext(mf)
        mask_path = os.path.join(MASK_SEED_DIR, mf)
        try:
            img_path = find_image_for_stem(stem)
            samples.append((img_path, mask_path, stem))
        except RuntimeError as e:
            print(f"[Warning] {e}  Skipping this mask.")
            continue

    if not samples:
        raise RuntimeError(
            "No seed samples found. Check that masks_seed/ is not empty."
        )

    print(f"Found {len(samples)} seed image-mask pairs.")
    return samples


# ---------------------- Model preparation -----------------------

def load_unet(device: torch.device) -> torch.nn.Module:
    """
    Build a U-Net model and load weights from UNET_CKPT.
    """
    if not os.path.exists(UNET_CKPT):
        raise RuntimeError(
            f"UNet checkpoint not found: {UNET_CKPT}\n"
            "Update UNET_CKPT in this script to point to your best model."
        )

    model = UNet(in_channels=3, out_channels=1)
    
    state = torch.load(UNET_CKPT, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    print(f"Loaded U-Net from: {UNET_CKPT}")
    return model


def load_sam(device: torch.device) -> SamPredictor:
    """Load SAM predictor (ViT-B)."""
    if not os.path.exists(SAM_CHECKPOINT):
        raise RuntimeError(f"SAM checkpoint not found: {SAM_CHECKPOINT}")

    sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
    sam.to(device=device)
    predictor = SamPredictor(sam)
    print(f"Loaded SAM from: {SAM_CHECKPOINT}")
    return predictor


# ---------------------------- Main ------------------------------

def main():
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)

    device = get_device()

    # Prepare models
    unet = load_unet(device)
    sam_predictor = load_sam(device)

    # Collect seed samples (only manually labelled masks)
    samples = collect_seed_samples()
    if MAX_SAMPLES is not None:
        samples = samples[:MAX_SAMPLES]
        print(f"Using only first {len(samples)} samples for quick test.")

    # For metrics aggregation
    unet_dice_list = []
    sam_dice_list = []
    unet_iou_list = []
    sam_iou_list = []
    unet_area_err_list = []
    sam_area_err_list = []

    # Prepare CSV writer
    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id",
            "image_path",
            "mask_path",
            "gt_area",
            "unet_area",
            "sam_area",
            "unet_area_error_pct",
            "sam_area_error_pct",
            "unet_dice",
            "sam_dice",
            "unet_iou",
            "sam_iou",
        ])

        for idx, (img_path, mask_path, stem) in enumerate(samples, start=1):
            print(f"\n[{idx}/{len(samples)}] Processing {stem} ...")

            # --------- load image & GT mask ----------
            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                print(f"[Warning] Failed to read image: {img_path}, skipping.")
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            H, W = img_rgb.shape[:2]

            gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if gt_mask is None:
                print(f"[Warning] Failed to read mask: {mask_path}, skipping.")
                continue

            if gt_mask.shape != (H, W):
                gt_mask = cv2.resize(
                    gt_mask,
                    (W, H),
                    interpolation=cv2.INTER_NEAREST,
                )

            gt_bin = (gt_mask > 0).astype(np.uint8)
            gt_area = int(gt_bin.sum())

            if gt_area == 0:
                print("[Warning] GT mask is empty, skipping this sample.")
                continue

            # ----------------- U-Net prediction -----------------
            # Resize image to U-Net input size
            img_resized = cv2.resize(
                img_rgb,
                (IMAGE_SIZE[1], IMAGE_SIZE[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            img_t = torch.from_numpy(img_resized.transpose(2, 0, 1)).float() / 255.0
            img_t = img_t.unsqueeze(0).to(device)  # (1, 3, H, W)

            with torch.no_grad():
                unet_logits = unet(img_t)  # (1, 1, h, w)
                unet_probs = torch.sigmoid(unet_logits)
                unet_pred_small = (unet_probs > 0.5).float()[0, 0].cpu().numpy()

            # Resize prediction back to original size
            unet_pred = cv2.resize(
                unet_pred_small,
                (W, H),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.uint8)

            unet_area = int(unet_pred.sum())

            # ----------------- SAM prediction -------------------
            sam_predictor.set_image(img_rgb)
            bbox = compute_bbox_from_mask(gt_bin)
            if bbox is None:
                print("[Warning] GT mask empty when computing bbox, skipping.")
                continue

            masks, scores, _ = sam_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=bbox[None, :],  # (1, 4)
                multimask_output=True,
            )
            best_idx = int(np.argmax(scores))
            sam_pred = masks[best_idx].astype(np.uint8)
            sam_area = int(sam_pred.sum())

            # ----------------- metrics --------------------------
            unet_dice = dice_score(gt_bin, unet_pred)
            sam_dice = dice_score(gt_bin, sam_pred)
            unet_iou = iou_score(gt_bin, unet_pred)
            sam_iou = iou_score(gt_bin, sam_pred)

            unet_area_err_pct = 100.0 * (unet_area - gt_area) / float(gt_area)
            sam_area_err_pct = 100.0 * (sam_area - gt_area) / float(gt_area)

            print(f"  GT area   : {gt_area}")
            print(f"  U-Net area: {unet_area} (error {unet_area_err_pct:+.2f} %)")
            print(f"  SAM area  : {sam_area} (error {sam_area_err_pct:+.2f} %)")
            print(f"  U-Net Dice/IoU: {unet_dice:.4f} / {unet_iou:.4f}")
            print(f"  SAM  Dice/IoU: {sam_dice:.4f} / {sam_iou:.4f}")

            # Save to lists for global averages
            unet_dice_list.append(unet_dice)
            sam_dice_list.append(sam_dice)
            unet_iou_list.append(unet_iou)
            sam_iou_list.append(sam_iou)
            unet_area_err_list.append(unet_area_err_pct)
            sam_area_err_list.append(sam_area_err_pct)

            # Write one row to CSV
            writer.writerow([
                stem,
                img_path,
                mask_path,
                gt_area,
                unet_area,
                sam_area,
                unet_area_err_pct,
                sam_area_err_pct,
                unet_dice,
                sam_dice,
                unet_iou,
                sam_iou,
            ])

    # ----------------- global summary ------------------------
    if unet_dice_list:
        print("\n========== Global summary over seed images ==========")
        print(f"Samples evaluated: {len(unet_dice_list)}")

        def mean(x):
            return float(np.mean(x)) if x else float("nan")

        print(f"U-Net mean Dice : {mean(unet_dice_list):.4f}")
        print(f"SAM  mean Dice  : {mean(sam_dice_list):.4f}")
        print(f"U-Net mean IoU  : {mean(unet_iou_list):.4f}")
        print(f"SAM  mean IoU   : {mean(sam_iou_list):.4f}")
        print(f"U-Net mean area error (%): {mean(unet_area_err_list):.2f}")
        print(f"SAM  mean area error (%): {mean(sam_area_err_list):.2f}")
        print("CSV saved to:", CSV_PATH)
    else:
        print("No valid samples were evaluated.")


if __name__ == "__main__":
    main()