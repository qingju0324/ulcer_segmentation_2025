import os
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from unet import UNet
from segment_anything import sam_model_registry, SamPredictor  # same as in sam_ulcer_demo.py

# ==== 1. Paths & configuration ====
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# choose a typical example here
IMAGE_ID = "3"          # e.g. "65"
GRADE = "Grade5"         # e.g. "Grade5"

# paths
DATA_ROOT = os.path.join(ROOT_DIR, "data_foot_ulcer")
IMG_PATH = os.path.join(DATA_ROOT, GRADE, f"{IMAGE_ID}.jpg")
GT_MASK_PATH = os.path.join(DATA_ROOT, "masks_seed", f"{IMAGE_ID}.png")

UNET_CKPT = os.path.join(
    ROOT_DIR,
    "outputs",
    "ulcer_unet_full",
    "ulcer_unet_full_epoch_30.pth",   # <- replace by your best epoch
)

SAM_CKPT = os.path.join(ROOT_DIR, "models", "sam_vit_b_01ec64.pth")
SAM_MODEL_TYPE = "vit_b"


# ==== 2. Utility functions ====
def load_image_and_gt():
    """Load original image and GT seed mask, return np arrays."""
    img = Image.open(IMG_PATH).convert("RGB")
    gt_mask_img = Image.open(GT_MASK_PATH).convert("L")

    img_np = np.array(img)  # (H, W, 3)
    gt_mask = (np.array(gt_mask_img) > 0).astype(np.uint8)  # binary 0/1

    return img_np, gt_mask


def overlay_mask_on_image(image, mask, alpha=0.6, color=(255, 0, 0)):
    """
    Overlay a binary mask on an RGB image.
    image: (H, W, 3) uint8
    mask:  (H, W) 0/1
    """
    overlay = image.copy().astype(np.float32)
    color_arr = np.array(color, dtype=np.float32)

    mask_bool = mask.astype(bool)
    overlay[mask_bool] = (
        alpha * color_arr + (1 - alpha) * overlay[mask_bool]
    )

    return overlay.astype(np.uint8)


# ==== 3. U-Net prediction ====
def load_unet(device):
    """Create U-Net model and load checkpoint."""
    model = UNet(in_channels=3, out_channels=1)
    state = torch.load(UNET_CKPT, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def run_unet_on_image(model, device, img_np, target_size=(256, 256)):
    """
    Run U-Net on the image.
    Returns binary mask in original resolution (0/1 uint8).
    """
    H, W, _ = img_np.shape

    # resize to network input size
    img_resized = Image.fromarray(img_np).resize(target_size, resample=Image.BILINEAR)
    img_tensor = torch.from_numpy(np.array(img_resized)).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0).to(device)  # (1,3,H,W)

    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.sigmoid(logits)
        pred_small = (probs > 0.5).float()  # (1,1,h,w)

    pred_small = pred_small.squeeze(0).squeeze(0).cpu().numpy().astype(np.uint8)  # (h,w)

    # resize back to original size using nearest neighbor
    pred_big_img = Image.fromarray(pred_small * 255).resize((W, H), resample=Image.NEAREST)
    pred_big = (np.array(pred_big_img) > 0).astype(np.uint8)

    return pred_big


# ==== 4. SAM prediction (re-use logic from sam_ulcer_demo.py) ====
def load_sam(device):
    """Load SAM model + predictor."""
    sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CKPT)
    sam.to(device)
    predictor = SamPredictor(sam)
    return predictor


def run_sam_on_image(predictor, img_np, gt_mask):
    """
    Very simple way: use GT seed mask center as a positive point for SAM.
    This is only for comparison on seed images.
    """
    H, W = gt_mask.shape

    # find positive points from GT mask (just take center of the mask)
    ys, xs = np.where(gt_mask > 0)
    if len(xs) == 0:
        # no GT ulcer, just return empty mask
        return np.zeros_like(gt_mask, dtype=np.uint8)

    cx = int(xs.mean())
    cy = int(ys.mean())
    input_point = np.array([[cx, cy]])
    input_label = np.array([1])

    predictor.set_image(img_np)
    masks, scores, _ = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=True,
    )

    # take the best-scoring mask
    best_idx = np.argmax(scores)
    sam_mask = masks[best_idx].astype(np.uint8)  # (H,W), 0/1

    return sam_mask


# ==== 5. Main visualization ====
def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Using device:", device)

    img_np, gt_mask = load_image_and_gt()

    # U-Net prediction
    unet_model = load_unet(device)
    unet_mask = run_unet_on_image(unet_model, device, img_np)

    # SAM prediction
    sam_predictor = load_sam(device)
    sam_mask = run_sam_on_image(sam_predictor, img_np, gt_mask)

    # overlays
    unet_overlay = overlay_mask_on_image(img_np, unet_mask)
    sam_overlay = overlay_mask_on_image(img_np, sam_mask)

    # plot 4 panels
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(img_np)
    axes[0].set_title("Input image")
    axes[0].axis("off")

    axes[1].imshow(gt_mask, cmap="gray")
    axes[1].set_title("GT seed mask")
    axes[1].axis("off")

    axes[2].imshow(unet_overlay)
    axes[2].set_title("U-Net overlay")
    axes[2].axis("off")

    axes[3].imshow(sam_overlay)
    axes[3].set_title("SAM overlay")
    axes[3].axis("off")

    plt.tight_layout()

    out_dir = os.path.join(ROOT_DIR, "outputs", "vis_unet_vs_sam")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"unet_sam_compare_{GRADE}_{IMAGE_ID}.png")
    plt.savefig(out_path, dpi=200)
    print("Saved figure to:", out_path)

    plt.show()


if __name__ == "__main__":
    main()