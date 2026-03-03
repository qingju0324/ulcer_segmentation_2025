# src/eval_unet_augment_ablation.py

import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import UlcerSeedDataset
from unet import UNet


def get_device() -> torch.device:
    # Select device (MPS for Apple, CUDA or CPU)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def dice_iou_metrics(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> Tuple[float, float]:
    """
    Compute Dice and IoU for two binary masks (numpy arrays of shape HxW).
    """
    pred_bin = (pred > 0).astype(np.uint8)
    gt_bin = (gt > 0).astype(np.uint8)

    inter = np.logical_and(pred_bin, gt_bin).sum()
    union = np.logical_or(pred_bin, gt_bin).sum()

    dice = (2 * inter + eps) / (pred_bin.sum() + gt_bin.sum() + eps)
    iou = (inter + eps) / (union + eps)
    return float(dice), float(iou)


def area_and_error(pred: np.ndarray, gt: np.ndarray) -> Tuple[int, int, float]:
    """
    Return (gt_area, pred_area, percentage_error).
    percentage_error = (pred - gt) / gt * 100
    """
    gt_area = int((gt > 0).sum())
    pred_area = int((pred > 0).sum())

    if gt_area == 0:
        # if GT area is zero, define error as 0 to avoid division by zero
        pct_err = 0.0
    else:
        pct_err = (pred_area - gt_area) / gt_area * 100.0

    return gt_area, pred_area, float(pct_err)


def load_unet(checkpoint_path: Path, device: torch.device) -> UNet:
    """
    Create a UNet model and load weights from checkpoint.
    """
    model = UNet(in_channels=3, out_channels=1).to(device)
    state_dict = torch.load(str(checkpoint_path), map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def evaluate_model(
    model: UNet,
    loader: DataLoader,
    device: torch.device,
    tag: str,
) -> List[Dict]:
    """
    Run evaluation for a model over the given DataLoader.

    Returns a list of dicts: one dict per image with metrics.
    """
    results: List[Dict] = []

    with torch.no_grad():
        for idx, (imgs, masks) in enumerate(loader):
            imgs = imgs.to(device)
            masks = masks.to(device)

            logits = model(imgs)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            # move to CPU and convert to numpy, shape: Bx1xHxW
            preds_np = preds.cpu().numpy()
            gts_np = masks.cpu().numpy()

            for b in range(preds_np.shape[0]):
                pred_mask = preds_np[b, 0]
                gt_mask = gts_np[b, 0]

                dice, iou = dice_iou_metrics(pred_mask, gt_mask)
                gt_area, pred_area, area_err = area_and_error(pred_mask, gt_mask)

                results.append(
                    {
                        "index": idx * preds_np.shape[0] + b,
                        "model": tag,
                        "dice": dice,
                        "iou": iou,
                        "gt_area": gt_area,
                        "pred_area": pred_area,
                        "area_error_pct": area_err,
                    }
                )

    return results


def main() -> None:
    device = get_device()
    print(f"Using device: {device}")

    ROOT_DIR = Path(__file__).resolve().parents[1]
    OUT_DIR = ROOT_DIR / "outputs"

    # -------- checkpoint paths (edit here if needed) --------
    ckpt_noaug = OUT_DIR / "ulcer_unet_full_noaug" / "ulcer_unet_full_best.pth"
    ckpt_aug = OUT_DIR / "ulcer_unet_full" / "ulcer_unet_full_best.pth"

    if not ckpt_noaug.is_file():
        raise FileNotFoundError(
            f"Missing no-augmentation checkpoint: {ckpt_noaug}\n"
            f"Please train it with train_ulcer_unet_full_noaug.py first."
        )

    if not ckpt_aug.is_file():
        raise FileNotFoundError(
            f"Missing augmentation checkpoint: {ckpt_aug}\n"
            f"Please make sure train_ulcer_unet_full.py has produced it."
        )

    # -------- dataset: use seed images only, no augmentation --------
    dataset = UlcerSeedDataset(image_size=(256, 256), augment=False)
    print(f"[UlcerSeedDataset] Loaded {len(dataset)} seed image–mask pairs.")

    loader = DataLoader(dataset, batch_size=4, shuffle=False)

    # -------- load two models --------
    model_noaug = load_unet(ckpt_noaug, device)
    model_aug = load_unet(ckpt_aug, device)

    # -------- evaluate both models --------
    results_noaug = evaluate_model(model_noaug, loader, device, tag="no_aug")
    results_aug = evaluate_model(model_aug, loader, device, tag="aug")

    all_results = results_noaug + results_aug
    df = pd.DataFrame(all_results)

    # save CSV
    csv_path = OUT_DIR / "unet_augment_ablation_seed.csv"
    df.to_csv(csv_path, index=False)
    print(f"Per-image metrics saved to: {csv_path}")

    # -------- print global summary --------
    def summarize(tag: str) -> None:
        sub = df[df["model"] == tag]
        mean_dice = sub["dice"].mean()
        mean_iou = sub["iou"].mean()
        mean_abs_area_err = sub["area_error_pct"].abs().mean()
        print(
            f"[{tag}] mean Dice = {mean_dice:.4f}, "
            f"mean IoU = {mean_iou:.4f}, "
            f"mean |area error| = {mean_abs_area_err:.2f}%"
        )

    print("\n===== Global summary over seed images =====")
    summarize("no_aug")
    summarize("aug")


if __name__ == "__main__":
    main()