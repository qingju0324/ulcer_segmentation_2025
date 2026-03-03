import os
import glob
import random
import shutil
from typing import Tuple

import torch
import matplotlib.pyplot as plt

from dataset import UlcerFullDataset
from unet import UNet

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ULCER_FULL_OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs", "ulcer_unet_full")

BEST_CKPT_NAME = "ulcer_unet_full_best.pth"

def get_best_checkpoint_path() -> str:
    """
    Return the path to the best U-Net checkpoint.
    The file is maintained by the training script whenever a new best Val Dice is found.
    """
    ckpt_path = os.path.join(ULCER_FULL_OUTPUT_DIR, BEST_CKPT_NAME)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Best checkpoint not found: {ckpt_path}")
    return ckpt_path



def get_device() -> torch.device:
    """
    Try to use Apple M1 MPS, then CUDA, otherwise CPU.
    """
    if torch.backends.mps.is_available():
        print("Using device: MPS (Apple Silicon)")
        return torch.device("mps")
    if torch.cuda.is_available():
        print("Using device: CUDA")
        return torch.device("cuda")
    print("Using device: CPU")
    return torch.device("cpu")


def find_latest_checkpoint(output_dir: str) -> str:
    """
    Find the latest .pth checkpoint in the given directory.
    """
    if not os.path.isdir(output_dir):
        raise FileNotFoundError(f"Output directory not found: {output_dir}")

    ckpts = [f for f in os.listdir(output_dir) if f.endswith(".pth")]
    if not ckpts:
        raise FileNotFoundError(
            f"No .pth checkpoints found in {output_dir}. "
            f"Train the model first using train_ulcer_unet_full.py."
        )

    def extract_epoch(name: str) -> int:
        parts = name.replace(".pth", "").split("_")
        for p in reversed(parts):
            if p.isdigit():
                return int(p)
        return 0

    ckpts.sort(key=extract_epoch)
    latest = ckpts[-1]
    return os.path.join(output_dir, latest)


def visualize_ulcer_sample(
    model: UNet,
    dataset: UlcerFullDataset,
    device: torch.device,
    index: int = None,
    image_size: Tuple[int, int] = (256, 256),
):
    """
    Visualize a sample from the full ulcer dataset:
      - input image
      - ground truth (seed or pseudo) mask
      - predicted mask
      - overlay
    """
    if index is None:
        index = random.randint(0, len(dataset) - 1)

    img, mask = dataset[index]

    img_input = img.unsqueeze(0).to(device)
    mask_gt = mask.unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(img_input)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

    img_np = img.cpu().numpy().transpose(1, 2, 0)
    mask_gt_np = mask_gt.cpu().numpy()[0, 0, :, :]
    preds_np = preds.cpu().numpy()[0, 0, :, :]

    overlay_pred = img_np.copy()
    overlay_pred[preds_np == 1] = [1.0, 0.0, 0.0]

    plt.figure(figsize=(14, 4))

    plt.subplot(1, 4, 1)
    plt.title("Input ulcer image")
    plt.imshow(img_np)
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.title("GT mask (seed/pseudo)")
    plt.imshow(mask_gt_np, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.title("Predicted mask")
    plt.imshow(preds_np, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.title("Prediction overlay")
    plt.imshow(overlay_pred)
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def main():
    device = get_device()

    dataset = UlcerFullDataset(augment=False)


    ckpt_path = get_best_checkpoint_path()
    print(f"Loading checkpoint: {ckpt_path}")

    # ---- build U-Net model and load checkpoint ----
    # Create U-Net with correct channels and move to device
    model = UNet().to(device)
    model.eval()  # set to eval mode for inference

    # Load state dict from checkpoint
    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)

    visualize_ulcer_sample(model, dataset, device)


if __name__ == "__main__":
    main()
