import os
import random
from typing import Tuple

import torch
import matplotlib.pyplot as plt

from dataset import UlcerSeedDataset
from unet import UNet

# Project paths
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ULCER_OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs", "ulcer_unet")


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
    Assumes filenames like 'ulcer_unet_epoch_X.pth'.
    """
    if not os.path.isdir(output_dir):
        raise FileNotFoundError(f"Output directory not found: {output_dir}")

    ckpts = [f for f in os.listdir(output_dir) if f.endswith(".pth")]
    if not ckpts:
        raise FileNotFoundError(
            f"No .pth checkpoints found in {output_dir}. "
            f"Train the model first using train_ulcer_unet.py."
        )

    def extract_epoch(name: str) -> int:
        # name example: 'ulcer_unet_epoch_3.pth'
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
    dataset: UlcerSeedDataset,
    device: torch.device,
    index: int = None,
    image_size: Tuple[int, int] = (256, 256),
):
    """
    Pick one sample from the ulcer dataset, run prediction, and visualize:
      - input image
      - ground truth ulcer mask
      - predicted mask
      - overlay of prediction on image
    """
    if index is None:
        index = random.randint(0, len(dataset) - 1)

    img, mask = dataset[index]  # img: (3,H,W), mask: (1,H,W)

    img_input = img.unsqueeze(0).to(device)  # (1,3,H,W)
    mask_gt = mask.unsqueeze(0).to(device)   # (1,1,H,W)

    model.eval()
    with torch.no_grad():
        logits = model(img_input)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

    # Convert to numpy
    img_np = img.cpu().numpy().transpose(1, 2, 0)           # (H,W,C), [0,1]
    mask_gt_np = mask_gt.cpu().numpy()[0, 0, :, :]          # (H,W)
    preds_np = preds.cpu().numpy()[0, 0, :, :]              # (H,W)

    # Build overlay for prediction (red where pred==1)
    overlay_pred = img_np.copy()
    overlay_pred[preds_np == 1] = [1.0, 0.0, 0.0]           # red

    # Plot
    plt.figure(figsize=(14, 4))

    plt.subplot(1, 4, 1)
    plt.title("Input ulcer image")
    plt.imshow(img_np)
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.title("Ground truth ulcer mask")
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

    # Use the same dataset as training (seed images with masks)
    dataset = UlcerSeedDataset(augment=False)

    # Load latest checkpoint from ulcer_unet outputs
    ckpt_path = find_latest_checkpoint(ULCER_OUTPUT_DIR)
    print(f"Loading checkpoint: {ckpt_path}")

    model = UNet(in_channels=3, out_channels=1).to(device)
    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)

    visualize_ulcer_sample(model, dataset, device)


if __name__ == "__main__":
    main()
