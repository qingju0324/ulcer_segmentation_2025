import os
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from dataset import UlcerFullDataset
from unet import UNet


# -------------------- utils -------------------- #
def get_device():
    """Return mps / cuda / cpu device."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def dice_coefficient(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    """
    Compute Dice coefficient between predicted mask and ground truth.
    pred / target shape: [B, 1, H, W]
    """
    # sigmoid + threshold to get binary mask
    pred_bin = (torch.sigmoid(pred) > 0.5).float()

    # flatten
    pred_flat = pred_bin.view(pred_bin.size(0), -1)
    target_flat = target.view(target.size(0), -1)

    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

    dice = (2 * intersection + eps) / (union + eps)
    return dice.mean().item()


# -------------------- training -------------------- #
def train_ulcer_unet_full(
    image_size: Tuple[int, int] = (256, 256),
    batch_size: int = 4,
    num_epochs: int = 40,
    val_ratio: float = 0.2,
    lr: float = 1e-3,
    output_dir: str = "outputs/ulcer_unet_full",
):
    device = get_device()
    print(f"Using device: {device}")

    os.makedirs(output_dir, exist_ok=True)

    # 1. load dataset  -------------------------------------------------
    dataset = UlcerFullDataset(image_size=image_size, augment=True)
    n_total = len(dataset)
    n_val = max(1, int(n_total * val_ratio))
    n_train = n_total - n_val

    train_set, val_set = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"[UlcerFullDataset] Loaded {n_total} pairs (seed+pseudo={n_total}).")
    print(f"Train samples: {n_train}, Val samples: {n_val}")

    # 2. model / loss / optimizer  ------------------------------------
    model = UNet(in_channels=3, out_channels=1).to(device)

    # you can change this loss if needed
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_dice = -1.0
    best_ckpt_path = os.path.join(output_dir, "ulcer_unet_full_best.pth")

    # 3. training loop  -----------------------------------------------
    for epoch in range(1, num_epochs + 1):
        # ----- train one epoch -----
        model.train()
        running_train_loss = 0.0

        for imgs, masks in train_loader:
            imgs = imgs.to(device)          # [B, 3, H, W]
            masks = masks.to(device)        # [B, 1, H, W]

            optimizer.zero_grad()
            logits = model(imgs)            # [B, 1, H, W]
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * imgs.size(0)

        train_loss = running_train_loss / n_train

        # ----- validation -----
        model.eval()
        running_val_loss = 0.0
        running_val_dice = 0.0

        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device)
                masks = masks.to(device)

                logits = model(imgs)
                loss = criterion(logits, masks)

                running_val_loss += loss.item() * imgs.size(0)
                running_val_dice += dice_coefficient(logits, masks) * imgs.size(0)

        val_loss = running_val_loss / n_val
        val_dice = running_val_dice / n_val

        # ----- save per-epoch checkpoint -----
        epoch_ckpt_path = os.path.join(
            output_dir, f"ulcer_unet_full_epoch_{epoch}.pth"
        )
        torch.save(model.state_dict(), epoch_ckpt_path)

        # ----- update best model -----
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), best_ckpt_path)
            print(
                f"--> New BEST model at epoch {epoch}: "
                f"Val Dice = {best_val_dice:.4f}, saved to {best_ckpt_path}"
            )

        print(
            f"Epoch [{epoch}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Dice: {val_dice:.4f}"
        )

    # 4. summary  -----------------------------------------------------
    print(
        f"Training finished. Best Val Dice = {best_val_dice:.4f}, "
        f"best checkpoint = {best_ckpt_path}"
    )


if __name__ == "__main__":
    train_ulcer_unet_full()