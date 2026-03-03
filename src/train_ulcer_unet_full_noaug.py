# src/train_ulcer_unet_full_noaug.py

import os
from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from dataset import UlcerFullDataset
from unet import UNet


def get_device() -> torch.device:
    # Select device (MPS for Apple Silicon, CUDA or CPU)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT_DIR, "outputs", "ulcer_unet_full_noaug")
os.makedirs(OUT_DIR, exist_ok=True)


def train() -> None:
    device = get_device()
    print(f"Using device: {device}")

    # -------- dataset & dataloader (NO augmentation) --------
    dataset = UlcerFullDataset(image_size=(256, 256), augment=False)
    print(f"[UlcerFullDataset] Loaded {len(dataset)} pairs.")

    val_ratio = 0.2
    val_len = int(len(dataset) * val_ratio)
    train_len = len(dataset) - val_len

    train_set, val_set = random_split(dataset, [train_len, val_len])
    print(f"Train samples: {len(train_set)}, Val samples: {len(val_set)}")

    train_loader = DataLoader(train_set, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=4, shuffle=False)

    # -------- model, loss, optimizer --------
    model = UNet(in_channels=3, out_channels=1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    num_epochs = 40
    best_val_dice = -1.0
    best_ckpt_path = os.path.join(OUT_DIR, "ulcer_unet_full_best.pth")

    def dice_score(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
        """Compute Dice score for a batch of predictions."""
        pred_bin = (pred > 0.5).float()
        target_bin = (target > 0.5).float()
        intersection = (pred_bin * target_bin).sum(dim=(1, 2, 3))
        union = pred_bin.sum(dim=(1, 2, 3)) + target_bin.sum(dim=(1, 2, 3))
        dice = (2 * intersection + eps) / (union + eps)
        return float(dice.mean().item())

    # -------- training loop --------
    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0

        for imgs, masks in train_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)

        train_loss = running_loss / len(train_loader.dataset)

        # -------- validation --------
        model.eval()
        val_loss = 0.0
        val_dices = []

        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device)
                masks = masks.to(device)

                logits = model(imgs)
                loss = criterion(logits, masks)
                val_loss += loss.item() * imgs.size(0)

                probs = torch.sigmoid(logits)
                val_dices.append(dice_score(probs, masks))

        val_loss /= len(val_loader.dataset)
        mean_val_dice = sum(val_dices) / len(val_dices)

        print(
            f"Epoch [{epoch}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Dice: {mean_val_dice:.4f}"
        )

        # save best checkpoint only
        if mean_val_dice > best_val_dice:
            best_val_dice = mean_val_dice
            torch.save(model.state_dict(), best_ckpt_path)
            print(
                f"--> New BEST model at epoch {epoch}: "
                f"Val Dice = {best_val_dice:.4f}, "
                f"saved to {best_ckpt_path}"
            )

    print(
        f"Training finished. Best Val Dice = {best_val_dice:.4f}, "
        f"checkpoint = {os.path.basename(best_ckpt_path)}"
    )


if __name__ == "__main__":
    train()