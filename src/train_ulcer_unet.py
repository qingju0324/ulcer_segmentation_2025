import os
from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from dataset import UlcerSeedDataset
from unet import UNet

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs", "ulcer_unet")
os.makedirs(OUTPUT_DIR, exist_ok=True)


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


def dice_score(preds: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> float:
    """
    Compute Dice score for binary segmentation.
    preds: logits or probabilities, shape (B,1,H,W)
    targets: binary mask, shape (B,1,H,W)
    """
    preds = torch.sigmoid(preds)
    preds = (preds > 0.5).float()

    intersection = (preds * targets).sum(dim=(1, 2, 3))
    union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2.0 * intersection + eps) / (union + eps)
    return dice.mean().item()


def train(
    num_epochs: int = 20,
    batch_size: int = 4,
    lr: float = 1e-3,
    image_size: Tuple[int, int] = (256, 256),
):
    device = get_device()

    # Use only the manually annotated seed data for now
    full_dataset = UlcerSeedDataset(image_size=image_size, augment=True)
    val_ratio = 0.2
    val_size = int(len(full_dataset) * val_ratio)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = UNet(in_channels=3, out_channels=1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        model.train()
        train_loss_sum = 0.0

        for imgs, masks in train_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * imgs.size(0)

        avg_train_loss = train_loss_sum / len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss_sum = 0.0
        dice_sum = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device)
                masks = masks.to(device)

                logits = model(imgs)
                loss = criterion(logits, masks)
                val_loss_sum += loss.item() * imgs.size(0)
                dice_sum += dice_score(logits, masks) * imgs.size(0)

        avg_val_loss = val_loss_sum / len(val_loader.dataset)
        avg_dice = dice_sum / len(val_loader.dataset)

        print(
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"Train Loss: {avg_train_loss:.4f} "
            f"Val Loss: {avg_val_loss:.4f} "
            f"Val Dice: {avg_dice:.4f}"
        )

        ckpt_path = os.path.join(OUTPUT_DIR, f"ulcer_unet_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), ckpt_path)
        print(f"Saved checkpoint to: {ckpt_path}")


if __name__ == "__main__":
    train()
