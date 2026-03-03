import random
import matplotlib.pyplot as plt
import torch

from dataset import UlcerFullDataset


def tensor_to_numpy_image(t: torch.Tensor):
    """
    Convert CxHxW tensor in [0,1] to HxWx3 numpy RGB.
    """
    # C x H x W -> H x W x C
    img = t.permute(1, 2, 0).cpu().numpy()
    img = img.clip(0.0, 1.0)
    return img


def tensor_to_numpy_mask(t: torch.Tensor):
    """
    Convert 1xHxW tensor to HxW numpy mask (0/1).
    """
    mask = t.squeeze(0).cpu().numpy()
    return (mask > 0.5).astype(float)


def show_sample(image, mask, title_prefix=""):
    """
    Plot original image, binary mask and overlay.
    """
    img_np = tensor_to_numpy_image(image)
    mask_np = tensor_to_numpy_mask(mask)

    # Build overlay: red on ulcer region
    overlay = img_np.copy()
    red = overlay.copy()
    red[..., 0] = 1.0  # R
    red[..., 1] = 0.0  # G
    red[..., 2] = 0.0  # B
    alpha = 0.6
    overlay[mask_np > 0.5] = (
        alpha * red[mask_np > 0.5] + (1 - alpha) * overlay[mask_np > 0.5]
    )

    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    axes[0].imshow(img_np)
    axes[0].set_title(f"{title_prefix} image")
    axes[0].axis("off")

    axes[1].imshow(mask_np, cmap="gray")
    axes[1].set_title(f"{title_prefix} mask")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title(f"{title_prefix} overlay")
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()


def main():
    # Use full ulcer dataset with augmentation enabled
    dataset = UlcerFullDataset(image_size=(256, 256), augment=True)

    print(f"Dataset size: {len(dataset)} samples")

    # Randomly pick a few indices to visualise
    num_examples = 4
    indices = random.sample(range(len(dataset)), k=min(num_examples, len(dataset)))

    for i, idx in enumerate(indices, start=1):
        print(f"Visualising augmented sample {i}/{len(indices)} (idx={idx}) ...")
        img, mask = dataset[idx]  # each call will apply random augmentation
        show_sample(img, mask, title_prefix=f"Sample {idx}")


if __name__ == "__main__":
    main()