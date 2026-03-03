import os
import random

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Project root directory: ulcer_segmentation_2025
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(ROOT_DIR, "data", "images")
MASK_DIR = os.path.join(ROOT_DIR, "data", "masks")

def main():
    """
    Load random image + mask pair, match by filename prefix,
    visualize them side-by-side and overlay mask on image.
    """

    # List available images and masks
    img_files = [
        f for f in os.listdir(IMG_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    mask_files = [
        f for f in os.listdir(MASK_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
    ]

    assert img_files, f"No images found in: {IMG_DIR}"
    assert mask_files, f"No masks found in: {MASK_DIR}"

    print(f"Found {len(img_files)} images and {len(mask_files)} masks.")
    print("Example image filename:", img_files[0])
    print("Example mask filename:", mask_files[0])

    # Pick a random image
    img_name = random.choice(img_files)
    img_path = os.path.join(IMG_DIR, img_name)

    # Remove extension to get the base name for matching
    base_name, _ = os.path.splitext(img_name)

    # Try to match a mask with the same base name
    candidates = []
    for f in mask_files:
        mask_base, _ = os.path.splitext(f)
        if mask_base == base_name:
            candidates.append(f)

    # If no exact match found, print hints and raise error
    if not candidates:
        similar = [f for f in mask_files if base_name in f]
        debug_msg = (
            f"No matching mask found for image: {img_name}\n"
            f"Expected mask base name: {base_name}\n"
            f"Search path: {MASK_DIR}\n"
        )
        if similar:
            debug_msg += (
                "Found similar mask filenames (check naming consistency):\n"
                + "\n".join(similar[:10])
            )
        else:
            debug_msg += (
                "No masks with similar prefix found. Check whether mask files "
                "were copied correctly."
            )
        raise FileNotFoundError(debug_msg)

    # Use the first matched mask
    mask_name = sorted(candidates)[0]
    mask_path = os.path.join(MASK_DIR, mask_name)
    print(f"Using image: {img_name}")
    print(f"Matched mask: {mask_name}")

    # Read image and mask
    img = cv2.imread(img_path)  # BGR format
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Failed to load mask file: {mask_path}")

    # Convert mask to binary 0/1
    mask_bin = (mask > 127).astype(np.uint8)

    # Visualization
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.title("Image")
    plt.imshow(img)
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Mask")
    plt.imshow(mask_bin, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Overlay (mask in red)")
    overlay = img.copy()
    overlay[mask_bin == 1] = [255, 0, 0]
    plt.imshow(overlay)
    plt.axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
