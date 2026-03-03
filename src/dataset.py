import os
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# Project root: .../ulcer_segmentation_2025
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# -------------------------------------------------------------
# Hand dataset (old demo)
# -------------------------------------------------------------

HAND_IMG_DIR = os.path.join(ROOT_DIR, "data", "images")
HAND_MASK_DIR = os.path.join(ROOT_DIR, "data", "masks")

# ---------- common preprocessing & augmentation utilities ----------

# -------------------------------------------------------------
# Common preprocessing & augmentation for ulcer images
# -------------------------------------------------------------

def preprocess_ulcer_image(img: np.ndarray) -> np.ndarray:
    """
    Basic colour normalisation + light denoising for ulcer photographs.
    Input:  BGR image from cv2.imread
    Output: RGB image
    """
    # BGR -> RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # CLAHE on L channel to reduce lighting differences
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    # Small blur to reduce sensor noise
    img = cv2.GaussianBlur(img, (3, 3), 0)

    return img


def random_augment_pair_light(image: np.ndarray, mask: np.ndarray):
    """
    Light augmentation: flips + small rotation.
    Used for the 36 seed images (keep annotation safe).
    """
    # Horizontal flip
    if np.random.rand() < 0.5:
        image = np.ascontiguousarray(np.flip(image, axis=1))
        mask = np.ascontiguousarray(np.flip(mask, axis=1))

    # Vertical flip
    if np.random.rand() < 0.3:
        image = np.ascontiguousarray(np.flip(image, axis=0))
        mask = np.ascontiguousarray(np.flip(mask, axis=0))

    # Small rotation
    if np.random.rand() < 0.3:
        angle = np.random.uniform(-10, 10)
        h, w = image.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        image = cv2.warpAffine(
            image, M, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        mask = cv2.warpAffine(
            mask, M, (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    return image, mask


def random_augment_pair_strong(image: np.ndarray, mask: np.ndarray):
    """
    Stronger augmentation for full training set:
    flips + rotation + brightness/contrast + noise.
    """
    image, mask = random_augment_pair_light(image, mask)

    # Brightness / contrast jitter
    if np.random.rand() < 0.5:
        alpha = 0.8 + 0.4 * np.random.rand()   # [0.8, 1.2]
        beta = np.random.randint(-20, 20)      # [-20, 20]
        image = np.clip(alpha * image + beta, 0, 255).astype(np.uint8)

    # Gaussian noise
    if np.random.rand() < 0.3:
        noise = np.random.normal(0, 5, image.shape).astype(np.float32)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return image, mask


class HandSegDataset(Dataset):
    """
    Simple dataset for hand segmentation (old demo dataset).
    Each sample is (image, mask) where:
      - image: RGB, float32 tensor in [0, 1], shape (3, H, W)
      - mask:  binary tensor {0,1}, shape (1, H, W)
    """

    def __init__(self, image_dir: str = HAND_IMG_DIR, mask_dir: str = HAND_MASK_DIR,
                 image_size: Tuple[int, int] = (256, 256),
                 augment: bool = False) -> None:
        super().__init__()
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_size = image_size
        self.augment = augment

        img_files = [
            f for f in os.listdir(self.image_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        if not img_files:
            raise RuntimeError(f"No images found in {self.image_dir}")

        self.samples: List[Tuple[str, str]] = []
        for img_name in sorted(img_files):
            img_path = os.path.join(self.image_dir, img_name)

            base_name, _ = os.path.splitext(img_name)
            mask_candidates = [
                f for f in os.listdir(self.mask_dir)
                if os.path.splitext(f)[0] == base_name
            ]
            if not mask_candidates:
                print(f"[Warning] No mask found for image: {img_name}, skipping.")
                continue

            mask_name = sorted(mask_candidates)[0]
            mask_path = os.path.join(self.mask_dir, mask_name)
            self.samples.append((img_path, mask_path))

        if not self.samples:
            raise RuntimeError("No (image, mask) pairs found for hand dataset.")

        print(f"[HandSegDataset] Loaded {len(self.samples)} image-mask pairs.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, mask_path = self.samples[idx]

        img = cv2.imread(img_path)
        if img is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Failed to read mask: {mask_path}")

        h, w = self.image_size
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            if np.random.rand() < 0.5:
                img = np.ascontiguousarray(np.flip(img, axis=1))
                mask = np.ascontiguousarray(np.flip(mask, axis=1))

        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)

        mask_bin = (mask > 127).astype(np.float32)
        mask_bin = torch.from_numpy(mask_bin).unsqueeze(0)

        return img, mask_bin


# -------------------------------------------------------------
# Foot-ulcer seed dataset (manually annotated)
# -------------------------------------------------------------

FOOT_ROOT = os.path.join(ROOT_DIR, "data_foot_ulcer")
FOOT_MASK_SEED_DIR = os.path.join(FOOT_ROOT, "masks_seed")
FOOT_GRADES = ["Grade1", "Grade2", "Grade3", "Grade4", "Grade5", "Grade6"]


class UlcerSeedDataset(Dataset):
    """
    Dataset for foot-ulcer segmentation using manually annotated seed masks.
    Images are stored under:
        data_foot_ulcer/Grade*/<image>.jpg
    Masks are stored under:
        data_foot_ulcer/masks_seed/<image>.png
    Only images that have a corresponding mask file are used.
    """

    def __init__(self,
                 image_size: Tuple[int, int] = (256, 256),
                 augment: bool = False) -> None:
        super().__init__()
        self.image_size = image_size
        self.augment = augment

        if not os.path.isdir(FOOT_ROOT):
            raise RuntimeError(f"Foot-ulcer root directory not found: {FOOT_ROOT}")

        if not os.path.isdir(FOOT_MASK_SEED_DIR):
            raise RuntimeError(f"Seed mask directory not found: {FOOT_MASK_SEED_DIR}")

        self.samples: List[Tuple[str, str]] = []

        for grade in FOOT_GRADES:
            grade_dir = os.path.join(FOOT_ROOT, grade)
            if not os.path.isdir(grade_dir):
                print(f"[Warning] Grade directory missing: {grade_dir}, skipping.")
                continue

            for fname in os.listdir(grade_dir):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue

                img_path = os.path.join(grade_dir, fname)
                base_name, _ = os.path.splitext(fname)
                mask_path = os.path.join(FOOT_MASK_SEED_DIR, base_name + ".png")

                if os.path.exists(mask_path):
                    self.samples.append((img_path, mask_path))

        if not self.samples:
            raise RuntimeError(
                "No (image, mask) pairs found for ulcer seed dataset. "
                "Have you generated masks in data_foot_ulcer/masks_seed?"
            )

        print(f"[UlcerSeedDataset] Loaded {len(self.samples)} ulcer image-mask pairs.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, mask_path = self.samples[idx]

        image = cv2.imread(img_path)
        if image is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Failed to read mask: {mask_path}")

        h, w = self.image_size
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        # binarize mask
        mask = (mask > 127).astype(np.float32)
        mask = np.expand_dims(mask, axis=0)  # 1 x H x W

        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))  # 3 x H x W

        return image, mask


# -------------------------------------------------------------
# Foot-ulcer full dataset (seed + pseudo masks)
# -------------------------------------------------------------

FOOT_MASK_PSEUDO_DIR = os.path.join(FOOT_ROOT, "masks_pseudo")


class UlcerFullDataset(Dataset):
    """
    Dataset that uses both manually annotated masks (masks_seed)
    and model-generated pseudo masks (masks_pseudo).

    Priority:
      - if a seed mask exists for an image -> use seed mask
      - else if a pseudo mask exists -> use pseudo mask
      - else -> ignore this image
    """

    def __init__(self,
                 image_size: Tuple[int, int] = (256, 256),
                 augment: bool = False) -> None:
        super().__init__()
        self.image_size = image_size
        self.augment = augment

        if not os.path.isdir(FOOT_ROOT):
            raise RuntimeError(f"Foot-ulcer root directory not found: {FOOT_ROOT}")

        if not os.path.isdir(FOOT_MASK_SEED_DIR) and not os.path.isdir(FOOT_MASK_PSEUDO_DIR):
            raise RuntimeError(
                "Neither seed nor pseudo mask directories exist. "
                "Expected at least one of: "
                f"{FOOT_MASK_SEED_DIR} or {FOOT_MASK_PSEUDO_DIR}"
            )

        self.samples: List[Tuple[str, str, str]] = []  # (img_path, mask_path, source)

        for grade in FOOT_GRADES:
            grade_dir = os.path.join(FOOT_ROOT, grade)
            if not os.path.isdir(grade_dir):
                print(f"[Warning] Grade directory missing: {grade_dir}, skipping.")
                continue

            for fname in os.listdir(grade_dir):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue

                img_path = os.path.join(grade_dir, fname)
                base_name, _ = os.path.splitext(fname)

                seed_mask = os.path.join(FOOT_MASK_SEED_DIR, base_name + ".png")
                pseudo_mask = os.path.join(FOOT_MASK_PSEUDO_DIR, base_name + ".png")

                if os.path.exists(seed_mask):
                    self.samples.append((img_path, seed_mask, "seed"))
                elif os.path.exists(pseudo_mask):
                    self.samples.append((img_path, pseudo_mask, "pseudo"))

        if not self.samples:
            raise RuntimeError(
                "No (image, mask) pairs found for ulcer full dataset. "
                "Make sure masks_seed/ and/or masks_pseudo/ contain masks."
            )

        n_seed = sum(1 for _, _, s in self.samples if s == "seed")
        n_pseudo = sum(1 for _, _, s in self.samples if s == "pseudo")
        print(
            f"[UlcerFullDataset] Loaded {len(self.samples)} pairs "
            f"(seed={n_seed}, pseudo={n_pseudo})."
        )

    def __len__(self) -> int:
        return len(self.samples)

    
    def __getitem__(self, idx: int):
            img_path, mask_path, _ = self.samples[idx]

            # ---- load image & mask ----
            img = cv2.imread(img_path)
            if img is None:
                raise RuntimeError(f"Failed to read image: {img_path}")
            img = preprocess_ulcer_image(img)

            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise RuntimeError(f"Failed to read mask: {mask_path}")

            # ---- resize to target size ----
            h, w = self.image_size
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

            # ---- stronger augmentation for full training set ----
            if self.augment:
                img, mask = random_augment_pair_strong(img, mask)

            # ---- to tensor: CxHxW, float32 in [0,1] ----
            img = img.astype(np.float32) / 255.0
            img = torch.from_numpy(img).permute(2, 0, 1)

            mask_bin = (mask > 127).astype(np.float32)
            mask_bin = torch.from_numpy(mask_bin).unsqueeze(0)

            return img, mask_bin