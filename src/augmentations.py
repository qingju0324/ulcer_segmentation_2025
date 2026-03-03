# src/augmentations.py
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ImageNet-style normalization (works fine as a default)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

def get_train_transform(img_size=256):
    """
    Data preprocessing + augmentation for training.
    """
    return A.Compose(
        [
            # 1) resize to a fixed size
            A.Resize(img_size, img_size),

            # 2) geometry augmentations
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.1,
                rotate_limit=10,
                border_mode=0,     # constant padding
                value=0,           # background value for image
                mask_value=0,      # background value for mask
                p=0.5,
            ),

            # 3) slight colour augmentations (only affect image)
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=0.3,
            ),

            A.GaussianBlur(blur_limit=(3, 5), p=0.2),

            # 4) normalisation + tensor
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_val_transform(img_size=256):
    """
    Deterministic preprocessing for validation / test.
    No random augmentation here.
    """
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )