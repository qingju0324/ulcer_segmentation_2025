# src/plot_sam_resolution_results.py

import os
import csv
import numpy as np
import matplotlib.pyplot as plt

# ---------------------- Paths ----------------------

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT_DIR, "outputs", "sam_resolution_seed_comparison.csv")
PLOT_DIR = os.path.join(ROOT_DIR, "outputs", "plots")


# ---------------------- Load CSV ----------------------

def load_results(csv_path):
    """Load SAM resolution comparison results from CSV."""
    high_dice = []
    low_dice = []
    high_iou = []
    low_iou = []
    high_area_err = []
    low_area_err = []
    image_ids = []

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_ids.append(row["image_id"])
            high_dice.append(float(row["high_dice"]))
            low_dice.append(float(row["low_dice"]))
            high_iou.append(float(row["high_iou"]))
            low_iou.append(float(row["low_iou"]))
            high_area_err.append(float(row["high_area_err"]))
            low_area_err.append(float(row["low_area_err"]))

    return (
        image_ids,
        np.array(high_dice),
        np.array(low_dice),
        np.array(high_iou),
        np.array(low_iou),
        np.array(high_area_err),
        np.array(low_area_err),
    )


# ---------------------- Plot helpers ----------------------

def plot_dice_scatter(high_dice, low_dice, save_path):
    """Plot scatter: high-res Dice (x) vs low-res Dice (y)."""
    plt.figure(figsize=(6, 6))

    plt.scatter(high_dice, low_dice)

    # y = x reference line
    min_val = 0.0
    max_val = 1.0
    plt.plot([min_val, max_val], [min_val, max_val])

    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.xlabel("High-res Dice")
    plt.ylabel("Low-res Dice")
    plt.title("SAM Dice: high-res vs low-res (seed images)")
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    print("Saved scatter plot to:", save_path)
    plt.close()


def plot_mean_dice_iou(high_dice, low_dice, high_iou, low_iou, save_path):
    """Plot bar chart of mean Dice and IoU for high vs low resolution."""
    mean_hd = float(high_dice.mean())
    mean_ld = float(low_dice.mean())
    mean_hi = float(high_iou.mean())
    mean_li = float(low_iou.mean())

    plt.figure(figsize=(6, 4))

    # 2 groups: Dice, IoU
    labels = ["Dice", "IoU"]
    x = np.arange(len(labels))
    width = 0.35

    plt.bar(x - width / 2, [mean_hd, mean_hi], width, label="High-res")
    plt.bar(x + width / 2, [mean_ld, mean_li], width, label="Low-res")

    plt.xticks(x, labels)
    plt.ylim(0.0, 1.0)
    plt.ylabel("Mean value")
    plt.title("Mean Dice / IoU: high-res vs low-res (SAM)")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    print("Saved mean Dice/IoU plot to:", save_path)
    plt.close()


def plot_mean_area_error(high_area_err, low_area_err, save_path):
    """Plot bar chart of mean absolute area error (%) for high/low."""
    mean_high = float(np.abs(high_area_err).mean())
    mean_low = float(np.abs(low_area_err).mean())

    plt.figure(figsize=(4, 4))

    labels = ["High-res", "Low-res"]
    x = np.arange(len(labels))

    plt.bar(x, [mean_high, mean_low])

    plt.xticks(x, labels)
    plt.ylabel("Mean |area error| (%)")
    plt.title("Mean absolute area error: high-res vs low-res (SAM)")
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    print("Saved area error plot to:", save_path)
    plt.close()


# ---------------------- Main ----------------------

def main():
    if not os.path.exists(CSV_PATH):
        raise RuntimeError(f"CSV file not found: {CSV_PATH}")

    os.makedirs(PLOT_DIR, exist_ok=True)

    (
        image_ids,
        high_dice,
        low_dice,
        high_iou,
        low_iou,
        high_area_err,
        low_area_err,
    ) = load_results(CSV_PATH)

    print(f"Loaded {len(image_ids)} samples from CSV.")

    # 1) Scatter plot: high Dice (x) vs low Dice (y)
    scatter_path = os.path.join(PLOT_DIR, "sam_dice_high_vs_low_scatter.png")
    plot_dice_scatter(high_dice, low_dice, scatter_path)

    # 2) Bar chart: mean Dice & IoU
    mean_dice_iou_path = os.path.join(PLOT_DIR, "sam_mean_dice_iou_high_low.png")
    plot_mean_dice_iou(high_dice, low_dice, high_iou, low_iou, mean_dice_iou_path)

    # 3) Bar chart: mean absolute area error
    mean_area_err_path = os.path.join(PLOT_DIR, "sam_mean_area_error_high_low.png")
    plot_mean_area_error(high_area_err, low_area_err, mean_area_err_path)


if __name__ == "__main__":
    main()