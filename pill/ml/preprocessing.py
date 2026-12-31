"""Step 2 - preprocessing techniques + data-augmentation examples for the pill images (figures only).

    python ml/preprocessing.py figures

The techniques are shown on one sample per class; the models in this study are trained on the auto-cropped,
ImageNet-normalised image (prep=none) with the `basic` augmentation. The accuracy effect of each technique was not measured.
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import CACHE, CACHE_SIZE, CLASS_NAMES, FIGURES  # noqa: E402


def clahe(img):
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2LAB))
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def histeq(img):
    y = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    y[..., 0] = cv2.equalizeHist(y[..., 0])
    return cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB)


def gray(img):
    return np.repeat(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)


def sharpen(img):
    return cv2.addWeighted(img, 1.5, cv2.GaussianBlur(img, (0, 0), 2), -0.5, 0)


def median(img):
    return cv2.medianBlur(img, 3)


def gaussian(img):
    return cv2.GaussianBlur(img, (5, 5), 0)


def canny(img):
    e = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 60, 140)
    return np.repeat(e[..., None], 3, axis=2)


TECHS = {"original": lambda x: x, "grayscale": gray, "histogram eq.": histeq, "CLAHE": clahe, "unsharp mask": sharpen,
         "median blur 3x3": median, "gaussian blur": gaussian, "Canny edges": canny}


def figures():
    meta = pd.read_csv(CACHE / "meta.csv")
    X = np.load(CACHE / f"crops_{CACHE_SIZE}.npy", mmap_mode="r")
    rng = np.random.default_rng(3)
    idx = [int(rng.choice(np.where(meta.cls.values == c)[0])) for c in range(len(CLASS_NAMES))]
    # preprocessing grid: rows = classes, columns = techniques
    fig, ax = plt.subplots(len(idx), len(TECHS), figsize=(1.9 * len(TECHS), 1.9 * len(idx)))
    for r, i in enumerate(idx):
        img = np.ascontiguousarray(X[i])
        for c, (t, fn) in enumerate(TECHS.items()):
            ax[r, c].imshow(fn(img)); ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(t, fontsize=9)
        ax[r, 0].text(-0.08, 0.5, CLASS_NAMES[int(meta.cls[i])], transform=ax[r, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
    fig.suptitle("Preprocessing techniques explored (one sample per class)"); fig.tight_layout()
    fig.savefig(FIGURES / "preprocessing_techniques.png", dpi=100); plt.close(fig)

    # augmentation: random draws from the real GPU implementation used in training
    from train import DEV, gpu_augment
    cols = 8
    rows_idx = [idx[0], idx[4], idx[5]]  # good, crack, faulty_imprint
    fig, ax = plt.subplots(2 * len(rows_idx), cols + 1, figsize=(1.9 * (cols + 1), 1.9 * 2 * len(rows_idx)))
    row = 0
    for lvl in ("basic", "strong"):
        for i in rows_idx:
            img = torch.from_numpy(np.ascontiguousarray(X[i])).to(DEV).permute(2, 0, 1).float().div(255)
            torch.manual_seed(row)
            aug = gpu_augment(img[None].repeat(cols, 1, 1, 1), lvl).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
            ax[row, 0].imshow(img.permute(1, 2, 0).cpu().numpy())
            for c in range(cols):
                ax[row, c + 1].imshow(aug[c])
            ax[row, 0].text(-0.1, 0.5, f"{lvl}\n{CLASS_NAMES[int(meta.cls[i])]}", transform=ax[row, 0].transAxes, rotation=90,
                            va="center", ha="right", fontsize=8)
            row += 1
    ax[0, 0].set_title("original", fontsize=9)
    for a in ax.flat:
        a.axis("off")
    fig.suptitle("Data augmentation (random draws). basic = flips + 90-degree rotations + brightness/contrast (used for all runs); "
                 "strong = basic + +/-20 deg rotation, zoom, shift, noise, random erasing (not used)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIGURES / "augmentation_examples.png", dpi=100); plt.close(fig)
    print("figures saved")


if __name__ == "__main__":
    {"figures": figures}[sys.argv[1]]()
