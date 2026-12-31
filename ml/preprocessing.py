"""Step 2 - preprocessing techniques + data-augmentation techniques.

    python ml/preprocessing.py variants   # build cached preprocessed copies of the crops
    python ml/preprocessing.py figures    # example grids for the report

The *accuracy impact* of each technique is measured by `python ml/run_queue.py prep`
(same ResNet18, same split, only the preprocessing / augmentation changes).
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
from paths import CACHE, CLASS_NAMES, FIGURES  # noqa: E402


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


VARIANTS = {"clahe": clahe, "histeq": histeq, "gray": gray, "sharpen": sharpen, "median": median}
FIGURE_ONLY = {"gaussian blur": gaussian, "canny edges": canny}


def build_variants():
    src = np.load(CACHE / "crops_160.npy", mmap_mode="r")
    for name, fn in VARIANTS.items():
        out_path = CACHE / f"crops_160_{name}.npy"
        if out_path.exists():
            print("exists", name)
            continue
        out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8, shape=src.shape)
        for i in range(len(src)):
            out[i] = fn(np.ascontiguousarray(src[i]))
        out.flush()
        del out
        print("built", name, flush=True)


def pick_samples(meta, per_class=1, seed=3):
    rng = np.random.default_rng(seed)
    idx = []
    for c in range(5):
        pool = meta.index[(meta.cls == c) & (meta.split == "train")].values
        idx += list(rng.choice(pool, per_class, replace=False))
    return idx


def figures():
    meta = pd.read_csv(CACHE / "meta.csv")
    X = np.load(CACHE / "crops_160.npy", mmap_mode="r")
    idx = pick_samples(meta)
    techs = {"original": lambda x: x, **{k: v for k, v in VARIANTS.items()}, **FIGURE_ONLY}
    titles = {"original": "original", "gray": "grayscale", "histeq": "histogram eq.", "clahe": "CLAHE", "sharpen": "unsharp mask",
              "median": "median blur 3x3", "gaussian blur": "gaussian blur", "canny edges": "Canny edges"}
    order = ["original", "gray", "histeq", "clahe", "sharpen", "median", "gaussian blur", "canny edges"]
    fig, ax = plt.subplots(5, len(order), figsize=(2 * len(order), 2.1 * 5))
    for r, i in enumerate(idx):
        img = np.ascontiguousarray(X[i])
        for c, t in enumerate(order):
            ax[r, c].imshow(techs[t](img)); ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(titles[t], fontsize=9)
        ax[r, 0].text(-0.08, 0.5, CLASS_NAMES[int(meta.cls[i])], transform=ax[r, 0].transAxes, rotation=90, va="center", ha="right")
    fig.suptitle("Preprocessing techniques explored (one sample per class)"); fig.tight_layout()
    fig.savefig(FIGURES / "preprocessing_techniques.png", dpi=110); plt.close(fig)

    # augmentation: draw random augmentations with the real GPU implementation
    from train import gpu_augment, DEV
    cols = 8
    fig, ax = plt.subplots(6, cols + 1, figsize=(1.9 * (cols + 1), 1.9 * 6))
    row = 0
    for lvl in ("basic", "strong"):
        for i in (idx[0], idx[1], idx[2]):
            img = torch.from_numpy(np.ascontiguousarray(X[i])).to(DEV).permute(2, 0, 1).float().div(255)
            batch = img[None].repeat(cols, 1, 1, 1)
            torch.manual_seed(row)
            aug = gpu_augment(batch, lvl).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
            ax[row, 0].imshow(img.permute(1, 2, 0).cpu().numpy()); ax[row, 0].set_title("original" if row == 0 else "", fontsize=9)
            for c in range(cols):
                ax[row, c + 1].imshow(aug[c])
            ax[row, 0].text(-0.1, 0.5, f"{lvl}\n{CLASS_NAMES[int(meta.cls[i])]}", transform=ax[row, 0].transAxes, rotation=90,
                            va="center", ha="right", fontsize=8)
            row += 1
    for a in ax.flat:
        a.axis("off")
    fig.suptitle("Data augmentation (random draws). basic = flips + 90° rotations + brightness/contrast; "
                 "strong = basic + ±20° rotation, zoom, shift, noise, random erasing", fontsize=9)
    fig.tight_layout(); fig.savefig(FIGURES / "augmentation_examples.png", dpi=110); plt.close(fig)
    print("figures saved")


if __name__ == "__main__":
    {"variants": build_variants, "figures": figures}[sys.argv[1]]()
