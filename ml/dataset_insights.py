"""Step 1 - study the insights of Dataset 1 (how it was created, what is in it, its problems)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import CACHE, CLASS_NAMES, DATASET, FIGURES, RESULTS  # noqa: E402

COL = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2"]


def main():
    meta = pd.read_csv(CACHE / "meta.csv")
    X = np.load(CACHE / "crops_160.npy", mmap_mode="r")
    out = {}

    # ---- 1. class distribution per original split + grouped split
    orig = meta.groupby(["orig_split", "cls"]).size().unstack(fill_value=0).reindex(["train", "valid", "test"])
    grp = meta.groupby(["split", "cls"]).size().unstack(fill_value=0).reindex(["train", "val", "test"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    tot = meta.cls.value_counts().sort_index()
    ax[0].bar(CLASS_NAMES, tot.values, color=COL)
    for i, v in enumerate(tot.values):
        ax[0].text(i, v, f"{v}\n({v / tot.sum():.1%})", ha="center", va="bottom", fontsize=8)
    ax[0].set_title("Annotated defects per class (all 28,658 boxes)"); ax[0].set_ylim(0, tot.max() * 1.2)
    w = 0.27
    for j, s in enumerate(grp.index):
        ax[1].bar(np.arange(5) + (j - 1) * w, grp.loc[s].values, w, label=s)
    ax[1].set_yscale("log"); ax[1].set_xticks(range(5)); ax[1].set_xticklabels(CLASS_NAMES)
    ax[1].set_title("Leak-free split, boxes per class (log scale)"); ax[1].legend()
    fig.tight_layout(); fig.savefig(FIGURES / "dataset_class_distribution.png", dpi=120); plt.close(fig)
    out["class_counts"] = {CLASS_NAMES[c]: int(n) for c, n in tot.items()}
    out["imbalance_ratio_max_to_min"] = round(tot.max() / tot.min(), 1)
    out["majority_two_classes_pct"] = round(100 * (tot[0] + tot[1]) / tot.sum(), 1)

    # ---- 2. boxes per image, versions per source photo
    per_img = meta.groupby(["orig_split", "image"]).size()
    stems = meta.drop_duplicates("image").groupby(["orig_split", "stem"]).size()
    out["boxes_per_image_mean"] = round(float(per_img.mean()), 2)
    out["images_with_labels"] = int(len(per_img))
    out["versions_per_source_photo_train_mean"] = round(float(stems["train"].mean()), 2)
    out["unique_source_photos"] = int(meta.stem.nunique())

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].hist(per_img.values, bins=range(1, 15), color="#4c78a8"); ax[0].set_title("Boxes per image"); ax[0].set_xlabel("boxes")
    ax[1].hist(stems["train"].values, bins=range(1, 8), color="#f58518", align="left")
    ax[1].set_title("Train: copies of each source photo\n(Roboflow augmentation = 3 versions)"); ax[1].set_xlabel("images per source photo")
    meta["area"] = meta.bw * meta.bh
    ax[2].boxplot([meta.loc[meta.cls == c, "area"].values for c in range(5)], tick_labels=CLASS_NAMES, showfliers=False)
    ax[2].set_title("Box area as fraction of image"); ax[2].tick_params(axis="x", rotation=25)
    fig.tight_layout(); fig.savefig(FIGURES / "dataset_box_stats.png", dpi=120); plt.close(fig)
    out["box_area_fraction_median"] = {CLASS_NAMES[c]: round(float(meta.loc[meta.cls == c, "area"].median()), 4) for c in range(5)}
    out["crop_pixels_median_wxh"] = {CLASS_NAMES[c]: f"{int(meta.loc[meta.cls == c, 'crop_w'].median())}x{int(meta.loc[meta.cls == c, 'crop_h'].median())}"
                                     for c in range(5)}

    # ---- 3. sample gallery
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(5, 8, figsize=(12, 7.6))
    for c in range(5):
        pool = meta.index[(meta.cls == c)].values
        for k, i in enumerate(rng.choice(pool, 8, replace=False)):
            ax[c, k].imshow(np.ascontiguousarray(X[i])); ax[c, k].axis("off")
        ax[c, 0].text(-0.1, 0.5, CLASS_NAMES[c], transform=ax[c, 0].transAxes, rotation=90, va="center", ha="right", fontsize=11)
    fig.suptitle("Random cropped defects per class"); fig.tight_layout(); fig.savefig(FIGURES / "dataset_samples.png", dpi=110); plt.close(fig)

    # ---- 4. leakage in the original split
    summ = json.loads((RESULTS / "split_summary.json").read_text())
    leak = summ["original_split_leakage"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.bar(["original\nvalid", "original\ntest", "our split\nval", "our split\ntest"], [leak["valid"]["pct"], leak["test"]["pct"], 0, 0],
           color=["#e45756", "#e45756", "#54a24b", "#54a24b"])
    for i, v in enumerate([leak["valid"]["pct"], leak["test"]["pct"], 0, 0]):
        ax.text(i, v + 1, f"{v:.1f}%", ha="center")
    ax.set_ylabel("% of crops whose source photo is also in train"); ax.set_ylim(0, 100); ax.set_title("Train/test leakage")
    fig.tight_layout(); fig.savefig(FIGURES / "dataset_leakage.png", dpi=120); plt.close(fig)
    out["original_split_leakage"] = leak

    out["source"] = dict(
        name="Aircraft Surface Defect Detection v3 (Roboflow Universe, user 'maradys-project')",
        license="CC BY 4.0", images=13436, annotation_format="YOLOv8 bounding boxes", classes=CLASS_NAMES,
        export_date="2025-11-13",
        roboflow_preprocessing=["auto-orient (strip EXIF)", "resize 640x640 (stretch)", "auto-contrast via adaptive equalization"],
        roboflow_augmentation=["horizontal flip 50%", "90° rotation (none/cw/ccw/180)", "rotation -15..+15°",
                               "brightness -15..+15%", "gaussian blur 0..2.5px", "2 augmented versions per source image"])
    (RESULTS / "dataset_insights.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
