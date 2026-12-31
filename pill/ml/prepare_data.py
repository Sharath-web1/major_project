"""Step 1/2 - build the pill-image cache, the cross-validation folds and the dataset-insight figures.

    python ml/prepare_data.py

Dataset: MVTec AD, category 'pill' (CC BY-NC-SA 4.0). train/good = 267 defect-free pills; test/<class> = 26 good + 141
defective pills in 7 defect types. The original train/test split of MVTec AD is an anomaly-detection protocol (the train
folder holds ONLY good pills), so it is useless for supervised multi-class classification. All 434 images are pooled and
re-split into 5 stratified folds instead.

Outputs (in CACHE): crops_224.npy (uint8 N,224,224,3 RGB, pill auto-cropped), meta.csv (one row per image incl. `fold`)
Outputs (in RESULTS / FIGURES): dataset_insights.json, split_summary.json, dataset_*.png
"""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import CACHE, CACHE_SIZE, CLASS_NAMES, FIGURES, N_FOLDS, RAW, RESULTS  # noqa: E402
from crop import crop_pill, pill_box  # noqa: E402

SEED = 42


def list_items():
    items = []
    for f in sorted((RAW / "train" / "good").glob("*.png")):
        items.append(("train", "good", f))
    for c in CLASS_NAMES:
        for f in sorted((RAW / "test" / c).glob("*.png")):
            items.append(("test", c, f))
    return items


def main():
    items = list_items()
    print(len(items), "images")
    arr = np.zeros((len(items), CACHE_SIZE, CACHE_SIZE, 3), np.uint8)
    rows, hashes = [], {}
    for i, (orig, cname, f) in enumerate(items):
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        crop, _, (bw, bh) = crop_pill(img, CACHE_SIZE)
        arr[i] = crop[:, :, ::-1]
        md5 = hashlib.md5(f.read_bytes()).hexdigest()
        hashes.setdefault(md5, []).append(f"{orig}/{cname}/{f.name}")
        rows.append(dict(idx=i, image=f"{orig}/{cname}/{f.name}", orig_split=orig, cls=CLASS_NAMES.index(cname), cls_name=cname,
                         box_w=bw, box_h=bh, box_frac=round(bw * bh / (w * h), 3)))
    meta = pd.DataFrame(rows)
    np.save(CACHE / f"crops_{CACHE_SIZE}.npy", arr)

    # stratified folds
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    meta["fold"] = -1
    for k, (_, te) in enumerate(skf.split(meta, meta.cls)):
        meta.loc[te, "fold"] = k
    assert (meta.fold >= 0).all()
    meta.to_csv(CACHE / "meta.csv", index=False)

    # duplicate check: exact (md5) and near (nearest-neighbour RMSE between grey 224x224 crops). For scale, a copy of an
    # image shifted by ONE pixel already has RMSE ~6.6 grey levels, so a real duplicate would sit far below that.
    exact = [v for v in hashes.values() if len(v) > 1]
    G = np.stack([cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in arr]).astype(np.float32).reshape(len(arr), -1)
    sq = (G ** 2).sum(1)
    D2 = sq[:, None] + sq[None, :] - 2 * G @ G.T
    np.fill_diagonal(D2, np.inf)
    nn_rmse = np.sqrt(np.maximum(D2, 0) / G.shape[1]).min(1)
    near = int((nn_rmse < 1.0).sum())
    print(f"exact duplicate groups: {len(exact)} | nearest-neighbour RMSE min {nn_rmse.min():.2f} median {np.median(nn_rmse):.2f} "
          f"| images with RMSE < 1.0 (practical duplicates): {near}")

    counts = meta.cls.value_counts().sort_index()
    fold_counts = {f"fold{k}": {CLASS_NAMES[c]: int(n) for c, n in meta[meta.fold == k].cls.value_counts().sort_index().items()}
                   for k in range(N_FOLDS)}
    ins = dict(
        source=dict(name="MVTec AD - category 'pill'", license="CC BY-NC-SA 4.0 (non-commercial, share-alike)",
                    citation="Bergmann, Fauser, Sattlegger, Steger. A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. CVPR 2019",
                    url="https://www.mvtec.com/company/research/datasets/mvtec-ad", original_image_px="800x800",
                    original_layout="train/good (267, defect-free only); test/<class> (26 good + 141 defective, 7 defect types)"),
        n_images=int(len(meta)), class_counts={CLASS_NAMES[c]: int(n) for c, n in counts.items()},
        imbalance_ratio_max_to_min=round(counts.max() / counts.min(), 1),
        good_share_pct=round(100 * counts[0] / counts.sum(), 1),
        pill_box_frac_of_image=dict(min=float(meta.box_frac.min()), median=float(meta.box_frac.median()), max=float(meta.box_frac.max())),
        exact_duplicate_groups=len(exact), practical_duplicates_rmse_lt_1=near,
        nearest_neighbour_rmse=dict(min=round(float(nn_rmse.min()), 2), median=round(float(np.median(nn_rmse)), 2)),
        folds=dict(n=N_FOLDS, seed=SEED, per_fold=fold_counts),
    )
    (RESULTS / "dataset_insights.json").write_text(json.dumps(ins, indent=2))
    print(json.dumps(ins, indent=2))

    # ---- figures
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bars = ax.bar(CLASS_NAMES, counts.values, color=["#54a24b"] + ["#e45756"] * 7)
    for b, n in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, n + 3, str(n), ha="center", fontsize=8)
    ax.set_ylabel("images"); ax.set_title("Pill dataset - class distribution (434 images)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right"); fig.tight_layout()
    fig.savefig(FIGURES / "dataset_class_distribution.png", dpi=120); plt.close(fig)

    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(3, 8, figsize=(16, 6.4))
    for c, cname in enumerate(CLASS_NAMES):
        pool = np.where(meta.cls.values == c)[0]
        for r, i in enumerate(rng.choice(pool, 3, replace=len(pool) < 3)):
            ax[r, c].imshow(arr[i]); ax[r, c].axis("off")
        ax[0, c].set_title(cname, fontsize=10)
    fig.suptitle("Pill dataset - 3 random samples per class (auto-cropped, 224x224)"); fig.tight_layout()
    fig.savefig(FIGURES / "dataset_samples.png", dpi=100); plt.close(fig)

    ex = cv2.imread(str(RAW / "test" / "crack" / "000.png"))
    x, y, bw, bh = pill_box(ex)
    vis = ex.copy(); cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 255, 0), 6)
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].imshow(vis[:, :, ::-1]); ax[0].set_title("original 800x800 + detected pill box"); ax[1].imshow(arr[meta.index[meta.image == "test/crack/000.png"][0]])
    ax[1].set_title("auto-crop -> 224x224"); [a.axis("off") for a in ax]; fig.tight_layout()
    fig.savefig(FIGURES / "dataset_autocrop.png", dpi=110); plt.close(fig)

    (RESULTS / "split_summary.json").write_text(json.dumps(fold_counts, indent=2))


if __name__ == "__main__":
    main()
