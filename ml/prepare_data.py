"""Step 1/2 - build the classification crop cache and a LEAK-FREE split.

Why: in the Roboflow export, ~70-76% of the valid/test images are copies of
train images (same source photo, different file hash). Evaluating on that split
inflates accuracy. Here we pool all crops, group them by source photo ("stem"),
and re-split by group so no photo appears in more than one split.

Outputs (in CACHE):
    crops_160.npy   uint8 (N, 160, 160, 3) RGB
    meta.csv        one row per crop, incl. `split` (leak-free) and `orig_split`
Outputs (in GROUPED):
    train.txt / val.txt / test.txt   image lists for YOLO detection
    data.yaml                        YOLO data file using those lists
"""
import json
import sys

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from paths import CACHE, CACHE_SIZE, CLASS_NAMES, DATASET, GROUPED, RESULTS  # noqa: E402

SEED = 42
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def stem_of(name: str) -> str:
    return name.split(".rf.")[0]


def list_items():
    items = []
    for split in ("train", "valid", "test"):
        img_dir = DATASET / split / "images"
        lbl_dir = DATASET / split / "labels"
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMG_EXT:
                continue
            lbl = lbl_dir / (img.stem + ".txt")
            items.append((split, img, lbl))
    return items


def main():
    items = list_items()
    print(f"{len(items)} images found")

    # first pass: count boxes so we can pre-allocate
    n_boxes = 0
    for _, _, lbl in items:
        if lbl.exists():
            n_boxes += sum(1 for ln in lbl.read_text().splitlines() if len(ln.split()) >= 5)
    print(f"{n_boxes} boxes to crop")

    arr = np.lib.format.open_memmap(CACHE / "crops_160.npy", mode="w+", dtype=np.uint8,
                                    shape=(n_boxes, CACHE_SIZE, CACHE_SIZE, 3))
    rows = []
    k = 0
    for i, (split, img_path, lbl_path) in enumerate(items):
        if not lbl_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        for ln in lbl_path.read_text().splitlines():
            p = ln.split()
            if len(p) < 5:
                continue
            c = int(p[0])
            cx, cy, bw, bh = map(float, p[1:5])
            x1 = max(0, int((cx - bw / 2) * w)); y1 = max(0, int((cy - bh / 2) * h))
            x2 = min(w, int((cx + bw / 2) * w)); y2 = min(h, int((cy + bh / 2) * h))
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            interp = cv2.INTER_AREA if max(crop.shape[:2]) > CACHE_SIZE else cv2.INTER_LINEAR
            crop = cv2.resize(crop, (CACHE_SIZE, CACHE_SIZE), interpolation=interp)
            arr[k] = crop[:, :, ::-1]  # BGR -> RGB
            rows.append(dict(idx=k, image=img_path.name, stem=stem_of(img_path.name), orig_split=split,
                             cls=c, cx=cx, cy=cy, bw=bw, bh=bh, crop_w=x2 - x1, crop_h=y2 - y1))
            k += 1
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(items)} images, {k} crops")
    arr.flush()
    del arr
    # trim to real size if some crops were skipped
    if k != n_boxes:
        import gc
        a = np.load(CACHE / "crops_160.npy", mmap_mode="r")
        trimmed = np.array(a[:k])
        del a
        gc.collect()
        np.save(CACHE / "crops_160.npy", trimmed)
        del trimmed
    meta = pd.DataFrame(rows)

    # ---- leak-free split: group by source photo, stratify by class ----
    y = meta["cls"].values
    groups = meta["stem"].values
    idx_all = np.arange(len(meta))
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    rest_idx, test_idx = next(sgkf.split(idx_all, y, groups))
    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    tr_rel, va_rel = next(sgkf2.split(rest_idx, y[rest_idx], groups[rest_idx]))
    split = np.empty(len(meta), dtype=object)
    split[rest_idx[tr_rel]] = "train"
    split[rest_idx[va_rel]] = "val"
    split[test_idx] = "test"
    meta["split"] = split

    # sanity: no stem in two splits
    chk = meta.groupby("stem")["split"].nunique()
    assert (chk == 1).all(), "leak in grouped split!"
    meta.to_csv(CACHE / "meta.csv", index=False)

    # how leaky was the ORIGINAL split?
    orig_train_stems = set(meta.loc[meta.orig_split == "train", "stem"])
    leak = {}
    for s in ("valid", "test"):
        sub = meta[meta.orig_split == s]
        leak[s] = dict(crops=int(len(sub)),
                       crops_from_photos_also_in_train=int(sub.stem.isin(orig_train_stems).sum()))
        leak[s]["pct"] = round(100 * leak[s]["crops_from_photos_also_in_train"] / max(1, leak[s]["crops"]), 1)

    summary = dict(
        n_crops=int(len(meta)),
        grouped_split={s: {CLASS_NAMES[c]: int(n) for c, n in meta[meta.split == s].cls.value_counts().sort_index().items()}
                       for s in ("train", "val", "test")},
        original_split={s: {CLASS_NAMES[c]: int(n) for c, n in meta[meta.orig_split == s].cls.value_counts().sort_index().items()}
                        for s in ("train", "valid", "test")},
        original_split_leakage=leak,
    )
    (RESULTS / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # ---- YOLO detection lists using the same grouping ----
    stem2split = meta.drop_duplicates("stem").set_index("stem")["split"].to_dict()
    lists = {"train": [], "val": [], "test": []}
    for split_name, img_path, _ in items:
        lists[stem2split.get(stem_of(img_path.name), "train")].append(str(img_path))
    for s, paths in lists.items():
        (GROUPED / f"{s}.txt").write_text("\n".join(paths) + "\n")
    (GROUPED / "data.yaml").write_text(
        f"path: {GROUPED.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
        f"nc: {len(CLASS_NAMES)}\nnames: {CLASS_NAMES}\n")
    print({s: len(p) for s, p in lists.items()}, "images in YOLO lists")


if __name__ == "__main__":
    main()
