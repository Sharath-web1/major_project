"""YOLOv8 as a *classifier* on the cropped defects (same leak-free split as every other model),
so its accuracy / precision / recall / F1 / AUC are directly comparable.

    python ml/yolo_cls.py yolov8n-cls.pt yolov8n_cls 15
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ARTIFACTS, CACHE, CLASS_NAMES, RESULTS  # noqa: E402

CLS_DIR = ARTIFACTS / "yolo_cls_data"
YOLO_RUNS = ARTIFACTS / "yolo_runs"


def build_folder():
    if (CLS_DIR / "test").exists():
        return
    meta = pd.read_csv(CACHE / "meta.csv")
    X = np.load(CACHE / "crops_160.npy", mmap_mode="r")
    for i, row in meta.iterrows():
        d = CLS_DIR / row["split"] / CLASS_NAMES[int(row["cls"])]
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{i}.jpg"), np.ascontiguousarray(X[i])[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("wrote classification folders to", CLS_DIR)


def predict_split(model, meta, X, split, order, imgsz):
    ids = meta.index[meta.split == split].values
    probs = []
    for k in range(0, len(ids), 256):
        batch = [np.ascontiguousarray(X[i])[:, :, ::-1] for i in ids[k:k + 256]]  # RGB->BGR for ultralytics
        for r in model.predict(batch, imgsz=imgsz, verbose=False, device=0):
            probs.append(r.probs.data.cpu().numpy())
    probs = np.stack(probs)[:, order]  # reorder columns to our class order
    return probs, meta.cls.values[ids]


def main(weights="yolov8n-cls.pt", name="yolov8n_cls", epochs=15, imgsz=160):
    from ultralytics import YOLO
    from train import compute_metrics, save_plots
    build_folder()
    t0 = time.time()
    model = YOLO(weights)
    model.train(data=str(CLS_DIR), epochs=epochs, imgsz=imgsz, batch=64, workers=4, device=0, project=str(YOLO_RUNS),
                name=name, exist_ok=True, patience=100, plots=True, seed=0)
    train_min = (time.time() - t0) / 60
    best = YOLO(str(YOLO_RUNS / name / "weights" / "best.pt"))
    order = [list(best.names.values()).index(c) for c in CLASS_NAMES]
    meta = pd.read_csv(CACHE / "meta.csv")
    X = np.load(CACHE / "crops_160.npy", mmap_mode="r")
    res = dict(name=name, model=weights.replace(".pt", ""), size=imgsz, batch_size=64, epochs_run=epochs, epochs_max=epochs,
               aug="ultralytics default", prep="none", split="grouped", pretrained=True, train_time_min=train_min,
               checkpoint_MB=(YOLO_RUNS / name / "weights" / "best.pt").stat().st_size / 1e6,
               params_total_M=sum(p.numel() for p in best.model.parameters()) / 1e6)
    preds = {}
    for s in ("train", "val", "test"):
        t1 = time.time()
        p, y = predict_split(best, meta, X, s, order, imgsz)
        res[s] = compute_metrics(p, y)
        if s == "test":
            res["inference_img_per_s"] = len(y) / (time.time() - t1)
        preds[f"{s}_probs"], preds[f"{s}_y"] = p, y
    rc = pd.read_csv(YOLO_RUNS / name / "results.csv")
    rc.columns = [c.strip() for c in rc.columns]
    res["history"] = [dict(epoch=int(r["epoch"]), train_loss=float(r["train/loss"]), val_loss=float(r["val/loss"]),
                           train_acc=float("nan"), val_acc=float(r["metrics/accuracy_top1"])) for _, r in rc.iterrows()]
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "preds.npz", **preds)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    save_plots(name, res["history"], preds["test_probs"], preds["test_y"], res["test"]["confusion_matrix"])
    print(f"[{name}] DONE train {res['train']['accuracy']:.4f} val {res['val']['accuracy']:.4f} TEST {res['test']['accuracy']:.4f} "
          f"f1m {res['test']['f1_macro']:.3f} auc {res['test']['auc_macro_ovr']:.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "yolov8n-cls.pt", a[1] if len(a) > 1 else "yolov8n_cls", int(a[2]) if len(a) > 2 else 15)
