"""YOLOv8 as an object DETECTOR (boxes + classes) on the leak-free image split.
Detection is scored with mAP / precision / recall (not classification accuracy).

    python ml/yolo_det.py yolov8n.pt yolov8n_det 25
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ARTIFACTS, CLASS_NAMES, GROUPED, RESULTS  # noqa: E402

YOLO_RUNS = ARTIFACTS / "yolo_runs"


def main(weights="yolov8n.pt", name="yolov8n_det", epochs=25, imgsz=640, batch=16):
    from ultralytics import YOLO
    t0 = time.time()
    model = YOLO(weights)
    model.train(data=str(GROUPED / "data.yaml"), epochs=epochs, imgsz=imgsz, batch=batch, workers=4, device=0,
                project=str(YOLO_RUNS), name=name, exist_ok=True, patience=100, plots=True, seed=0)
    train_min = (time.time() - t0) / 60
    best = YOLO(str(YOLO_RUNS / name / "weights" / "best.pt"))
    res = dict(name=name, model=weights.replace(".pt", ""), task="detection", imgsz=imgsz, batch=batch, epochs=epochs,
               train_time_min=train_min, split="grouped (leak-free)")
    for split in ("val", "test"):
        m = best.val(data=str(GROUPED / "data.yaml"), split=split, imgsz=imgsz, batch=batch, device=0, plots=(split == "test"),
                     project=str(YOLO_RUNS), name=f"{name}_{split}", exist_ok=True)
        b = m.box
        res[split] = dict(precision=float(b.mp), recall=float(b.mr), mAP50=float(b.map50), mAP50_95=float(b.map),
                          per_class={CLASS_NAMES[int(c)]: dict(AP50=float(b.ap50[i]), AP50_95=float(b.all_ap[i].mean()))
                                     for i, c in enumerate(b.ap_class_index)})
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "yolov8n.pt", a[1] if len(a) > 1 else "yolov8n_det", int(a[2]) if len(a) > 2 else 25)
