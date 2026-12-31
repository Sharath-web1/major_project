"""Hybrid model by TRANSFER LEARNING, light on the GPU:  resnet50 + inception_v3 (ImageNet weights) fused at feature level.

Both ImageNet backbones stay FROZEN (feature extraction). Because a frozen network always gives the same features for the same image, the 2 x ~2k-dim
pooled features of every image are computed ONCE (a minute of GPU work), and only the shared classifier head (the same head as ml/models.py `Classifier`:
Dropout - Linear(4096, 256) - ReLU - Dropout - Linear(256, classes)) is trained on them (seconds). No augmentation (the features are cached).

    python -I ml/hybrid_fast.py --stage base     # untrained-setting hybrid only (train + test)
    python -I ml/hybrid_fast.py                  # base + one-change-at-a-time tuning + a combination of the winners (re-run = resumes)

Works from either project folder (aircraft root, or pill/): same data splits, same metrics.json / preds.npz format as ml/train.py.
Run names: aircraft  hyb_<tag>       pill  pillhyb_<tag>_f<k>   (kept out of the main tables; the report has its own hybrid section).
Selection rule (fixed before the runs, same as the single-model tuning): a setting replaces the current best only if its mean VALIDATION accuracy is
>= 1 point higher; the test split is only read off afterwards.
"""
import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train as T  # noqa: E402  (to_gpu, compute_metrics, DEV: identical preprocessing and metrics to the single models)
from models import build_model, count_params  # noqa: E402
from paths import CACHE, CACHE_SIZE, CHECKPOINTS, CLASS_NAMES, RESULTS  # noqa: E402

PILL = HERE.parent.name == "pill"
N_FOLDS = 5
PREFIX = "pillhyb" if PILL else "hyb"
MODEL = "resnet50+inception_v3_frozen"
BASE_EPOCHS = 40 if PILL else 10                         # same epoch budget as the single models of the project
BASE = dict(lr=2e-3, dropout=0.4, wd=1e-4, epochs=BASE_EPOCHS, bs=32, smoothing=0.05, cw_power=0.5)
TRIALS = [("lr3x", dict(lr=6e-3)), ("drop0.2", dict(dropout=0.2)), ("wd1e-2", dict(wd=1e-2)), ("ep2x", dict(epochs=2 * BASE_EPOCHS))]
MIN_VAL_GAIN = 0.01


# ----------------------------------------------------------------------------- features (computed once, cached on disk)
@torch.no_grad()
def extract_features():
    cache_file = CHECKPOINTS / f"{PREFIX}_features.npz"
    X = np.load(CACHE / f"crops_{CACHE_SIZE}.npy", mmap_mode="r")             # read in small pieces, never all in RAM
    if cache_file.exists():
        z = np.load(cache_file)
        if len(z["feats"]) == len(X):
            return z["feats"].astype(np.float32), float(z["seconds"]), len(X)
    model = build_model(MODEL, len(CLASS_NAMES), pretrained=True).to(T.DEV).eval()
    out, t0 = [], time.time()
    for i in range(0, len(X), 64):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + 64]))
        with torch.autocast("cuda", dtype=torch.float16, enabled=T.DEV.type == "cuda"):
            f = torch.cat([b(T.to_gpu(xb, CACHE_SIZE)) for b in model.backbones], dim=1)
        out.append(f.float().cpu().numpy().astype(np.float16))
    feats, sec = np.concatenate(out), time.time() - t0
    np.savez(cache_file, feats=feats, seconds=sec)
    del model
    gc.collect(); torch.cuda.empty_cache()
    return feats.astype(np.float32), sec, len(X)


def splits(meta, fold):
    if PILL:
        f = meta["fold"].values
        return {"test": np.where(f == fold)[0], "val": np.where(f == (fold + 1) % N_FOLDS)[0],
                "train": np.where((f != fold) & (f != (fold + 1) % N_FOLDS))[0]}
    return {k: np.where(meta["split"].values == k)[0] for k in ("train", "val", "test")}


# ----------------------------------------------------------------------------- one run = train the shared head on cached features
def make_head(dim, hidden, classes, dropout):
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(hidden, classes))


def run_one(name, hp, feats, y, idx, fold, extract_sec, n_images, params_total):
    out_dir = RESULTS / name
    if (out_dir / "metrics.json").exists():
        print(f"skip {name} (done)", flush=True)
        return json.loads((out_dir / "metrics.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0); np.random.seed(0)
    dev = T.DEV
    Ftr, ytr = torch.from_numpy(feats[idx["train"]]).to(dev), torch.from_numpy(y[idx["train"]]).long().to(dev)
    Fva, yva = torch.from_numpy(feats[idx["val"]]).to(dev), y[idx["val"]]
    counts = np.bincount(y[idx["train"]], minlength=len(CLASS_NAMES))
    w = (counts.sum() / (len(counts) * np.maximum(counts, 1))) ** hp["cw_power"]
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w / w.mean(), dtype=torch.float32, device=dev), label_smoothing=hp["smoothing"])
    head = make_head(feats.shape[1], 256, len(CLASS_NAMES), hp["dropout"]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    n, bs = len(ytr), hp["bs"]
    steps = math.ceil(n / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=hp["epochs"] * steps, pct_start=0.15, anneal_strategy="cos")
    best, best_state, hist, t0 = -1.0, None, [], time.time()
    for ep in range(1, hp["epochs"] + 1):
        head.train()
        perm, tl = torch.randperm(n, device=dev), 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = crit(head(Ftr[b]), ytr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            opt.step(); sched.step()
            tl += loss.item() * len(b)
        head.eval()
        with torch.no_grad():
            va = float((head(Fva).argmax(1).cpu().numpy() == yva).mean())
        hist.append(dict(epoch=ep, train_loss=tl / n, val_acc=va))
        if va > best:                                                       # keep the best-VALIDATION epoch, as in the single models
            best, best_state = va, {k: v.detach().clone() for k, v in head.state_dict().items()}
    train_min = (time.time() - t0) / 60
    head.load_state_dict(best_state); head.eval()
    res = dict(name=name, model=MODEL, size=CACHE_SIZE, batch_size=bs, lr=hp["lr"], bb_mult=0.0, epochs_run=hp["epochs"], epochs_max=hp["epochs"],
               aug="none", prep="none", dropout=hp["dropout"], wd=hp["wd"], smoothing=hp["smoothing"], cw_power=hp["cw_power"], pretrained=True,
               frozen_backbones=True, params_total_M=params_total / 1e6, params_trainable_M=sum(p.numel() for p in head.parameters()) / 1e6,
               train_time_min=train_min, feature_extraction_min=extract_sec / 60, inference_img_per_s=n_images / extract_sec)
    if PILL:
        res["fold"] = fold
    else:
        res["split"] = "grouped"
    preds = {}
    for split in ("train", "val", "test"):
        with torch.no_grad():
            p = head(torch.from_numpy(feats[idx[split]]).to(dev)).float().softmax(1).cpu().numpy()
        res[split] = T.compute_metrics(p, y[idx[split]])
        preds[f"{split}_probs"], preds[f"{split}_y"] = p, y[idx[split]]
    ckpt = CHECKPOINTS / f"{name}.pt"
    torch.save({f"head.{k}": v.cpu() for k, v in head.state_dict().items()}, ckpt)      # head only; the backbones are the standard ImageNet weights
    res["checkpoint"], res["checkpoint_MB"] = str(ckpt), ckpt.stat().st_size / 1e6
    np.savez_compressed(out_dir / "preds.npz", **preds)
    res["history"] = hist
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    print(f"[{name}] DONE  train acc {res['train']['accuracy']:.4f} | val acc {res['val']['accuracy']:.4f} | TEST acc {res['test']['accuracy']:.4f} "
          f"f1m {res['test']['f1_macro']:.3f} auc {res['test']['auc_macro_ovr']:.3f} | head training {train_min:.2f} min", flush=True)
    return res


def run_setting(tag, hp, feats, y, meta, extract_sec, n_images, params_total):
    """One hyper-parameter setting = 1 run (aircraft) or 5 cross-validation runs (pill); returns the mean validation accuracy."""
    vals = []
    for k in (range(N_FOLDS) if PILL else [None]):
        name = f"{PREFIX}_{tag}" + (f"_f{k}" if PILL else "")
        r = run_one(name, hp, feats, y, splits(meta, k), k, extract_sec, n_images, params_total)
        vals.append(r["val"]["accuracy"])
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["base", "all"])
    stage = ap.parse_args().stage
    meta = pd.read_csv(CACHE / "meta.csv")
    y = meta["cls"].values.astype(np.int64)
    t0 = time.time()
    feats, extract_sec, n_images = extract_features()
    print(f"features: {feats.shape} from {n_images} images, extraction {extract_sec / 60:.2f} min", flush=True)
    params_total = count_params(build_model(MODEL, len(CLASS_NAMES), pretrained=False))[0]
    base_val = run_setting("base", BASE, feats, y, meta, extract_sec, n_images, params_total)
    print(f"== base: mean validation accuracy {100 * base_val:.2f}%", flush=True)
    if stage == "base":
        return
    # stage 1: one change at a time against the base; stage 2: combination of the changes that cleared the minimum
    vals = {tag: run_setting(tag, {**BASE, **ch}, feats, y, meta, extract_sec, n_images, params_total) for tag, ch in TRIALS}
    for tag, v in vals.items():
        print(f"== {tag}: mean validation accuracy {100 * v:.2f}% ({100 * (v - base_val):+.2f})", flush=True)
    winners = [tag for tag, v in vals.items() if v - base_val >= MIN_VAL_GAIN]
    print("winners (>= 1 point of validation accuracy over the base):", winners or "none", flush=True)
    if len(winners) >= 2:
        merged = {**BASE}
        for tag, ch in TRIALS:
            if tag in winners:
                merged.update(ch)
        v = run_setting("combo", merged, feats, y, meta, extract_sec, n_images, params_total)
        print(f"== combo {winners}: mean validation accuracy {100 * v:.2f}%", flush=True)
    print(f"all done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
