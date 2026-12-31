"""Train + evaluate one model on the pill-defect classification task (MVTec AD 'pill', 8 classes).

Example:
    python ml/train.py --model resnet50 --epochs 30 --fold 0 --name pill_resnet50_f0

Cross-validation: --fold k makes fold k the TEST set, fold (k+1)%5 the VALIDATION set (used for checkpoint
selection / early stopping) and the other three folds the training set.

Everything heavy (data, augmentation) runs on the GPU. Metrics reported for train / val / test:
accuracy, precision, recall, F1 (macro + weighted), AUC (one-vs-rest), class-wise accuracy
(= per-class recall), confusion matrix.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import build_model, count_params  # noqa: E402
from paths import CACHE, CACHE_SIZE, CHECKPOINTS, CLASS_NAMES, FIGURES, N_FOLDS, RESULTS  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)

# sensible per-model defaults: (input size, batch size, lr head, backbone lr multiplier)
# (same learning rates / backbone multipliers as the aircraft study; 224 px because pill defects are small specks and thin scratches)
DEFAULTS = {
    "custom_cnn": dict(size=CACHE_SIZE, bs=32, lr=2e-3, bb_mult=1.0),
    "custom_cnn_gmp": dict(size=CACHE_SIZE, bs=32, lr=2e-3, bb_mult=1.0),
    "vgg16": dict(size=CACHE_SIZE, bs=16, lr=1e-3, bb_mult=0.05),
    "vgg19": dict(size=CACHE_SIZE, bs=16, lr=1e-3, bb_mult=0.05),
    "resnet18": dict(size=CACHE_SIZE, bs=32, lr=1e-3, bb_mult=0.2),
    "resnet50": dict(size=CACHE_SIZE, bs=32, lr=1e-3, bb_mult=0.2),
    "inception_v3": dict(size=CACHE_SIZE, bs=32, lr=1e-3, bb_mult=0.2),
}
FALLBACK = dict(size=CACHE_SIZE, bs=32, lr=1e-3, bb_mult=0.2)


def defaults_for(model_name):
    base = model_name.replace("_frozen", "")
    if "+" in base:
        d = dict(FALLBACK)
        d["bs"] = 32
        d["bb_mult"] = 0.1
        return d
    d = dict(DEFAULTS.get(base, FALLBACK))
    if model_name.endswith("_frozen"):
        d["bb_mult"] = 0.0
        d["lr"] = 2e-3
    return d


# ----------------------------------------------------------------------------- data
class CropData:
    def __init__(self, prep="none", fold=0, limit=0, seed=0):
        suffix = "" if prep == "none" else f"_{prep}"
        path = CACHE / f"crops_{CACHE_SIZE}{suffix}.npy"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing - run ml/prepare_data.py (and ml/preprocessing.py variants)")
        self.X = torch.from_numpy(np.load(path))  # (N,S,S,3) uint8, kept in RAM
        meta = pd.read_csv(CACHE / "meta.csv")
        self.y = torch.from_numpy(meta["cls"].values.copy()).long()
        f = meta["fold"].values
        self.idx = {"test": np.where(f == fold)[0], "val": np.where(f == (fold + 1) % N_FOLDS)[0],
                    "train": np.where((f != fold) & (f != (fold + 1) % N_FOLDS))[0]}
        if limit:
            rng = np.random.default_rng(seed)
            self.idx["train"] = rng.choice(self.idx["train"], min(limit, len(self.idx["train"])), replace=False)
        self.num_classes = len(CLASS_NAMES)

    def counts(self, split="train"):
        return np.bincount(self.y[self.idx[split]].numpy(), minlength=self.num_classes)

    def batches(self, split, bs, shuffle):
        ids = self.idx[split]
        if shuffle:
            ids = np.random.permutation(ids)
        for i in range(0, len(ids), bs):
            b = torch.from_numpy(ids[i:i + bs])
            yield self.X[b], self.y[b]


def to_gpu(xb, size, aug="none"):
    x = xb.to(DEV, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    if aug != "none":
        x = gpu_augment(x, aug)
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return ((x - MEAN) / STD).contiguous()  # NCHW: channels_last is ~8x slower for training on this GPU/torch build


def gpu_augment(x, level):
    """Per-sample random augmentation on a (B,3,H,W) float batch in [0,1]."""
    B = x.shape[0]
    r = lambda *s: torch.rand(*s, device=x.device)
    # "photo" = brightness/contrast only; "mild" = small shift/scale/rotation, NO flips and NO 90-degree turns (they would mirror/turn the
    # printed imprint); "basic" and "strong" are unchanged
    if level != "photo":
        ang = torch.randint(0, 4, (B,), device=x.device).float() * (math.pi / 2)      # 0/90/180/270 deg
        flip = (r(B) < 0.5).float() * 2 - 1
        scale = torch.ones(B, device=x.device)
        tx = torch.zeros(B, device=x.device)
        ty = torch.zeros(B, device=x.device)
        if level == "strong":
            ang = ang + (r(B) * 2 - 1) * math.radians(20)
            scale = 1 + (r(B) * 2 - 1) * 0.15
            tx = (r(B) * 2 - 1) * 0.10
            ty = (r(B) * 2 - 1) * 0.10
        elif level == "mild":
            ang = (r(B) * 2 - 1) * math.radians(10)
            flip = torch.ones(B, device=x.device)
            scale = 1 + (r(B) * 2 - 1) * 0.08
            tx = (r(B) * 2 - 1) * 0.06
            ty = (r(B) * 2 - 1) * 0.06
        c, s = torch.cos(ang) / scale, torch.sin(ang) / scale
        theta = torch.stack([torch.stack([c * flip, -s, tx], 1), torch.stack([s * flip, c, ty], 1)], 1)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    # brightness / contrast jitter
    b = 1 + (r(B, 1, 1, 1) * 2 - 1) * 0.2
    ct = 1 + (r(B, 1, 1, 1) * 2 - 1) * 0.2
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - m) * ct + m * b).clamp_(0, 1)
    if level == "strong":
        x = (x + torch.randn_like(x) * 0.02 * (r(B, 1, 1, 1) < 0.5)).clamp_(0, 1)       # noise
        H = x.shape[-1]                                                                    # random erasing
        for i in torch.nonzero(r(B) < 0.25).flatten().tolist():
            h, w = int(H * (0.1 + 0.2 * np.random.rand())), int(H * (0.1 + 0.2 * np.random.rand()))
            y0, x0 = np.random.randint(0, H - h), np.random.randint(0, H - w)
            x[i, :, y0:y0 + h, x0:x0 + w] = x[i].mean()
    return x


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(model, data, split, size, bs=128):
    model.eval()
    probs, ys = [], []
    for xb, yb in data.batches(split, bs, shuffle=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
            out = model(to_gpu(xb, size))
        probs.append(out.float().softmax(1).cpu())
        ys.append(yb)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def compute_metrics(probs, y):
    pred = probs.argmax(1)
    labels = list(range(len(CLASS_NAMES)))
    p, r, f, sup = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y, pred, labels=labels, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y, pred, labels=labels, average="weighted", zero_division=0)
    onehot = np.eye(len(labels))[y]
    try:
        auc_macro = float(roc_auc_score(onehot, probs, average="macro", multi_class="ovr"))
        auc_cls = [float(roc_auc_score(onehot[:, c], probs[:, c])) for c in labels]
    except ValueError:
        auc_macro, auc_cls = float("nan"), [float("nan")] * len(labels)
    cm = confusion_matrix(y, pred, labels=labels)
    return dict(
        accuracy=float(accuracy_score(y, pred)),
        balanced_accuracy=float(np.mean(r)),
        precision_macro=float(pm), recall_macro=float(rm), f1_macro=float(fm),
        precision_weighted=float(pw), recall_weighted=float(rw), f1_weighted=float(fw),
        auc_macro_ovr=auc_macro,
        per_class={CLASS_NAMES[c]: dict(precision=float(p[c]), recall_class_accuracy=float(r[c]), f1=float(f[c]),
                                        auc=auc_cls[c], support=int(sup[c])) for c in labels},
        confusion_matrix=cm.tolist(),
    )


def save_plots(name, hist, test_probs, test_y, cm):
    out = FIGURES / name
    out.mkdir(parents=True, exist_ok=True)
    # learning curves
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ep = [h["epoch"] for h in hist]
    ax[0].plot(ep, [h["train_loss"] for h in hist], label="train"); ax[0].plot(ep, [h["val_loss"] for h in hist], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in hist], label="train (aug.)"); ax[1].plot(ep, [h["val_acc"] for h in hist], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.suptitle(name); fig.tight_layout(); fig.savefig(out / "curves.png", dpi=120); plt.close(fig)
    # confusion matrix
    cm = np.array(cm)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    K = len(CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(K)); ax.set_xticklabels(CLASS_NAMES, rotation=40, ha="right"); ax.set_yticks(range(K)); ax.set_yticklabels(CLASS_NAMES)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=6,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{name} - test"); fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=120); plt.close(fig)
    # ROC
    fig, ax = plt.subplots(figsize=(5, 4.4))
    for c in range(len(CLASS_NAMES)):
        yt = (test_y == c).astype(int)
        if yt.sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(yt, test_probs[:, c])
        ax.plot(fpr, tpr, label=f"{CLASS_NAMES[c]} ({roc_auc_score(yt, test_probs[:, c]):.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.6); ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title(f"{name} - ROC (test)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out / "roc.png", dpi=120); plt.close(fig)


# ----------------------------------------------------------------------------- training
def gpu_temp():
    """GPU temperature in C from nvidia-smi, or None if it cannot be read."""
    try:
        return int(subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], timeout=10, text=True).split()[0])
    except Exception:
        return None


def run(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    d = defaults_for(args.model)
    size = args.size or d["size"]
    bs = args.bs or d["bs"]
    lr = args.lr or d["lr"]
    bb_mult = d["bb_mult"] if args.bb_mult is None else args.bb_mult
    name = args.name or f"{args.model.replace('+', '_')}"
    run_dir = RESULTS / name
    run_dir.mkdir(parents=True, exist_ok=True)

    data = CropData(prep=args.prep, fold=args.fold, limit=args.limit, seed=args.seed)
    counts = data.counts("train")
    print(f"[{name}] fold={args.fold} train={len(data.idx['train'])} val={len(data.idx['val'])} test={len(data.idx['test'])} "
          f"class counts={counts.tolist()}  size={size} bs={bs} lr={lr} bb_mult={bb_mult} aug={args.aug} prep={args.prep}", flush=True)

    model = build_model(args.model, data.num_classes, pretrained=not args.scratch, dropout=args.dropout,
                        grad_ckpt=args.grad_ckpt).to(DEV)
    total_p, train_p = count_params(model)

    bb_params = [p for p in model.backbones.parameters() if p.requires_grad]
    groups = [dict(params=model.head.parameters(), lr=lr)]
    if bb_params:
        groups.append(dict(params=bb_params, lr=lr * bb_mult))
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    steps_per_epoch = math.ceil(len(data.idx["train"]) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.15, anneal_strategy="cos")
    w = (counts.sum() / (len(counts) * np.maximum(counts, 1))) ** args.cw_power
    weight = torch.tensor(w / w.mean(), dtype=torch.float32, device=DEV) if args.cw_power > 0 else None
    crit = nn.CrossEntropyLoss(weight=weight, label_smoothing=args.smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV.type == "cuda")

    ckpt = CHECKPOINTS / f"{name}.pt"
    resume_file = CHECKPOINTS / f"{name}.resume.pt"   # full training state, rewritten after every epoch
    stop_file = CHECKPOINTS / "STOP"                  # create this file to pause cleanly after the current epoch
    hist, best, best_state, bad = [], -1, None, 0
    start_ep, elapsed_before = 1, 0.0
    if args.resume and resume_file.exists():
        st = torch.load(resume_file, map_location="cpu", weights_only=False)
        if st["epochs_max"] != args.epochs:
            raise SystemExit(f"[{name}] resume file was made with --epochs {st['epochs_max']}, not {args.epochs}")
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        hist, best, bad = st["hist"], st["best"], st["bad"]
        best_state = {k: v.to(DEV) for k, v in torch.load(ckpt, map_location="cpu").items()}  # best weights so far
        start_ep, elapsed_before = st["epoch"] + 1, st["elapsed"]
        print(f"[{name}] RESUMED after epoch {st['epoch']}/{args.epochs} (best val acc so far {best:.4f})", flush=True)
        del st
    elif resume_file.exists():
        resume_file.unlink()  # stale file from an earlier run; this run starts fresh
    t_start = time.time() - elapsed_before
    for ep in range(start_ep, args.epochs + 1):
        model.train()
        tl, tc, tn, t0 = 0.0, 0, 0, time.time()
        for xb, yb in data.batches("train", bs, shuffle=True):
            x = to_gpu(xb, size, args.aug)
            y = yb.to(DEV, non_blocking=True)
            lam, y2 = 1.0, None
            if args.mixup > 0 and len(y) > 1:                      # mixup: blend each image/label with another one of the batch
                lam = float(np.random.beta(args.mixup, args.mixup))
                perm = torch.randperm(len(y), device=DEV)
                x = lam * x + (1 - lam) * x[perm]
                y2 = y[perm]
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
                out = model(x)
                loss = crit(out.float(), y) if y2 is None else lam * crit(out.float(), y) + (1 - lam) * crit(out.float(), y2)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(y); tc += (out.argmax(1) == y).sum().item(); tn += len(y)
        vp, vy = predict(model, data, "val", size)
        vloss = float(F.nll_loss(torch.log(torch.from_numpy(vp) + 1e-9), torch.from_numpy(vy)))
        vm = compute_metrics(vp, vy)
        h = dict(epoch=ep, train_loss=tl / tn, train_acc=tc / tn, val_loss=vloss, val_acc=vm["accuracy"],
                 val_f1_macro=vm["f1_macro"], val_bal_acc=vm["balanced_accuracy"], sec=time.time() - t0)
        hist.append(h)
        print(f"[{name}] ep {ep:02d}/{args.epochs} loss {h['train_loss']:.3f} acc {h['train_acc']:.3f} | "
              f"val loss {vloss:.3f} acc {vm['accuracy']:.4f} f1m {vm['f1_macro']:.3f} balacc {vm['balanced_accuracy']:.3f} "
              f"| {h['sec']:.0f}s", flush=True)
        score = vm["accuracy"] if args.select == "acc" else vm["f1_macro"]
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, ckpt.with_suffix(".tmp"))  # saved on every improvement, so an interrupted run keeps its best model
            ckpt.with_suffix(".tmp").replace(ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[{name}] early stop", flush=True)
                break
        # full state after every epoch (written after the best-weights file above, so the two never disagree badly)
        torch.save(dict(epoch=ep, epochs_max=args.epochs, model=model.state_dict(), opt=opt.state_dict(),
                        sched=sched.state_dict(), scaler=scaler.state_dict(), hist=hist, best=best, bad=bad,
                        elapsed=time.time() - t_start), resume_file.with_suffix(".tmp"))
        resume_file.with_suffix(".tmp").replace(resume_file)
        if stop_file.exists():
            print(f"[{name}] PAUSED after epoch {ep}/{args.epochs} (STOP file found). Continue with --resume.", flush=True)
            raise SystemExit(3)
        if args.duty < 1.0 or args.max_temp:                  # gentle on the laptop: rest after each epoch and wait while the GPU is hot
            slept = h["sec"] * (1 / args.duty - 1) if args.duty < 1.0 else 0.0                # (rest/cooling time is NOT counted as training time)
            time.sleep(slept)
            while args.max_temp and (gt := gpu_temp()) is not None and gt > args.max_temp:
                print(f"[{name}] GPU {gt} C > {args.max_temp} C - cooling", flush=True)
                time.sleep(20); slept += 20
            t_start += slept
    train_time = time.time() - t_start
    model.load_state_dict(best_state)

    res = dict(name=name, model=args.model, size=size, batch_size=bs, lr=lr, bb_mult=bb_mult, epochs_run=len(hist),
               epochs_max=args.epochs, aug=args.aug, prep=args.prep, fold=args.fold, dropout=args.dropout, wd=args.wd,
               smoothing=args.smoothing, cw_power=args.cw_power, mixup=args.mixup, pretrained=not args.scratch,
               params_total_M=total_p / 1e6, params_trainable_M=train_p / 1e6,
               checkpoint=str(ckpt), checkpoint_MB=ckpt.stat().st_size / 1e6, train_time_min=train_time / 60)
    preds = {}
    for split in ("train", "val", "test"):
        t0 = time.time()
        p, y = predict(model, data, split, size)
        res[split] = compute_metrics(p, y)
        if split == "test":
            res["inference_img_per_s"] = len(y) / (time.time() - t0)
        preds[f"{split}_probs"], preds[f"{split}_y"] = p, y
    np.savez_compressed(run_dir / "preds.npz", **preds)
    res["history"] = hist
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    resume_file.unlink(missing_ok=True)  # run finished, the resume state is no longer needed
    save_plots(name, hist, preds["test_probs"], preds["test_y"], res["test"]["confusion_matrix"])
    t = res
    print(f"[{name}] DONE  train acc {t['train']['accuracy']:.4f} | val acc {t['val']['accuracy']:.4f} | "
          f"TEST acc {t['test']['accuracy']:.4f} f1m {t['test']['f1_macro']:.3f} auc {t['test']['auc_macro_ovr']:.3f} "
          f"balacc {t['test']['balanced_accuracy']:.3f} | {train_time / 60:.1f} min", flush=True)
    return res


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--size", type=int, default=0)
    ap.add_argument("--bs", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0)
    ap.add_argument("--bb_mult", type=float, default=None)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--smoothing", type=float, default=0.05)
    ap.add_argument("--cw_power", type=float, default=0.5, help="class-weight exponent; 0 = no weighting")
    ap.add_argument("--aug", default="basic", choices=["none", "basic", "strong", "photo", "mild"])
    ap.add_argument("--mixup", type=float, default=0.0, help="mixup Beta(a, a) alpha; 0 = off (running train acc in the log is then only approximate; the reported train accuracy is measured on clean images)")
    ap.add_argument("--prep", default="none")
    ap.add_argument("--fold", type=int, default=0, help="cross-validation fold used as TEST set (0..4)")
    ap.add_argument("--select", default="acc", choices=["acc", "f1"])
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="subsample train set (debug)")
    ap.add_argument("--scratch", action="store_true", help="no ImageNet weights")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from <name>.resume.pt if it exists (same --epochs required)")
    ap.add_argument("--duty", type=float, default=1.0, help="fraction of the time the GPU works: <1 sleeps after every epoch (0.6 = rest 2/3 of the epoch time)")
    ap.add_argument("--max_temp", type=int, default=0, help="pause after an epoch while the GPU is hotter than this many C (0 = off)")
    return ap.parse_args()


if __name__ == "__main__":
    run(parse())
