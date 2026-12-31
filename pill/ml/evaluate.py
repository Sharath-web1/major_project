"""Step 4 - aggregate the 5 cross-validation folds of every model into tables, pooled confusion matrices / ROC curves
and comparison charts.

    python ml/evaluate.py

Pooled = the test predictions of the 5 folds concatenated: every one of the 434 images is predicted exactly once by a
model that never saw it in training or validation. Fold-level numbers (mean +/- std) show how much the result moves.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import CLASS_NAMES, FIGURES, N_FOLDS, REPORT, RESULTS  # noqa: E402
from train import compute_metrics  # noqa: E402

MODELS = ["custom_cnn", "vgg16", "inception_v3", "resnet50"]
DEFECT_IDX = [i for i, c in enumerate(CLASS_NAMES) if c != "good"]


def load():
    R = {}
    for m in MODELS:
        folds = []
        for k in range(N_FOLDS):
            d = RESULTS / f"pill_{m}_f{k}"
            if (d / "metrics.json").exists():
                folds.append((json.loads((d / "metrics.json").read_text()), np.load(d / "preds.npz")))
        R[m] = folds
    return R


def pooled(folds):
    P = np.concatenate([p["test_probs"] for _, p in folds])
    Y = np.concatenate([p["test_y"] for _, p in folds])
    return P, Y


def qc_view(P, Y):
    """Quality-control view: is the pill good or defective at all (any of the 7 defect types)?"""
    pred = P.argmax(1)
    d = Y != 0
    return dict(defect_recall=float((pred[d] != 0).mean()), false_reject=float((pred[~d] != 0).mean()),
                binary_acc=float(((pred != 0) == d).mean()))


def row(name, kind, P, Y, folds=None, params=None):
    t = compute_metrics(P, Y)
    r = dict(run=name, type=kind, n_test=len(Y), params_M=params, pooled_acc=t["accuracy"], precision=t["precision_macro"],
             recall=t["recall_macro"], f1=t["f1_macro"], auc=t["auc_macro_ovr"], balanced_acc=t["balanced_accuracy"],
             **{f"acc_{c}": t["per_class"][c]["recall_class_accuracy"] for c in CLASS_NAMES}, **qc_view(P, Y))
    if folds:
        ta = np.array([m["test"]["accuracy"] for m, _ in folds])
        r.update(folds=len(folds), test_acc_mean=ta.mean(), test_acc_std=ta.std(ddof=1) if len(ta) > 1 else float("nan"),
                 train_acc=np.mean([m["train"]["accuracy"] for m, _ in folds]), val_acc=np.mean([m["val"]["accuracy"] for m, _ in folds]),
                 f1_fold_mean=np.mean([m["test"]["f1_macro"] for m, _ in folds]),
                 train_min_total=sum(m["train_time_min"] for m, _ in folds), img_per_s=np.mean([m["inference_img_per_s"] for m, _ in folds]),
                 epochs_run_mean=np.mean([m["epochs_run"] for m, _ in folds]))
    return r, t


def plots(R, rows, results):
    cmap = {"custom_cnn": "#4c78a8", "vgg16": "#f58518", "inception_v3": "#54a24b", "resnet50": "#e45756", "ensemble_all4": "#b279a2"}
    for m, (P, Y) in results.items():
        out = FIGURES / m
        out.mkdir(parents=True, exist_ok=True)
        cm = np.array(compute_metrics(P, Y)["confusion_matrix"]); cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        K = len(CLASS_NAMES)
        fig, ax = plt.subplots(figsize=(7.2, 6.2))
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(K)); ax.set_xticklabels(CLASS_NAMES, rotation=40, ha="right"); ax.set_yticks(range(K)); ax.set_yticklabels(CLASS_NAMES)
        for i in range(K):
            for j in range(K):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8, color="white" if cmn[i, j] > 0.5 else "black")
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{m} - pooled test predictions (434 images, counts)")
        fig.tight_layout(); fig.savefig(out / "confusion_matrix_pooled.png", dpi=110); plt.close(fig)
        fig, ax = plt.subplots(figsize=(5.4, 4.6))
        for c in range(K):
            yt = (Y == c).astype(int)
            fpr, tpr, _ = roc_curve(yt, P[:, c]); ax.plot(fpr, tpr, label=f"{CLASS_NAMES[c]} ({roc_auc_score(yt, P[:, c]):.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.6); ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title(f"{m} - ROC one-vs-rest (pooled)")
        ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out / "roc_pooled.png", dpi=110); plt.close(fig)

    df = pd.DataFrame(rows)
    base = 100 * (293 / 434)
    single = df[df.type == "single"]
    # accuracy bars: train / val / test(mean over folds, error bar = std) + per-fold dots
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(len(single)); w = 0.26
    ax.bar(x - w, 100 * single.train_acc, w, label="train", color="#9ecae1")
    ax.bar(x, 100 * single.val_acc, w, label="validation", color="#4292c6")
    ax.bar(x + w, 100 * single.test_acc_mean, w, yerr=100 * single.test_acc_std, capsize=3, label="test (mean +/- std of 5 folds)", color="#08519c")
    for i, m in enumerate(single.run):
        ax.scatter([i + w] * len(R[m]), [100 * mm["test"]["accuracy"] for mm, _ in R[m]], s=10, color="white", edgecolor="k", zorder=3)
    ax.axhline(base, color="#999", ls=":", lw=1, label=f"always predict 'good' ({base:.1f}%)"); ax.axhline(80, color="#e45756", ls="--", lw=1, label="80% target")
    ax.set_xticks(x); ax.set_xticklabels(single.run); ax.set_ylim(40, 101); ax.set_ylabel("accuracy (%)")
    ax.set_title("Pill defects - train / validation / test accuracy"); ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(FIGURES / "cmp_accuracy.png", dpi=120); plt.close(fig)
    # class-wise heatmap
    d = df.copy()
    M = 100 * d[[f"acc_{c}" for c in CLASS_NAMES]].values
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(d) + 1.6))
    im = ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(CLASS_NAMES))); ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right"); ax.set_yticks(range(len(d))); ax.set_yticklabels(d.run)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8)
    ax.set_title("Class-wise accuracy (% of each class found correctly, pooled over 5 folds)"); fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(FIGURES / "cmp_classwise.png", dpi=120); plt.close(fig)
    # accuracy vs size
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for _, r in d.iterrows():
        ax.scatter(r.params_M, 100 * r.pooled_acc, s=60, color=cmap.get(r.run, "gray")); ax.annotate(r.run, (r.params_M, 100 * r.pooled_acc), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.axhline(base, color="#999", ls=":", lw=1); ax.set_xscale("log"); ax.set_xlabel("parameters (millions, log)"); ax.set_ylabel("pooled test accuracy (%)")
    ax.set_title("Accuracy vs model size"); fig.tight_layout(); fig.savefig(FIGURES / "cmp_size_vs_acc.png", dpi=120); plt.close(fig)


def build():
    R = load()
    rows, results = [], {}
    for m, folds in R.items():
        if not folds:
            continue
        P, Y = pooled(folds)
        r, _ = row(m, "single", P, Y, folds, folds[0][0]["params_total_M"])
        rows.append(r); results[m] = (P, Y)
    full = [m for m in MODELS if m in R and len(R[m]) == N_FOLDS]
    if len(full) >= 2:  # soft-voting ensemble of every model that finished all folds
        P = np.mean([pooled(R[m])[0] for m in full], 0); Y = pooled(R[full[0]])[1]
        r, _ = row("ensemble_all4" if len(full) == 4 else f"ensemble_{len(full)}", "ensemble", P, Y, None, sum(R[m][0][0]["params_total_M"] for m in full))
        rows.append(r); results[r["run"]] = (P, Y)
    df = pd.DataFrame(rows)
    df.to_csv(REPORT / "results_summary.csv", index=False)
    per_fold = pd.DataFrame([dict(model=m, fold=k, train_acc=mm["train"]["accuracy"], val_acc=mm["val"]["accuracy"], test_acc=mm["test"]["accuracy"],
                                  f1=mm["test"]["f1_macro"], auc=mm["test"]["auc_macro_ovr"], epochs_run=mm["epochs_run"], train_min=mm["train_time_min"])
                             for m, folds in R.items() for k, (mm, _) in enumerate(folds)])
    per_fold.to_csv(REPORT / "results_per_fold.csv", index=False)
    plots(R, rows, results)
    return R, df, per_fold, results


if __name__ == "__main__":
    R, df, per_fold, results = build()
    cols = ["run", "folds", "train_acc", "val_acc", "test_acc_mean", "test_acc_std", "pooled_acc", "precision", "recall", "f1", "auc", "defect_recall", "false_reject"]
    print(df[[c for c in cols if c in df]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
