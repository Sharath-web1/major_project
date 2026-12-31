"""Step 6 - collect every result into comparison tables, charts and a report.

    python ml/make_report.py

Writes report/REPORT.md, report/REPORT.html (self-contained), report/results_summary.csv
and the comparison figures in report/figures/.
"""
import base64
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import CLASS_NAMES, FIGURES, REPORT, RESULTS  # noqa: E402

TARGET = 0.80


def load_runs():
    runs = {}
    for d in sorted(RESULTS.iterdir()):
        f = d / "metrics.json"
        if d.is_dir() and f.exists():
            runs[d.name] = json.loads(f.read_text())
    return runs


def kind_of(name, r):
    if r.get("task") == "detection":
        return "detector"
    if name.startswith("ensemble"):
        return "ensemble"
    if "+" in r.get("model", ""):
        return "hybrid"
    if "yolo" in r.get("model", ""):
        return "yolo-cls"
    return "single"


def row(name, r):
    t, v, tr = r["test"], r["val"], r["train"]
    return {
        "run": name, "type": kind_of(name, r), "model": r.get("model", name),
        "params_M": round(r.get("params_total_M", float("nan")), 1), "size_MB": round(r.get("checkpoint_MB", float("nan")), 1),
        "train_acc": tr["accuracy"], "val_acc": v["accuracy"], "test_acc": t["accuracy"],
        "precision": t["precision_macro"], "recall": t["recall_macro"], "f1": t["f1_macro"], "auc": t["auc_macro_ovr"],
        "balanced_acc": t["balanced_accuracy"], "f1_weighted": t["f1_weighted"],
        **{f"acc_{c}": t["per_class"][c]["recall_class_accuracy"] for c in CLASS_NAMES},
        "img_per_s": r.get("inference_img_per_s", float("nan")), "train_min": r.get("train_time_min", float("nan")),
    }


def ensembles(runs, names, tag):
    """Soft-voting (average of probabilities) of already-trained models."""
    from train import compute_metrics
    P = {s: np.mean([np.load(RESULTS / n / "preds.npz")[f"{s}_probs"] for n in names], 0) for s in ("train", "val", "test")}
    Y = {s: np.load(RESULTS / names[0] / "preds.npz")[f"{s}_y"] for s in ("train", "val", "test")}
    res = dict(name=tag, model="+".join(names), members=names, params_total_M=sum(runs[n]["params_total_M"] for n in names),
               checkpoint_MB=sum(runs[n]["checkpoint_MB"] for n in names))
    for s in P:
        res[s] = compute_metrics(P[s], Y[s])
    return res


def pct(x):
    return f"{100 * x:.2f}"


def md_table(df, cols, names=None, fmt=None):
    names = names or cols
    fmt = fmt or {}
    out = ["| " + " | ".join(names) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in fmt:
                v = fmt[c](v)
            elif isinstance(v, float):
                v = "-" if np.isnan(v) else f"{v:.3f}"
            cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def charts(df, prep_df):
    d = df[df.type != "detector"].sort_values("test_acc", ascending=False)
    # accuracy bars
    fig, ax = plt.subplots(figsize=(max(8, 0.75 * len(d)), 4.6))
    x = np.arange(len(d)); w = 0.27
    ax.bar(x - w, 100 * d.train_acc, w, label="train", color="#9ecae1")
    ax.bar(x, 100 * d.val_acc, w, label="validation", color="#4292c6")
    ax.bar(x + w, 100 * d.test_acc, w, label="test", color="#08519c")
    ax.axhline(80, color="#e45756", ls="--", lw=1, label="80% target"); ax.axhline(90, color="#54a24b", ls=":", lw=1, label="90%")
    ax.set_xticks(x); ax.set_xticklabels(d.run, rotation=45, ha="right", fontsize=8); ax.set_ylim(50, 101); ax.set_ylabel("accuracy (%)")
    ax.set_title("Training / validation / testing accuracy"); ax.legend(ncol=5, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(FIGURES / "cmp_accuracy.png", dpi=120); plt.close(fig)
    # class-wise heatmap
    fig, ax = plt.subplots(figsize=(7.5, max(3, 0.38 * len(d) + 1.2)))
    M = 100 * d[[f"acc_{c}" for c in CLASS_NAMES]].values
    im = ax.imshow(M, cmap="RdYlGn", vmin=40, vmax=100, aspect="auto")
    ax.set_xticks(range(5)); ax.set_xticklabels(CLASS_NAMES); ax.set_yticks(range(len(d))); ax.set_yticklabels(d.run, fontsize=8)
    for i in range(M.shape[0]):
        for j in range(5):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7)
    ax.set_title("Class-wise accuracy (% of each class found correctly, test)"); fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(FIGURES / "cmp_classwise.png", dpi=120); plt.close(fig)
    # accuracy vs size (lightweight story)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    col = {"single": "#4c78a8", "hybrid": "#f58518", "ensemble": "#b279a2", "yolo-cls": "#54a24b"}
    for k, g in d.groupby("type"):
        ax.scatter(g.params_M, 100 * g.test_acc, s=50, label=k, color=col.get(k, "gray"))
    for _, r in d.iterrows():
        ax.annotate(r.run, (r.params_M, 100 * r.test_acc), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
    ax.axhline(80, color="#e45756", ls="--", lw=1); ax.set_xscale("log"); ax.set_xlabel("parameters (millions, log)")
    ax.set_ylabel("test accuracy (%)"); ax.set_title("Accuracy vs model size"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "cmp_size_vs_acc.png", dpi=120); plt.close(fig)
    if prep_df is not None and len(prep_df):
        fig, ax = plt.subplots(figsize=(8, 3.8))
        p = prep_df.sort_values("test_acc")
        ax.barh(p.label, 100 * p.test_acc, color="#4c78a8")
        for i, (a, f1) in enumerate(zip(p.test_acc, p.f1)):
            ax.text(100 * a + 0.05, i, f"{100 * a:.2f}%  (F1 {f1:.3f})", va="center", fontsize=8)
        lo = 100 * p.test_acc.min() - 1.5
        ax.set_xlim(lo, 100 * p.test_acc.max() + 2); ax.set_xlabel("test accuracy (%)")
        ax.set_title("Preprocessing / augmentation study (same ResNet18, 8 epochs)")
        fig.tight_layout(); fig.savefig(FIGURES / "cmp_preprocessing.png", dpi=120); plt.close(fig)


def img_tag(path, width=None):
    return f'![{Path(path).stem}](figures/{Path(path).name})'


def build():
    runs = load_runs()
    main = {k: v for k, v in runs.items() if not k.startswith(("prepstudy_", "tune_", "tune2_", "leakcheck_", "probe_", "hyb_"))}
    # soft-voting ensembles over the best trained classifiers (members must have preds)
    cls_runs = {k: v for k, v in main.items() if v.get("task") != "detection" and "train" in v}
    ranked = sorted(cls_runs, key=lambda k: -cls_runs[k]["val"]["accuracy"])  # rank by VALIDATION accuracy (no test peeking)
    ens = {}
    for k in (2, 3, 5):
        if len(ranked) >= k:
            tag = f"ensemble_top{k}"
            ens[tag] = ensembles(runs, ranked[:k], tag)
    allr = {**main, **ens}
    df = pd.DataFrame([row(k, v) for k, v in allr.items() if "train" in v]).sort_values("test_acc", ascending=False)
    df.to_csv(REPORT / "results_summary.csv", index=False)

    def study(prefix):
        rows = []
        for k, v in runs.items():
            if k.startswith(prefix):
                r = row(k, v); r["label"] = k.replace(prefix, ""); rows.append(r)
        return pd.DataFrame(rows)
    prep_df = study("prepstudy_")
    tune_df = pd.concat([study("tune_"), study("tune2_")], ignore_index=True)  # stage 1 (tune_*) + stage 2 (tune2_*)
    leak_df = study("leakcheck_")
    charts(df, prep_df if len(prep_df) else None)
    return runs, df, prep_df, tune_df, leak_df, ens


if __name__ == "__main__":
    runs, df, prep_df, tune_df, leak_df, ens = build()
    cols = ["run", "type", "params_M", "train_acc", "val_acc", "test_acc", "precision", "recall", "f1", "auc", "balanced_acc"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
