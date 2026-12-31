"""Data loading, metrics and charts for the consolidated project report (ml/make_project_report.py).

Everything is recomputed from the saved predictions (preds.npz) and metrics.json files of both projects, using only numpy / scikit-learn, and cross-checked
against the numbers the two existing reports already show (see `CHECKS`). Chart colours: the validated 8-slot categorical palette in a FIXED order per model
(the colour follows the model, never its rank), thin marks, recessive grid, direct value labels.
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
AIR, PILL = ROOT / "results", ROOT / "pill" / "results"
FIG = ROOT / "project_report_figures"
FIG.mkdir(exist_ok=True)

AIR_CLASSES = ["crack", "dent", "scratch", "corrosion", "other"]
PILL_CLASSES = ["good", "color", "combined", "contamination", "crack", "faulty_imprint", "pill_type", "scratch"]
A_MODELS = ["resnet50", "inception_v3", "mobilenetv3", "resnet18", "vgg19", "efficientnet_b0", "vgg16", "custom_cnn"]
P_MODELS = ["resnet50", "vgg16", "inception_v3", "custom_cnn"]

# ----------------------------------------------------------------------------- style (validated default palette, fixed slot per model)
INK, INK2, MUTED, GRID, BASE, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MODEL_COLOR = {"custom_cnn": CAT[0], "vgg16": CAT[1], "vgg19": CAT[2], "resnet18": CAT[3], "resnet50": CAT[4],
               "inception_v3": CAT[5], "mobilenetv3": CAT[6], "efficientnet_b0": CAT[7]}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
    "axes.edgecolor": BASE, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "xtick.color": MUTED, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "legend.frameon": False, "legend.fontsize": 8,
})

CHECKS = []          # (description, passed)


def check(desc, a, b, tol):
    CHECKS.append((desc, abs(a - b) <= tol))


# ----------------------------------------------------------------------------- metrics
def metrics(P, y, n):
    """Same definitions as ml/train.py compute_metrics (macro averages, one-vs-rest AUC)."""
    pred = P.argmax(1)
    labels = list(range(n))
    p, r, f, sup = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    onehot = np.eye(n)[y]
    return dict(acc=float((pred == y).mean()), bal=float(r.mean()), prec=float(p.mean()), rec=float(r.mean()), f1=float(f.mean()),
                auc=float(roc_auc_score(onehot, P, average="macro", multi_class="ovr")),
                cls_prec=p, cls_rec=r, cls_f1=f, cls_auc=np.array([roc_auc_score(onehot[:, c], P[:, c]) for c in labels]), support=sup,
                cm=confusion_matrix(y, pred, labels=labels), pred=pred)


def qc_stats(m, y):
    """Pill quality-control view: share of defective pills not called 'good', share of good pills wrongly rejected."""
    return float((m["pred"][y != 0] != 0).mean()), float((m["pred"][y == 0] != 0).mean())


def fit_status(train, val):
    flags = [n for n, c in (("over-fit", train - val > 0.05), ("under-fit", train < 0.90)) if c]
    return " + ".join(flags) or "ok"


# ----------------------------------------------------------------------------- loaders
def _json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_air(name):
    d = AIR / name
    if not (d / "metrics.json").exists():
        return None
    meta, z = _json(d / "metrics.json"), np.load(d / "preds.npz")
    r = dict(name=name, meta=meta, te=(z["test_probs"], z["test_y"]), va=(z["val_probs"], z["val_y"]), tr=(z["train_probs"], z["train_y"]))
    r["m"] = metrics(*r["te"], 5)
    r.update(train=meta["train"]["accuracy"], val=meta["val"]["accuracy"], params=meta["params_total_M"], minutes=meta["train_time_min"])
    check(f"aircraft {name}: recomputed test accuracy = metrics.json", r["m"]["acc"], meta["test"]["accuracy"], 1e-9)
    check(f"aircraft {name}: recomputed macro-F1 = metrics.json", r["m"]["f1"], meta["test"]["f1_macro"], 1e-6)
    check(f"aircraft {name}: recomputed AUC = metrics.json", r["m"]["auc"], meta["test"]["auc_macro_ovr"], 1e-6)
    return r


def load_pill(prefix):
    """Pooled out-of-fold results of one pill setting (5 folds); None if any fold is missing."""
    ms, Ps, ys = [], [], []
    for k in range(5):
        d = PILL / f"{prefix}_f{k}"
        if not (d / "metrics.json").exists():
            return None
        ms.append(_json(d / "metrics.json"))
        z = np.load(d / "preds.npz")
        Ps.append(z["test_probs"]); ys.append(z["test_y"])
    P, y = np.concatenate(Ps), np.concatenate(ys)
    m = metrics(P, y, 8)
    dr, fr = qc_stats(m, y)
    return dict(name=prefix, meta=ms[0], te=(P, y), m=m, defect_caught=dr, false_reject=fr,
                train=float(np.mean([x["train"]["accuracy"] for x in ms])), val=float(np.mean([x["val"]["accuracy"] for x in ms])),
                fold_acc=[x["test"]["accuracy"] for x in ms], params=ms[0]["params_total_M"], minutes=float(sum(x["train_time_min"] for x in ms)))


def ensemble_air(runs, members):
    P = np.mean([runs[n]["te"][0] for n in members], 0)
    y = runs[members[0]]["te"][1]
    acc = lambda key: float((np.mean([runs[n][key][0] for n in members], 0).argmax(1) == runs[members[0]][key][1]).mean())
    m = metrics(P, y, 5)
    return dict(name="", members=members, te=(P, y), m=m, train=acc("tr"), val=acc("va"), params=sum(runs[n]["params"] for n in members), minutes=float("nan"))


def ensemble_pill(runs, members):
    P = np.mean([runs[n]["te"][0] for n in members], 0)
    y = runs[members[0]]["te"][1]
    m = metrics(P, y, 8)
    dr, fr = qc_stats(m, y)
    return dict(name="", members=members, te=(P, y), m=m, defect_caught=dr, false_reject=fr, train=float("nan"), val=float("nan"),
                params=sum(runs[n]["params"] for n in members), minutes=float("nan"), fold_acc=None)


def mcnemar_p(ra, rb):
    """Exact two-sided McNemar test on the same test images: do models a and b differ in which images they get right? Returns (a-only-correct, b-only-correct, p)."""
    from scipy.stats import binomtest
    (Pa, y), (Pb, y2) = ra["te"], rb["te"]
    assert (y == y2).all()
    ca, cb = Pa.argmax(1) == y, Pb.argmax(1) == y
    n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return n10, n01, (1.0 if n10 + n01 == 0 else float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue))


def chain(base, stages, val_of, gain=0.01):
    """Winner chain used in the tuning studies: the best setting of each stage replaces the current best only if its (mean) validation accuracy
    is at least `gain` ahead of it. `stages` is a list of lists of setting names."""
    best = base
    for names in stages:
        names = [n for n in names if val_of(n) is not None]
        if not names:
            continue
        top = max(names, key=val_of)
        if val_of(top) - val_of(best) >= gain:
            best = top
    return best


# ----------------------------------------------------------------------------- charts
def macro_roc(P, y, n):
    grid, tprs = np.linspace(0, 1, 501), []
    for c in range(n):
        if (y == c).sum() == 0:
            continue
        fpr, tpr, _ = roc_curve((y == c).astype(int), P[:, c])
        tprs.append(np.interp(grid, fpr, tpr))
    return grid, np.mean(tprs, 0)


def _save(fig, name):
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return f"project_report_figures/{name}"


def fig_dots(rows, title, fname, xlabel, target=None, xlim=None, note=None):
    """Dot plot, best at the top. rows = [(label, value, colour)]; direct value labels; optional dashed target line."""
    rows = sorted(rows, key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 1.3))
    ys = np.arange(len(rows))
    ax.hlines(ys, xlim[0] if xlim else 0, [r[1] for r in rows], color=GRID, lw=1.0, zorder=1)
    ax.scatter([r[1] for r in rows], ys, c=[r[2] for r in rows], s=60, zorder=3, edgecolor=SURF, linewidth=1.5)
    for y_, r in zip(ys, rows):
        ax.text(r[1] + (xlim[1] - xlim[0] if xlim else 100) * 0.012, y_, f"{r[1]:.2f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlabel(xlabel)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_ylim(-1.0, len(rows) - 0.4)
    if target:
        ax.axvline(target, color=MUTED, ls="--", lw=1)
        ax.text(target, -0.75, f" {target:g}% target", color=INK2, fontsize=8, va="center", ha="left")
    ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left")
    return _save(fig, fname)


def fig_roc(curves, title, fname, zoom):
    """curves = [(label, (fpr, tpr), colour, linestyle)]; two panels: full range and a zoom on the top-left corner."""
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.2))
    for ax, z in zip(axs, (None, zoom)):
        for label, (fpr, tpr), col, ls in curves:
            ax.plot(fpr, tpr, color=col, lw=1.8, ls=ls, label=label)
        if z is None:
            ax.plot([0, 1], [0, 1], color=BASE, lw=1, ls=":")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_title("ROC curve (macro average over classes)", loc="left")
        else:
            ax.set_xlim(*z[:2]); ax.set_ylim(*z[2:]); ax.set_title("Zoom on the top-left corner", loc="left")
        ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    axs[0].legend(loc="lower right", fontsize=7.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return _save(fig, fname)


def fig_roc_classes(P, y, classes, auc, title, fname):
    fig, ax = plt.subplots(figsize=(5.4, 4.3))
    for c, name in enumerate(classes):
        if (y == c).sum() == 0:
            continue
        fpr, tpr, _ = roc_curve((y == c).astype(int), P[:, c])
        ax.plot(fpr, tpr, color=CAT[c], lw=1.8, label=f"{name} (AUC {auc[c]:.3f}, n={int((y == c).sum())})")
    ax.plot([0, 1], [0, 1], color=BASE, lw=1, ls=":")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    ax.legend(loc="lower right", fontsize=7.5); ax.set_title(title, loc="left")
    return _save(fig, fname)


def fig_cm(cm, classes, title, fname):
    n = len(classes)
    frac = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(0.62 * n + 2.6, 0.62 * n + 2.0))
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm[i, j]}\n{100 * frac[i, j]:.0f}%", ha="center", va="center", fontsize=6.5 if n > 5 else 7.5,
                    color="white" if frac[i, j] > 0.55 else INK)
    ax.set_xticks(range(n)); ax.set_xticklabels(classes, rotation=45, ha="right"); ax.set_yticks(range(n)); ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.set_title(title, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    return _save(fig, fname)


def fig_before_after(rows, title, fname, xlabel, xlim):
    """Dumbbell chart. rows = [(label, before, after_or_None)]; before = blue, after = orange; untuned rows show only the blue dot."""
    rows = list(rows)[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 0.46 * len(rows) + 1.5))
    ys = np.arange(len(rows))
    for y_, (lab, b, a) in zip(ys, rows):
        if a is not None:
            ax.plot([b, a], [y_, y_], color=BASE, lw=2, zorder=1)
            ax.scatter([a], [y_], color=CAT[1], s=58, zorder=3, edgecolor=SURF, linewidth=1.5)
            ax.text(max(a, b) + (xlim[1] - xlim[0]) * 0.015, y_, f"{b:.2f} → {a:.2f}  ({a - b:+.2f})", va="center", fontsize=8, color=INK2)
        else:
            ax.text(b + (xlim[1] - xlim[0]) * 0.015, y_, f"{b:.2f}  (not tuned)", va="center", fontsize=8, color=MUTED)
        ax.scatter([b], [y_], color=CAT[0], s=58, zorder=4, edgecolor=SURF, linewidth=1.5)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(*xlim); ax.set_xlabel(xlabel); ax.grid(axis="y", visible=False)
    ax.scatter([], [], color=CAT[0], s=45, label="before tuning"); ax.scatter([], [], color=CAT[1], s=45, label="after tuning")
    ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(0, 1.0), fontsize=8)
    ax.set_title(title, loc="left", pad=22)
    return _save(fig, fname)


def fig_ladder(steps, title, fname, ylabel):
    """steps = [(label, val_acc, test_acc)] in the order the changes were adopted."""
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    x = np.arange(len(steps))
    ax.plot(x, [s[2] for s in steps], color=CAT[1], lw=2, marker="o", ms=6, mfc=CAT[1], mec=SURF, label="test accuracy")
    ax.plot(x, [s[1] for s in steps], color=CAT[0], lw=2, marker="o", ms=6, mfc=CAT[0], mec=SURF, label="validation accuracy")
    for xi, s in zip(x, steps):
        ax.text(xi, s[2] - 1.6, f"{s[2]:.1f}", ha="center", va="top", fontsize=8, color=INK2)
        ax.text(xi, s[1] + 1.4, f"{s[1]:.1f}", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels([s[0] for s in steps], fontsize=7.5)
    lo = min(min(s[1], s[2]) for s in steps); hi = max(max(s[1], s[2]) for s in steps)
    ax.set_ylim(lo - 7, hi + 6); ax.set_ylabel(ylabel); ax.legend(loc="lower right"); ax.set_title(title, loc="left")
    return _save(fig, fname)
