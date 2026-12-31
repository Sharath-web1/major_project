"""Builds the consolidated project report: PROJECT_REPORT.pdf in the project root (charts in project_report_figures/).

    python -I ml/make_project_report.py          # PDF only
    python -I ml/make_project_report.py --md     # also writes PROJECT_REPORT.md

Every number is recomputed from the saved predictions / metrics of both projects (ml/pr_data.py) and cross-checked against the two existing reports
(a list of checks is printed at the end and the script stops if one fails). The PDF is printed from the HTML with Microsoft Edge (headless).
"""
import base64
import html as htmlmod
import io
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pr_data as D  # noqa: E402

ROOT = D.ROOT
pc = lambda x, d=2: f"{100 * x:.{d}f}"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
TARGET = 80.0


def T(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def fig(path, caption):
    return f"![{caption}]({path})"


# ============================================================================================================ load everything
air = {n: D.load_air(n) for n in D.A_MODELS}
rank = sorted(D.A_MODELS, key=lambda n: -air[n]["val"])                         # ensembles are chosen by VALIDATION accuracy
air_ens = {f"ensemble_top{k}": D.ensemble_air(air, rank[:k]) for k in (2, 3, 5)}
a_csv = pd.read_csv(ROOT / "report" / "results_summary.csv").set_index("run")
for n, r in {**air, **air_ens}.items():
    D.check(f"aircraft {n}: test accuracy = existing report table", r["m"]["acc"], a_csv.loc[n, "test_acc"], 1e-4)
    D.check(f"aircraft {n}: AUC = existing report table", r["m"]["auc"], a_csv.loc[n, "auc"], 1e-3)

AIR_TUNE = {
    "tune_custom_cnn_e30": ("custom_cnn", "1", "30 epochs instead of 20 (control)"),
    "tune_custom_cnn_e30_drop0.2": ("custom_cnn", "1", "control + dropout 0.2 (was 0.4)"),
    "tune_custom_cnn_e30_lr4e-3": ("custom_cnn", "1", "control + learning rate 0.004 (was 0.002)"),
    "tune_custom_cnn_e30_bs32": ("custom_cnn", "1", "control + batch size 32 (was 64)"),
    "tune2_custom_cnn_e30_drop0.2_bs32": ("custom_cnn", "2", "control + dropout 0.2 + batch size 32"),
    "tune_vgg16_bb0.15": ("vgg16", "1", "backbone learning-rate multiplier 0.15 (was 0.05)"),
    "tune_vgg16_wd1e-2": ("vgg16", "1", "weight decay 0.01 (was 1e-4)"),
    "tune_vgg16_aug-strong": ("vgg16", "1", "strong augmentation (was basic)"),
    "tune2_vgg16_bb0.15_aug-strong": ("vgg16", "2", "backbone multiplier 0.15 + strong augmentation"),
}
air_tune = {n: D.load_air(n) for n in AIR_TUNE}
air_tune = {n: r for n, r in air_tune.items() if r}
air_after = {}
for m in ("custom_cnn", "vgg16"):                                              # winner = highest VALIDATION accuracy, original included
    cands = {m: air[m], **{n: r for n, r in air_tune.items() if AIR_TUNE[n][0] == m}}
    best = max(cands, key=lambda n: cands[n]["val"])
    air_after[m] = (best, cands[best])

pill = {m: D.load_pill(f"pill_{m}") for m in D.P_MODELS}
pill_ens = D.ensemble_pill(pill, D.P_MODELS)
p_csv = pd.read_csv(ROOT / "pill" / "report" / "results_summary.csv").set_index("run")
for n, r in {**pill, "ensemble_all4": pill_ens}.items():
    D.check(f"pill {n}: pooled accuracy = existing report table", r["m"]["acc"], p_csv.loc[n, "pooled_acc"], 1e-4)
    D.check(f"pill {n}: pooled macro-F1 = existing report table", r["m"]["f1"], p_csv.loc[n, "f1"], 1e-3)

PILL_TAGS = {   # tag: (stage, description)
    "ep120": ("1", "120 epochs (was 60)"), "drop0.1": ("1", "dropout 0.1 (was 0.4)"), "bs16": ("1", "batch size 16 (was 32)"),
    "cw1.0": ("1", "full class weights, power 1.0 (was 0.5)"), "lr5e-3": ("1", "learning rate 0.005 (was 0.002)"), "lr1e-2": ("1", "learning rate 0.01"),
    "aug-none": ("1", "no augmentation (was basic)"), "aug-strong": ("1", "strong augmentation (was basic)"), "wd1e-2": ("1", "weight decay 0.01 (was 1e-4)"),
    "bb0.1": ("1", "backbone learning-rate multiplier 0.1 (was 0.2)"), "drop0.6": ("1", "dropout 0.6 (was 0.4)"), "smooth0.2": ("1", "label smoothing 0.2 (was 0.05)"),
    "aug-none_ep120": ("2", "no augmentation + 120 epochs"),
    "s3-mild": ("3", "mild augmentation (small shifts/rotation, no flips), 120 epochs"), "s3-photo": ("3", "brightness/contrast jitter only, 120 epochs"),
    "s3-gmp": ("3", "avg+max pooling, no augmentation, 120 epochs"), "s3-wd1e-2": ("3", "no augmentation, 120 epochs, weight decay 0.01"),
    "s3-ep200": ("3", "no augmentation, 200 epochs"), "s4-gmp_ep200": ("4", "avg+max pooling, no augmentation, 200 epochs"),
    "mixup0.4": ("4", "mixup (Beta 0.4)"),
}
pill_tune = {}
for p in sorted(D.PILL.iterdir()):
    if p.name.startswith("pilltune_") and p.name.endswith("_f0"):
        prefix = p.name[:-3]
        for m in D.P_MODELS:
            if prefix.startswith(f"pilltune_{m}_"):
                tag = prefix[len(f"pilltune_{m}_"):]
                r = D.load_pill(prefix)
                if r and tag in PILL_TAGS:
                    pill_tune[(m, tag)] = r
pill_after = {}
for m in D.P_MODELS:
    tags = [t for (mm, t) in pill_tune if mm == m]
    stages = [[t for t in tags if PILL_TAGS[t][0] == s] for s in "1234"]
    val_of = lambda t, m=m: pill[m]["val"] if t == "untuned" else (pill_tune[(m, t)]["val"] if (m, t) in pill_tune else None)
    best = D.chain("untuned", stages, val_of)
    pill_after[m] = (best, pill[m] if best == "untuned" else pill_tune[(m, best)])
D.check("pill custom_cnn adopted setting is s4-gmp_ep200 (as in the pill report)", float(pill_after["custom_cnn"][0] == "s4-gmp_ep200"), 1.0, 0)

LIGHT_TAGS = ["base", "lr3x", "drop0.2", "wd1e-2", "ep2x"]
FT_TAGS_A = ["base", "bb0.2", "aug-strong"]
a_light = {t: D.load_air(f"hyb_{t}") for t in LIGHT_TAGS}
a_ft = {t: D.load_air(f"hyb_ft_{t}") for t in FT_TAGS_A}
p_light = {t: D.load_pill(f"pillhyb_{t}") for t in LIGHT_TAGS}
p_ft = {t: D.load_pill(f"pillhyb_ft_{t}") for t in FT_TAGS_A}
a_light_best = D.chain("base", [[t for t in LIGHT_TAGS if t != "base"]], lambda t: a_light[t]["val"])
a_ft_best = D.chain("base", [[t for t in FT_TAGS_A if t != "base"]], lambda t: a_ft[t]["val"])
p_light_best = D.chain("base", [[t for t in LIGHT_TAGS if t != "base"]], lambda t: p_light[t]["val"])
p_ft_best = D.chain("base", [[t for t in FT_TAGS_A if t != "base"]], lambda t: p_ft[t]["val"])
D.check("aircraft fine-tuned hybrid adopted = base (as in the aircraft report)", float(a_ft_best == "base"), 1.0, 0)
D.check("pill fine-tuned hybrid adopted = bb0.2 (as in the pill report)", float(p_ft_best == "bb0.2"), 1.0, 0)

# ============================================================================================================ figures
shutil.copy2(ROOT / "report" / "figures" / "dataset_class_distribution.png", D.FIG / "air_dataset_class_distribution.png")
for src, dst in (("dataset_samples", "air_dataset_samples"), ("dataset_leakage", "air_dataset_leakage"), ("preprocessing_techniques", "air_preprocessing_techniques"),
                 ("augmentation_examples", "air_augmentation_examples")):
    shutil.copy2(ROOT / "report" / "figures" / f"{src}.png", D.FIG / f"{dst}.png")
for src, dst in (("dataset_class_distribution", "pill_dataset_class_distribution"), ("dataset_samples", "pill_dataset_samples"), ("dataset_autocrop", "pill_dataset_autocrop"),
                 ("preprocessing_techniques", "pill_preprocessing_techniques"), ("augmentation_examples", "pill_augmentation_examples")):
    shutil.copy2(ROOT / "pill" / "report" / "figures" / f"{src}.png", D.FIG / f"{dst}.png")

best_a = max(D.A_MODELS, key=lambda n: air[n]["m"]["acc"])
best_p = max(D.P_MODELS, key=lambda n: pill[n]["m"]["acc"])
F = {}
rows = [(n, 100 * air[n]["m"]["acc"], D.MODEL_COLOR[n]) for n in D.A_MODELS] + [(n, 100 * r["m"]["acc"], D.MUTED) for n, r in air_ens.items()]
F["a_dots"] = D.fig_dots(rows, "Aircraft: test accuracy of every model (grey = soft-voting ensembles)", "air_accuracy_models.png", "Test accuracy (%)", target=TARGET, xlim=(78, 96))
curves = [(f"{n} (AUC {air[n]['m']['auc']:.3f})", D.macro_roc(*air[n]["te"], 5), D.MODEL_COLOR[n], "-") for n in D.A_MODELS]
F["a_roc"] = D.fig_roc(curves, "Aircraft - ROC curves of the 8 single models (test set)", "air_roc_models.png", (0, 0.15, 0.85, 1.005))
F["a_roc_cls"] = D.fig_roc_classes(*air[best_a]["te"], D.AIR_CLASSES, air[best_a]["m"]["cls_auc"], f"Aircraft - per-class ROC, {best_a}", "air_roc_classes_best.png")
F["a_cm"] = D.fig_cm(air[best_a]["m"]["cm"], D.AIR_CLASSES, f"Aircraft - confusion matrix, {best_a} (test)", "air_cm_best.png")
F["a_ba"] = D.fig_before_after([(n, 100 * air[n]["m"]["acc"], 100 * air_after[n][1]["m"]["acc"] if n in air_after else None) for n in D.A_MODELS],
                               "Aircraft - test accuracy before and after hyper-parameter tuning", "air_before_after.png", "Test accuracy (%)", (78, 98))
c0, c1, c2 = air["custom_cnn"], air_tune["tune_custom_cnn_e30"], air_tune["tune_custom_cnn_e30_drop0.2"]
F["a_lad"] = D.fig_ladder([("original\n(20 epochs)", 100 * c0["val"], 100 * c0["m"]["acc"]), ("30 epochs", 100 * c1["val"], 100 * c1["m"]["acc"]),
                           ("+ dropout 0.2", 100 * c2["val"], 100 * c2["m"]["acc"])], "Aircraft custom CNN - what raised the accuracy", "air_ladder_custom.png", "Accuracy (%)")

rows = [(n, 100 * pill[n]["m"]["acc"], D.MODEL_COLOR[n]) for n in D.P_MODELS] + [("ensemble_all4", 100 * pill_ens["m"]["acc"], D.MUTED)]
F["p_dots"] = D.fig_dots(rows, "Pill: pooled test accuracy of every model (grey = soft-voting ensemble)", "pill_accuracy_models.png", "Pooled test accuracy (%)", target=TARGET, xlim=(65, 95))
curves = [(f"{n} (AUC {pill[n]['m']['auc']:.3f})", D.macro_roc(*pill[n]["te"], 8), D.MODEL_COLOR[n], "-") for n in D.P_MODELS]
curves.append((f"ensemble of the 4 (AUC {pill_ens['m']['auc']:.3f})", D.macro_roc(*pill_ens["te"], 8), D.INK, "--"))
F["p_roc"] = D.fig_roc(curves, "Pill - ROC curves (pooled out-of-fold predictions)", "pill_roc_models.png", (0, 0.3, 0.6, 1.005))
F["p_roc_cls"] = D.fig_roc_classes(*pill[best_p]["te"], D.PILL_CLASSES, pill[best_p]["m"]["cls_auc"], f"Pill - per-class ROC, {best_p}", "pill_roc_classes_best.png")
F["p_cm"] = D.fig_cm(pill[best_p]["m"]["cm"], D.PILL_CLASSES, f"Pill - confusion matrix, {best_p} (pooled)", "pill_cm_best.png")
F["p_ba"] = D.fig_before_after([(n, 100 * pill[n]["m"]["acc"], 100 * pill_after[n][1]["m"]["acc"] if pill_after[n][0] != "untuned" else None) for n in D.P_MODELS],
                               "Pill - pooled test accuracy before and after hyper-parameter tuning", "pill_before_after.png", "Pooled test accuracy (%)", (65, 95))
pc0 = pill["custom_cnn"]
ladder_tags = ["aug-none", "aug-none_ep120", "s3-ep200", "s4-gmp_ep200"]
ladder_lab = ["untuned", "no\naugmentation", "+ 120\nepochs", "200\nepochs", "+ avg/max\npooling"]
steps = [(ladder_lab[0], 100 * pc0["val"], 100 * pc0["m"]["acc"])] + [(l, 100 * pill_tune[("custom_cnn", t)]["val"], 100 * pill_tune[("custom_cnn", t)]["m"]["acc"])
                                                                     for l, t in zip(ladder_lab[1:], ladder_tags)]
F["p_lad"] = D.fig_ladder(steps, "Pill custom CNN - what raised the accuracy", "pill_ladder_custom.png", "Accuracy (%)")

a_ft_b, a_lt_b, p_ft_b, p_lt_b = a_ft[a_ft_best], a_light[a_light_best], p_ft[p_ft_best], p_light[p_light_best]
r50a, inca, r50p, incp = air["resnet50"], air["inception_v3"], pill["resnet50"], pill["inception_v3"]
F["ha_dots"] = D.fig_dots([("resnet50 (single)", 100 * r50a["m"]["acc"], D.MODEL_COLOR["resnet50"]), ("inception_v3 (single)", 100 * inca["m"]["acc"], D.MODEL_COLOR["inception_v3"]),
                           ("hybrid, fine-tuned", 100 * a_ft_b["m"]["acc"], D.INK), ("hybrid, light (frozen backbones)", 100 * a_lt_b["m"]["acc"], D.MUTED)],
                          "Aircraft - hybrid vs its two parts (test accuracy)", "hyb_air_accuracy.png", "Test accuracy (%)", target=TARGET, xlim=(80, 96))
F["hp_dots"] = D.fig_dots([("resnet50 (single)", 100 * r50p["m"]["acc"], D.MODEL_COLOR["resnet50"]), ("inception_v3 (single)", 100 * incp["m"]["acc"], D.MODEL_COLOR["inception_v3"]),
                           ("hybrid, fine-tuned", 100 * p_ft_b["m"]["acc"], D.INK), ("hybrid, light (frozen backbones)", 100 * p_lt_b["m"]["acc"], D.MUTED)],
                          "Pill - hybrid vs its two parts (pooled test accuracy)", "hyb_pill_accuracy.png", "Pooled test accuracy (%)", target=TARGET, xlim=(65, 95))
mk = lambda r50, inc, ft, lt, n: [(f"resnet50 (AUC {r50['m']['auc']:.3f})", D.macro_roc(*r50["te"], n), D.MODEL_COLOR["resnet50"], "-"),
                                  (f"inception_v3 (AUC {inc['m']['auc']:.3f})", D.macro_roc(*inc["te"], n), D.MODEL_COLOR["inception_v3"], "-"),
                                  (f"hybrid, fine-tuned (AUC {ft['m']['auc']:.3f})", D.macro_roc(*ft["te"], n), D.INK, "-"),
                                  (f"hybrid, light (AUC {lt['m']['auc']:.3f})", D.macro_roc(*lt["te"], n), D.MUTED, "--")]
F["ha_roc"] = D.fig_roc(mk(r50a, inca, a_ft_b, a_lt_b, 5), "Aircraft - ROC curves, hybrids vs their parts (test set)", "hyb_air_roc.png", (0, 0.15, 0.85, 1.005))
F["hp_roc"] = D.fig_roc(mk(r50p, incp, p_ft_b, p_lt_b, 8), "Pill - ROC curves, hybrids vs their parts (pooled)", "hyb_pill_roc.png", (0, 0.3, 0.6, 1.005))
F["ha_cm"] = D.fig_cm(a_ft_b["m"]["cm"], D.AIR_CLASSES, "Aircraft - fine-tuned hybrid (test)", "hyb_air_cm.png")
F["hp_cm"] = D.fig_cm(p_ft_b["m"]["cm"], D.PILL_CLASSES, "Pill - fine-tuned hybrid (pooled)", "hyb_pill_cm.png")
F["h_ba"] = D.fig_before_after([("aircraft: fine-tuned hybrid", 100 * a_ft["base"]["m"]["acc"], 100 * a_ft_b["m"]["acc"] if a_ft_best != "base" else None),
                                ("aircraft: light hybrid", 100 * a_light["base"]["m"]["acc"], 100 * a_lt_b["m"]["acc"] if a_light_best != "base" else None),
                                ("pill: fine-tuned hybrid", 100 * p_ft["base"]["m"]["acc"], 100 * p_ft_b["m"]["acc"] if p_ft_best != "base" else None),
                                ("pill: light hybrid", 100 * p_light["base"]["m"]["acc"], 100 * p_lt_b["m"]["acc"] if p_light_best != "base" else None)],
                               "Hybrid models - test accuracy before and after tuning", "hyb_before_after.png", "Test accuracy (%)", (65, 98))
F["ha_lad"] = D.fig_ladder([("light hybrid\n(frozen backbones)", 100 * a_light["base"]["val"], 100 * a_light["base"]["m"]["acc"]),
                            ("fine-tuned\nhybrid", 100 * a_ft["base"]["val"], 100 * a_ft["base"]["m"]["acc"])],
                           "Aircraft hybrid - what raised the accuracy", "hyb_air_ladder.png", "Accuracy (%)")
F["hp_lad"] = D.fig_ladder([("light hybrid\n(frozen backbones)", 100 * p_light["base"]["val"], 100 * p_light["base"]["m"]["acc"]),
                            ("fine-tuned\nhybrid", 100 * p_ft["base"]["val"], 100 * p_ft["base"]["m"]["acc"]),
                            ("+ backbone lr x2", 100 * p_ft["bb0.2"]["val"], 100 * p_ft["bb0.2"]["m"]["acc"])],
                           "Pill hybrid - what raised the accuracy", "hyb_pill_ladder.png", "Accuracy (%)")

# ============================================================================================================ small helpers for the text
mc = {("air", n): D.mcnemar_p(a_ft_b, r) for n, r in (("resnet50", r50a), ("inception_v3", inca))}
mc.update({("pill", n): D.mcnemar_p(p_ft_b, r) for n, r in (("resnet50", r50p), ("inception_v3", incp))})
mc_txt = lambda ds: "; ".join(f"vs {n}: {mc[(ds, n)][0]} images only the hybrid gets right, {mc[(ds, n)][1]} only {n}, p = {mc[(ds, n)][2]:.3f}" for n in ("resnet50", "inception_v3"))
mc_any = lambda ds: any(mc[(ds, n)][2] < 0.05 for n in ("resnet50", "inception_v3"))


def rel(ds, n):
    n10, n01, p = mc[(ds, n)]
    if p >= 0.05:
        return f"statistically level with {n} (McNemar p = {p:.2f})"
    return f"{'below' if n10 < n01 else 'above'} {n} (McNemar p = {p:.3f}, not corrected for the four comparisons made)"
se_a = 100 * (air[best_a]["m"]["acc"] * (1 - air[best_a]["m"]["acc"]) / 4094) ** 0.5
se_p = 100 * (pill[best_p]["m"]["acc"] * (1 - pill[best_p]["m"]["acc"]) / 434) ** 0.5
src = D._json(D.AIR / "dataset_insights.json")
split = D._json(D.AIR / "split_summary.json")
pins = D._json(D.PILL / "dataset_insights.json")


def air_acc_table(items):
    rows = []
    for n, r in items:
        rows.append([n, "ensemble" if n.startswith("ensemble") else "single", f"{r['params']:.1f}", pc(r["train"]), pc(r["val"]), f"**{pc(r['m']['acc'])}**",
                     f"{100 * (r['train'] - r['val']):+.1f}", D.fit_status(r["train"], r["val"]), "-" if np.isnan(r["minutes"]) else f"{r['minutes']:.1f}"])
    return T(["Model", "Type", "Params (M)", "Train acc %", "Val acc %", "Test acc %", "Train-val gap (pts)", "Fit status", "Train time (min)"], rows)


def metric_table(items, qc=False):
    rows = []
    for n, r in items:
        m = r["m"]
        row = [n, f"{m['prec']:.3f}", f"{m['rec']:.3f}", f"{m['f1']:.3f}", f"{m['auc']:.3f}", f"{m['bal']:.3f}"]
        if qc:
            row += [pc(r["defect_caught"], 1), pc(r["false_reject"], 1)]
        rows.append(row)
    return T(["Model", "Precision (macro)", "Recall (macro)", "F1 (macro)", "ROC-AUC (macro, one-vs-rest)", "Balanced accuracy"] + (["Defective pills caught %", "Good pills wrongly rejected %"] if qc else []), rows)


def classwise_table(items, classes):
    return T(["Model"] + [c.replace("_", " ") for c in classes], [[n] + [pc(v) for v in r["m"]["cls_rec"]] for n, r in items])


def best_class_table(r, classes):
    m = r["m"]
    return T(["Class", "Test samples", "Precision", "Recall (= class accuracy)", "F1", "ROC-AUC"],
             [[c, int(m["support"][i]), f"{m['cls_prec'][i]:.3f}", f"{m['cls_rec'][i]:.3f}", f"{m['cls_f1'][i]:.3f}", f"{m['cls_auc'][i]:.3f}"] for i, c in enumerate(classes)])


def acc_pm(r):
    return f"{100 * np.mean(r['fold_acc']):.1f} +/- {100 * np.std(r['fold_acc']):.1f}"


def pill_acc_table(items):
    rows = []
    for n, r in items:
        ens = r.get("fold_acc") is None
        rows.append([n, f"{r['params']:.1f}", "-" if ens else pc(r["train"], 1), "-" if ens else pc(r["val"], 1), f"**{pc(r['m']['acc'], 1)}**", "-" if ens else acc_pm(r),
                     "-" if ens else f"{100 * (r['train'] - r['val']):+.1f}", "-" if ens else D.fit_status(r["train"], r["val"]), "-" if ens else f"{r['minutes']:.0f}"])
    return T(["Model", "Params (M)", "Train acc %", "Val acc %", "Pooled test acc %", "Test acc % per fold (mean +/- std)", "Train-val gap (pts)", "Fit status", "Train time, 5 folds (min)"], rows)


def settings_air(meta):
    s = f"{meta['epochs_max']} ep, dropout {meta['dropout']:g}, wd {meta['wd']:g}, lr {meta['lr']:g}, batch {meta['batch_size']}"
    if meta.get("bb_mult") not in (None, 1.0, 0.0):
        s += f", backbone x{meta['bb_mult']:g}"
    return s + f", aug {meta['aug']}"


# ============================================================================================================ the document
md = []
A = md.append
A("# Aircraft and pill defect classification with transfer learning - project report\n")
A(f"*Datasets: Aircraft Surface Defect Detection v3 (5 classes) and MVTec AD pill (8 classes). Models: custom CNN, VGG16/19, ResNet18/50, Inception V3, EfficientNet-B0, MobileNetV3, "
  f"soft-voting ensembles, and a ResNet50 + Inception V3 hybrid. Every figure and number in this document was recomputed from the saved predictions by `ml/make_project_report.py`; "
  f"the detailed per-dataset reports are `report/REPORT.md` (aircraft) and `pill/report/REPORT.md` (pill).*\n")

# ---------------------------------------------------------------------------------------------------- 0
A("## 0. Results at a glance\n")
pre_a = [n for n in D.A_MODELS if n != "custom_cnn"]
pre_p = [n for n in D.P_MODELS if n != "custom_cnn"]
A("This work trains image classifiers for two inspection problems by **transfer learning**: networks pretrained on ImageNet are fine-tuned on the defect images, and a small "
  "custom CNN trained from scratch is the reference without transfer learning. Hyper-parameters were then tuned for the weakest models, and finally ResNet50 and Inception V3 were fused into "
  "hybrid models. Accuracy is always measured on data the model never trained or was selected on (aircraft: a held-out test split; pill: out-of-fold predictions of 5-fold cross-validation).\n")
A(T(["", "Aircraft (Dataset 1)", "Pill (Dataset 2)"], [
    ["Images / classes", f"{split['n_crops']:,} defect crops / 5 classes", f"{pins['n_images']} images / 8 classes"],
    ["Evaluation", "leak-free test split, 4,094 crops", "5-fold cross-validation, 434 out-of-fold predictions"],
    ["Always-predict-majority baseline", f"{pc(max(src['class_counts'].values()) / sum(src['class_counts'].values()), 1)}% (crack)", f"{pins['good_share_pct']}% (good)"],
    ["Best single pretrained model (test acc)", f"{best_a}: {pc(air[best_a]['m']['acc'])}%", f"{best_p}: {pc(pill[best_p]['m']['acc'], 1)}%"],
    ["Custom CNN from scratch, before -> after tuning", f"{pc(air['custom_cnn']['m']['acc'])}% -> {pc(air_after['custom_cnn'][1]['m']['acc'])}%",
     f"{pc(pill['custom_cnn']['m']['acc'], 1)}% -> {pc(pill_after['custom_cnn'][1]['m']['acc'], 1)}%"],
    ["Best soft-voting ensemble", f"{max(air_ens, key=lambda k: air_ens[k]['m']['acc'])}: {pc(max(r['m']['acc'] for r in air_ens.values()))}%", f"ensemble of 4: {pc(pill_ens['m']['acc'], 1)}%"],
    ["Hybrid ResNet50 + Inception V3, fine-tuned (adopted)", f"{pc(a_ft_b['m']['acc'])}%", f"{pc(p_ft_b['m']['acc'], 1)}%"],
    ["Hybrid, light (frozen backbones, adopted)", f"{pc(a_lt_b['m']['acc'])}%", f"{pc(p_lt_b['m']['acc'], 1)}%"],
    ["Target set for the project", "> 80%", "> 80%"]]))
A("")
# ---- final models: the tuned custom CNN replaces the original (under-fit) one; all other models keep their original settings
air_final = {**air, "custom_cnn": air_after["custom_cnn"][1]}
pill_final = {**pill, "custom_cnn": pill_after["custom_cnn"][1]}
pill_ens_final = D.ensemble_pill(pill_final, D.P_MODELS)          # soft vote of the four, with the tuned custom CNN
best_air_ens = max(air_ens, key=lambda k: air_ens[k]["m"]["acc"])
fin_rows = []
for n in sorted(D.A_MODELS, key=lambda n: -air_final[n]["m"]["acc"]):
    a, p = air_final[n], pill_final.get(n)
    lab = n + (" (tuned)" if n == "custom_cnn" else "")
    fin_rows.append([lab, pc(a["m"]["acc"]), D.fit_status(a["train"], a["val"]), pc(p["m"]["acc"], 1) if p else "-", D.fit_status(p["train"], p["val"]) if p else "-"])
fin_rows.append([f"soft-voting ensemble ({best_air_ens} / all 4 with tuned custom CNN)", pc(air_ens[best_air_ens]["m"]["acc"]), "-", pc(pill_ens_final["m"]["acc"], 1), "-"])
A(f"**Final models (adopted settings).** The custom CNN row is the *tuned* model ({air_after['custom_cnn'][0]} on aircraft, {pill_after['custom_cnn'][0]} on pills); all other models keep their "
  f"original settings. The original custom CNN was under-fit on both datasets (train accuracy {pc(air['custom_cnn']['train'], 0)}% and {pc(pill['custom_cnn']['train'], 0)}%); "
  f"the tuned one is not under-fit any more (its fit status is now "
  + (lambda fa, fp: f"{fa} on both datasets" if fa == fp else f"{fa} on aircraft and {fp} on pills")(
      D.fit_status(air_final['custom_cnn']['train'], air_final['custom_cnn']['val']), D.fit_status(pill_final['custom_cnn']['train'], pill_final['custom_cnn']['val']))
  + "): it shows a train-validation gap like the pretrained models. Every model is above the 80% target.\n")
D.check("final models: every single model above the 80% target on both datasets",
        float(all(r["m"]["acc"] > TARGET / 100 for r in list(air_final.values()) + list(pill_final.values()))), 1.0, 0)
D.check("final models: tuned custom CNN is not flagged under-fit on either dataset",
        float("under-fit" not in D.fit_status(air_final["custom_cnn"]["train"], air_final["custom_cnn"]["val"])
              and "under-fit" not in D.fit_status(pill_final["custom_cnn"]["train"], pill_final["custom_cnn"]["val"])), 1.0, 0)
A(T(["Model", "Aircraft test acc %", "Aircraft fit status", "Pill pooled test acc %", "Pill fit status"], fin_rows))
A("")
A("**Key findings**\n")
A(f"- **Pretrained networks fine-tuned by transfer learning are far more accurate than the small custom CNN trained from scratch.** The pretrained networks score "
  f"{pc(min(air[n]['m']['acc'] for n in pre_a))}-{pc(max(air[n]['m']['acc'] for n in pre_a))}% on aircraft and "
  f"{pc(min(pill[n]['m']['acc'] for n in pre_p), 1)}-{pc(max(pill[n]['m']['acc'] for n in pre_p), 1)}% on pills; the custom CNN scores "
  f"{pc(air['custom_cnn']['m']['acc'])}% and {pc(pill['custom_cnn']['m']['acc'], 1)}% with its original settings ({pc(air_after['custom_cnn'][1]['m']['acc'])}% and "
  f"{pc(pill_after['custom_cnn'][1]['m']['acc'], 1)}% after tuning, table above). (The custom CNN is also a different and much smaller network, 1.2 M against 4-24 M parameters, "
  "so the gap reflects 'pretrained and larger' together, not pretraining alone.)")
A(f"- **Hyper-parameter tuning helped the weak scratch-trained CNN a lot and the already-strong pretrained models hardly at all**: aircraft custom CNN "
  f"{100 * (air_after['custom_cnn'][1]['m']['acc'] - air['custom_cnn']['m']['acc']):+.2f} points, aircraft VGG16 {100 * (air_after['vgg16'][1]['m']['acc'] - air['vgg16']['m']['acc']):+.2f} (within noise); "
  f"pill custom CNN {100 * (pill_after['custom_cnn'][1]['m']['acc'] - pill['custom_cnn']['m']['acc']):+.1f} points, pill Inception V3 / VGG16 / ResNet50 unchanged (nothing tried raised validation accuracy by the 1-point rule).")
A(f"- **Hybrids:** fine-tuning both networks inside the hybrid gives {pc(a_ft_b['m']['acc'])}% (aircraft) and {pc(p_ft_b['m']['acc'], 1)}% (pill), never clearly better than the best single part "
  f"({pc(max(r50a['m']['acc'], inca['m']['acc']))}% and {pc(max(r50p['m']['acc'], incp['m']['acc']), 1)}%). On aircraft it is {rel('air', 'resnet50')} and {rel('air', 'inception_v3')}; "
  f"on pills it is {rel('pill', 'inception_v3')} but {rel('pill', 'resnet50')}. A cheap hybrid on frozen ImageNet features reaches only "
  f"{pc(a_lt_b['m']['acc'])}% and {pc(p_lt_b['m']['acc'], 1)}%.")
A(f"- **Honest limits:** the test set has a standard error of about {se_a:.1f} points on aircraft and {se_p:.1f} points on pills, each setting was trained once, and the pretrained models over-fit "
  f"(train accuracy 97-100% against 88-92% on validation). Differences of one point or less between models should not be read as real.\n")
A("**What the metrics mean** (all multi-class metrics are *macro* averages: computed per class, then averaged, so small classes count as much as big ones):\n")
A(T(["Metric", "Meaning"], [
    ["Accuracy (train / validation / test)", "share of images classified correctly; train = data the model learned from, validation = used to pick the best epoch and settings, test = never used for any choice"],
    ["Precision", "of the images the model called class X, the share that really are X (how many alarms are false alarms)"],
    ["Recall", "of the images that really are class X, the share the model found (how many defects are missed); recall of a class = the class-wise accuracy"],
    ["F1", "harmonic mean of precision and recall; low if either is low"],
    ["ROC curve and ROC-AUC", "ROC plots true-positive rate against false-positive rate as the decision threshold moves; AUC is the area under it (1.0 = perfect ranking, 0.5 = chance). Here one-vs-rest per class, then averaged"],
    ["Balanced accuracy", "average of the per-class recalls (= macro recall); not inflated by the large classes"],
    ["Class-wise accuracy / confusion matrix", "recall per class; the matrix shows which classes are confused with which"],
    ["Train-val gap and fit status", "train minus validation accuracy; over-fit if the gap is above 5 points, under-fit if train accuracy is below 90% (definitions used throughout)"]]))

# ---------------------------------------------------------------------------------------------------- 1
A("\n## 1. Dataset study\n")
A("### 1.1 Dataset 1 - aircraft surface defects\n")
A(f"**Source.** *{src['source']['name']}* (CC BY 4.0, exported {src['source']['export_date']}): {src['source']['images']:,} photographs with YOLOv8 bounding boxes around surface defects, "
  f"classes {', '.join(src['source']['classes'])}. Only this one dataset was available, so the study cannot say how the models transfer to other aircraft, cameras or lighting.\n")
A("**How the data were prepared.**\n")
A(f"1. *Cropping.* Every annotated bounding box was cut out as one image, giving **{split['n_crops']:,} defect crops** (median crop sizes range from {src['crop_pixels_median_wxh']['dent']} px for dents to "
  f"{src['crop_pixels_median_wxh']['other']} px for `other`).")
A(f"2. *Finding and removing leakage.* The export contains about {src['versions_per_source_photo_train_mean']:.1f} augmented versions of every source photo ({src['unique_source_photos']:,} unique photos), "
  f"and the original train / valid / test folders put versions of the *same photo* in different folders. Measured on crops: **{src['original_split_leakage']['valid']['pct']}% of the original validation "
  f"crops and {src['original_split_leakage']['test']['pct']}% of the original test crops come from photos that are also in the training set**, so a model scored on that split would be partly scored on images it has "
  f"effectively seen.")
A(f"3. *Leak-free re-split.* All crops were grouped by source-photo name and whole groups were assigned to train / validation / test (`ml/prepare_data.py`): "
  f"{sum(split['grouped_split']['train'].values()):,} / {sum(split['grouped_split']['val'].values()):,} / {sum(split['grouped_split']['test'].values()):,} crops with no photo shared between splits. "
  "Every number for the aircraft dataset in this report uses this split.")
A("4. *Resizing and caching.* Crops are resized to 160 x 160 px (128 x 128 for the custom CNN), stored once as an array cache, and normalised with the ImageNet mean and standard deviation when fed to a network.\n")
rows = []
for c in D.AIR_CLASSES:
    tot = src["class_counts"][c]
    rows.append([c, f"{tot:,}", f"{100 * tot / split['n_crops']:.1f}%", f"{split['grouped_split']['train'][c]:,}", f"{split['grouped_split']['val'][c]:,}", f"{split['grouped_split']['test'][c]:,}",
                 src["crop_pixels_median_wxh"][c], f"{100 * src['box_area_fraction_median'][c]:.1f}%"])
A(T(["Class", "Crops", "Share", "Train", "Validation", "Test", "Median crop (px)", "Median box area (% of photo)"], rows))
A(f"\nThe classes are heavily imbalanced (largest : smallest = {src['imbalance_ratio_max_to_min']:.0f} : 1; crack and dent are {src['majority_two_classes_pct']}% of all crops). "
  "Training therefore uses a class-weighted loss and label smoothing, and every table reports macro-averaged metrics next to accuracy so that the small classes are not hidden.\n")
A(fig("project_report_figures/air_dataset_class_distribution.png", "Figure 1. Aircraft: class distribution"))
A(fig("project_report_figures/air_dataset_samples.png", "Figure 2. Aircraft: sample crops of each class"))
A(fig("project_report_figures/air_dataset_leakage.png", "Figure 3. Aircraft: share of original validation/test crops whose source photo is also in the training set"))
A("**Preprocessing and augmentation techniques - aircraft**\n")
A(T(["Stage", "Technique", "Used in the reported models?"], [
    ["Source export (already applied by the dataset provider)", "auto-orient, resize to 640 x 640, adaptive histogram equalisation; plus the provider's own augmentation: " + ", ".join(src["source"]["roboflow_augmentation"][:5]).replace("\ufffd", " deg") + " (2 augmented versions per source photo)", "yes - part of the data; source of the leakage described above"],
    ["Crop preparation", "crop to the bounding box, resize to 160 x 160 (128 x 128 for the custom CNN), ImageNet mean/std normalisation", "yes, all models"],
    ["Optional image preprocessing (`ml/preprocessing.py`)", "CLAHE, global histogram equalisation, grayscale, unsharp sharpening, median filter", "implemented and shown in Figure 4, **not used** and their accuracy effect was **not measured**"],
    ["Training augmentation - `basic` (on the GPU)", "random horizontal flip, rotation by 0 / 90 / 180 / 270 degrees, brightness and contrast jitter up to 20%", "yes, every reported model"],
    ["Training augmentation - `strong`", "basic + rotation +/-20 degrees, scale +/-15%, shift +/-10%, noise, random erasing", "only in two VGG16 tuning trials"],
    ["Class imbalance", "class-weighted cross-entropy (weights ~ (1/frequency)^0.5), label smoothing 0.05, macro metrics", "yes, every model"]]))
A("")
A(fig("project_report_figures/air_preprocessing_techniques.png", "Figure 4. Aircraft: the preprocessing techniques that were implemented and examined"))
A(fig("project_report_figures/air_augmentation_examples.png", "Figure 5. Aircraft: examples of the training augmentation"))

A("\n### 1.2 Dataset 2 - pill defects\n")
A(f"**Source.** *{pins['source']['name']}* (the standard industrial-inspection benchmark; {pins['source']['license']}; Bergmann et al., CVPR 2019), {pins['source']['original_image_px']} px photographs. "
  f"Public pill-defect data are scarce and small; MVTec AD was chosen for its provenance, controlled imaging and seven well-defined defect types. It is normally used for *unsupervised anomaly detection* "
  f"(train on good pills only); here it is treated as **supervised 8-class classification**, so the results are not comparable with published anomaly-detection scores.\n")
A("**How the data were prepared.**\n")
A(f"1. *Pooling.* The original train (defect-free only) and test folders were pooled into **{pins['n_images']} images**: {pins['class_counts']['good']} good pills and seven defect types with only "
  f"{min(v for k, v in pins['class_counts'].items() if k != 'good')}-{max(v for k, v in pins['class_counts'].items() if k != 'good')} images each.")
A(f"2. *Auto-crop.* The pill (about {100 * pins['pill_box_frac_of_image']['median']:.0f}% of the frame) is located by Otsu thresholding on the dark background, cropped with a 3% margin, stretched to a square and "
  "resized to **224 x 224**; the same procedure is applied to every image. Pixels are normalised with the ImageNet mean/std.")
A(f"3. *5-fold stratified cross-validation* (seed {pins['folds']['seed']}). Fold k is the test set, fold k+1 the validation set (used to select the best epoch and the settings), the other three folds are the training set "
  "(about 260 / 87 / 87 images). Every image is predicted exactly once as test data; the pooled 434 out-of-fold predictions give the reported metrics.")
A(f"4. *Duplicate check.* No exact duplicates ({pins['exact_duplicate_groups']}) and no near-copies (nearest-neighbour RMSE at least {pins['nearest_neighbour_rmse']['min']}, median {pins['nearest_neighbour_rmse']['median']}); "
  "a few near-identical *good* pills may straddle train and test, which can slightly flatter the easiest class.\n")
fold_rng = {c: (min(pins["folds"]["per_fold"][f][c] for f in pins["folds"]["per_fold"]), max(pins["folds"]["per_fold"][f][c] for f in pins["folds"]["per_fold"])) for c in D.PILL_CLASSES}
A(T(["Class", "Images", "Share", "Images per test fold"], [[c, pins["class_counts"][c], f"{100 * pins['class_counts'][c] / pins['n_images']:.1f}%",
                                                           f"{fold_rng[c][0]}" if fold_rng[c][0] == fold_rng[c][1] else f"{fold_rng[c][0]}-{fold_rng[c][1]}"] for c in D.PILL_CLASSES]))
A(f"\nThe data are small and imbalanced (largest : smallest = {pins['imbalance_ratio_max_to_min']} : 1; {pins['good_share_pct']}% good). **Each defect class has only 1-6 images per test fold, so per-class results move by tens of points "
  "when a single image changes.** All images show the same tablet type from the same camera set-up.\n")
A(fig("project_report_figures/pill_dataset_class_distribution.png", "Figure 6. Pill: class distribution"))
A(fig("project_report_figures/pill_dataset_samples.png", "Figure 7. Pill: sample images of each class"))
A(fig("project_report_figures/pill_dataset_autocrop.png", "Figure 8. Pill: the automatic crop"))
A("**Preprocessing and augmentation techniques - pill**\n")
A(T(["Stage", "Technique", "Used in the reported models?"], [
    ["Crop preparation", "Otsu auto-crop of the pill, 3% margin, resize to 224 x 224, ImageNet mean/std normalisation", "yes, all models"],
    ["Optional image preprocessing", "grayscale, histogram equalisation, CLAHE, unsharp mask, median blur, Gaussian blur, Canny edges", "shown in Figure 9, **not used** and not evaluated"],
    ["Training augmentation - `basic` (on the GPU)", "random horizontal flip, rotation by 0 / 90 / 180 / 270 degrees, brightness and contrast jitter up to 20%", "yes, the 20 original runs and most tuning trials"],
    ["Training augmentation - other levels tried while tuning", "`strong` (Inception V3), none, `mild` (small shift/rotation, no flips), `photo` (brightness/contrast only) - custom CNN", "tuning trials only; **no augmentation** is part of the adopted custom-CNN setting"],
    ["Mixup", "blends two training images and their labels (Beta 0.4)", "tuning trial on Inception V3, VGG16, ResNet50 - did not help"],
    ["Class imbalance", "class-weighted cross-entropy (weights ~ (1/frequency)^0.5), label smoothing 0.05, macro metrics", "yes, every model"]]))
A("")
A(fig("project_report_figures/pill_preprocessing_techniques.png", "Figure 9. Pill: the preprocessing techniques that were examined"))
A(fig("project_report_figures/pill_augmentation_examples.png", "Figure 10. Pill: examples of the training augmentation"))

A("\n### 1.3 Training recipe shared by all models\n")
A("Every pretrained network is initialised with ImageNet weights and fine-tuned end to end (transfer learning) with the AdamW optimiser, a one-cycle learning-rate schedule (15% warm-up, then cosine decay), "
  "a lower learning rate for the pretrained backbone than for the new classification head, dropout 0.4, weight decay 1e-4, label smoothing 0.05, a class-weighted loss and mixed precision. "
  "The custom CNN (four blocks of Conv-BatchNorm-ReLU x2 + max-pool, 1.2 M parameters) is trained from scratch. For every run the epoch with the best **validation** accuracy is kept and evaluated once on the test data.\n")
rows = []
for n in D.A_MODELS:
    mm = air[n]["meta"]
    rows.append([n, "ImageNet" if mm["pretrained"] and n != "custom_cnn" else "scratch", f"{mm['size']}x{mm['size']}", mm["epochs_max"], mm["batch_size"], f"{mm['lr']:g}", f"x{mm['bb_mult']:g}", f"{air[n]['params']:.1f}"])
A("*Aircraft settings:*\n")
A(T(["Model", "Weights", "Input (px)", "Epochs", "Batch", "Head learning rate", "Backbone LR multiplier", "Params (M)"], rows))
rows = []
for n in D.P_MODELS:
    mm = pill[n]["meta"]
    rows.append([n, "ImageNet" if mm["pretrained"] and n != "custom_cnn" else "scratch", f"{mm['size']}x{mm['size']}", mm["epochs_max"], mm["batch_size"], f"{mm['lr']:g}", f"x{mm['bb_mult']:g}", f"{pill[n]['params']:.1f}"])
A("\n*Pill settings (each model trained 5 times, once per fold):*\n")
A(T(["Model", "Weights", "Input (px)", "Epochs", "Batch", "Head learning rate", "Backbone LR multiplier", "Params (M)"], rows))

# ---------------------------------------------------------------------------------------------------- 2
A("\n## 2. Dataset 1 - aircraft defects: results\n")
A("### 2.1 Models trained and their evaluation\n")
A("Eight single models were trained (seven pretrained, one from scratch). The soft-voting ensembles average the class probabilities of the best-on-validation models "
  "(top 2, 3 and 5 by validation accuracy). Rows are sorted by test accuracy.\n")
items = sorted([(n, air[n]) for n in D.A_MODELS] + list(air_ens.items()), key=lambda kv: -kv[1]["m"]["acc"])
A("**Table 2.1 - accuracy on train, validation and test data**\n")
A(air_acc_table(items))
A("\n**Table 2.2 - precision, recall, F1, ROC-AUC and balanced accuracy on the test set (macro averages)**\n")
A(metric_table(items))
A("")
A(fig(F["a_dots"], "Figure 11. Aircraft: test accuracy of every model"))
A(f"**ROC curves.** All pretrained models rank the classes almost perfectly (macro AUC {min(air[n]['m']['auc'] for n in pre_a):.3f}-{max(air[n]['m']['auc'] for n in pre_a):.3f}); the custom CNN is clearly lower "
  f"({air['custom_cnn']['m']['auc']:.3f}). Because the curves of the pretrained models lie on top of each other, the right panel zooms into the top-left corner.\n")
A(fig(F["a_roc"], "Figure 12. Aircraft: ROC curves of the 8 single models"))
A(f"### 2.2 Class-wise results\n")
A("**Table 2.3 - class-wise accuracy (recall) on the test set, %**\n")
A(classwise_table(items, D.AIR_CLASSES))
A(f"\n`other` has only {int(air[best_a]['m']['support'][4])} test crops and `corrosion` {int(air[best_a]['m']['support'][3])}, so one crop is worth {100 / air[best_a]['m']['support'][4]:.0f} and "
  f"{100 / air[best_a]['m']['support'][3]:.1f} points of their class accuracy. Per-class precision, recall, F1 and AUC for the highest-accuracy single model ({best_a}):\n")
A("**Table 2.4 - per-class metrics, " + best_a + "**\n")
A(best_class_table(air[best_a], D.AIR_CLASSES))
A("")
A(fig(F["a_roc_cls"], f"Figure 13. Aircraft: per-class ROC curves, {best_a}"))
A(fig(F["a_cm"], f"Figure 14. Aircraft: confusion matrix, {best_a} (counts and share of each true class)"))

A("### 2.3 Hyper-parameter tuning: all trials\n")
A("Tuning was run for the weakest model, the custom CNN, and for VGG16 (the lowest-scoring pretrained one); the other six were not tuned. **Design:** one setting changed at a time (stage 1) against a control; "
  "the changes that raised **validation** accuracy were then combined (stage 2). The winner is the run with the highest validation accuracy, with the original setting as a candidate; test accuracy was only read off afterwards. "
  "Each configuration was trained once.\n")
rows = []
for m in ("custom_cnn", "vgg16"):
    b = air[m]
    rows.append([m, "original", "original setting", settings_air(b["meta"]), pc(b["val"]), pc(b["m"]["acc"]), f"{b['m']['f1']:.3f}", "-", "-"])
    for n, (mm, st, desc) in AIR_TUNE.items():
        if mm == m and n in air_tune:
            r = air_tune[n]
            rows.append([m, st, desc + (" **(adopted)**" if air_after[m][0] == n else ""), settings_air(r["meta"]), pc(r["val"]), pc(r["m"]["acc"]), f"{r['m']['f1']:.3f}",
                         f"{100 * (r['val'] - b['val']):+.2f}", f"{100 * (r['m']['acc'] - b['m']['acc']):+.2f}"])
A("**Table 2.5 - every tuning trial (changes are relative to the original setting)**\n")
A(T(["Model", "Stage", "Change", "Full settings", "Val %", "Test %", "Macro-F1", "Val change (pts)", "Test change (pts)"], rows))
A("\n### 2.4 Accuracy before and after tuning\n")
rows = []
for n in D.A_MODELS:
    b = air[n]
    if n in air_after:
        nm, a = air_after[n]
        rows.append([n, pc(b["val"]), f"**{pc(b['m']['acc'])}**", f"{b['m']['f1']:.3f}", pc(a["val"]), f"**{pc(a['m']['acc'])}**", f"{a['m']['f1']:.3f}", f"**{100 * (a['m']['acc'] - b['m']['acc']):+.2f}**",
                     AIR_TUNE[nm][2]])
    else:
        rows.append([n, pc(b["val"]), pc(b["m"]["acc"]), f"{b['m']['f1']:.3f}", "-", "-", "-", "-", "not tuned"])
A("**Table 2.6 - comparison before and after hyper-parameter tuning**\n")
A(T(["Model", "Before: val %", "Before: test %", "Before: F1", "After: val %", "After: test %", "After: F1", "Test change (pts)", "Adopted change"], rows))
A("")
A(fig(F["a_ba"], "Figure 15. Aircraft: test accuracy before (blue) and after (orange) tuning"))
cu = air_after["custom_cnn"][1]
A("### 2.5 What caused the increase in accuracy (aircraft)\n")
A(f"- **Custom CNN, +{100 * (cu['m']['acc'] - c0['m']['acc']):.2f} points ({pc(c0['m']['acc'])}% -> {pc(cu['m']['acc'])}%).** The original custom CNN under-fits: its training accuracy is only "
  f"{pc(c0['train'], 1)}%, against 98-100% for the pretrained networks. Two changes, both of which let it fit the data better, produced the gain: **training for 30 instead of 20 epochs** "
  f"(+{100 * (c1['m']['acc'] - c0['m']['acc']):.2f} points test, +{100 * (c1['val'] - c0['val']):.2f} validation) and then **lowering dropout from 0.4 to 0.2** "
  f"(+{100 * (c2['m']['acc'] - c1['m']['acc']):.2f} further points test, +{100 * (c2['val'] - c1['val']):.2f} validation). A smaller batch (32) added "
  f"{100 * (air_tune['tune_custom_cnn_e30_bs32']['m']['acc'] - c1['m']['acc']):+.2f} points on its own but the combination with dropout 0.2 "
  f"({pc(air_tune['tune2_custom_cnn_e30_drop0.2_bs32']['m']['acc'])}%) was not better than dropout 0.2 alone; a higher learning rate (0.004) was "
  f"{100 * (air_tune['tune_custom_cnn_e30_lr4e-3']['m']['acc'] - c1['m']['acc']):+.2f} points *worse* than the control.")
vg0, vg1 = air["vgg16"], air_after["vgg16"][1]
probe = D.load_air("probe_resnet18")                                     # an identical repeat run of ResNet18: a direct measure of run-to-run noise
A(f"- **VGG16, {100 * (vg1['m']['acc'] - vg0['m']['acc']):+.2f} points ({pc(vg0['m']['acc'])}% -> {pc(vg1['m']['acc'])}%).** Raising the backbone learning-rate multiplier from 0.05 to 0.15 was the best trial, "
  f"but the change is smaller than the test set's standard error ({se_a:.2f} points) and than the {100 * abs(probe['m']['acc'] - air['resnet18']['m']['acc']):.2f}-point difference between two identical runs of ResNet18 (a repeat probe run), "
  "so it should be read as *no measurable change*. VGG16 already fits its training data to 98%, so its limit is the data, not the settings; weight decay and strong augmentation did not help either.")
A(f"- **What did raise accuracy beyond tuning:** averaging the models (ensemble of the best 5: {pc(max(r['m']['acc'] for r in air_ens.values()))}% vs {pc(air[best_a]['m']['acc'])}% for the best single model, "
  "+1.3 points) - at the cost of running all five networks.")
A("- **What the experiments do not show:** the effect of preprocessing and of augmentation on aircraft accuracy was not measured (the planned study was not run), so no part of the accuracy can be credited to them.\n")
A(fig(F["a_lad"], "Figure 16. Aircraft custom CNN: validation and test accuracy as the changes were adopted"))
A("### 2.6 Summary - aircraft\n")
A(f"All {len(D.A_MODELS)} single models clear the 80% target on a leak-free test set: the seven pretrained models score {pc(min(air[n]['m']['acc'] for n in pre_a))}-{pc(max(air[n]['m']['acc'] for n in pre_a))}% "
  f"(a spread of {100 * (max(air[n]['m']['acc'] for n in pre_a) - min(air[n]['m']['acc'] for n in pre_a)):.1f} points, close to the noise level) and the scratch-trained CNN {pc(air['custom_cnn']['m']['acc'])}%. "
  f"Tuning lifted the custom CNN to {pc(cu['m']['acc'])}% by training it longer with less dropout and left VGG16 unchanged. Ensembling the best five models gives "
  f"{pc(max(r['m']['acc'] for r in air_ens.values()))}%. The weak spots are the tiny classes (`other`, `corrosion`, `scratch`); the pretrained models over-fit (train ~99% vs validation ~91-92%), "
  "which more data - the missing Datasets 2 and 3 - rather than more tuning would address.\n")

# ---------------------------------------------------------------------------------------------------- 3
A("\n## 3. Dataset 2 - pill defects: results\n")
A("### 3.1 Models trained and their evaluation\n")
A("Four models were trained, each five times (once per cross-validation fold): the custom CNN from scratch and VGG16, Inception V3 and ResNet50 by transfer learning. "
  "The soft-voting ensemble averages all four. All metrics are computed on the **pooled 434 out-of-fold predictions**; the 'per fold' column shows how much the five folds differ.\n")
items = sorted([(n, pill[n]) for n in D.P_MODELS] + [("ensemble_all4", pill_ens)], key=lambda kv: -kv[1]["m"]["acc"])
A("**Table 3.1 - accuracy on train, validation and test data**\n")
A(pill_acc_table(items))
A("\n**Table 3.2 - precision, recall, F1, ROC-AUC and balanced accuracy (pooled test, macro averages) and the quality-control view**\n")
A(metric_table(items, qc=True))
A(f"\n*Quality-control view:* 'defective pills caught' is the share of defective pills not labelled `good`; 'good pills wrongly rejected' is the share of good pills labelled as some defect. "
  f"The always-`good` baseline scores {pins['good_share_pct']}% accuracy, so the custom CNN's {pc(pill['custom_cnn']['m']['acc'], 1)}% is barely above doing nothing.\n")
A(fig(F["p_dots"], "Figure 17. Pill: pooled test accuracy of every model"))
A(f"**ROC curves.** The pretrained models reach macro AUC {min(pill[n]['m']['auc'] for n in pre_p):.3f}-{max(pill[n]['m']['auc'] for n in pre_p):.3f}; the original custom CNN is at "
  f"{pill['custom_cnn']['m']['auc']:.3f}, not far above chance (0.5).\n")
A(fig(F["p_roc"], "Figure 18. Pill: ROC curves (pooled out-of-fold predictions)"))
A("### 3.2 Class-wise results\n")
A("**Table 3.3 - class-wise accuracy (recall) on the pooled test predictions, %**\n")
A(classwise_table(items, D.PILL_CLASSES))
A(f"\nEach defect class has only {int(min(pill[best_p]['m']['support'][1:]))}-{int(max(pill[best_p]['m']['support'][1:]))} images in total, so these percentages rest on a handful of pills. "
  f"Per-class precision, recall, F1 and AUC for the highest-accuracy model ({best_p}):\n")
A("**Table 3.4 - per-class metrics, " + best_p + "**\n")
A(best_class_table(pill[best_p], D.PILL_CLASSES))
A("")
A(fig(F["p_roc_cls"], f"Figure 19. Pill: per-class ROC curves, {best_p}"))
A(fig(F["p_cm"], f"Figure 20. Pill: confusion matrix, {best_p} (pooled out-of-fold)"))

A("### 3.3 Hyper-parameter tuning: all trials\n")
A("Tuning was run in full for the two lowest-scoring models, the custom CNN and Inception V3 (stage 1: one change at a time on all 5 folds; stage 2: combine the changes that helped; stage 3 and 4: further rounds for the "
  "custom CNN, which stayed weak). VGG16 and ResNet50 got a single extra run (mixup). **Selection rule, fixed in advance:** the best run of each stage replaces the current best only if its mean *validation* "
  "accuracy is at least **1 point** higher; test accuracy is read off afterwards. Every row below is a full 5-fold run.\n")
rows = []
order = {t: i for i, t in enumerate(PILL_TAGS)}
for m in D.P_MODELS:
    b = pill[m]
    rows.append([m, "-", "untuned setting" + (" **(adopted)**" if pill_after[m][0] == "untuned" else ""), pc(b["train"], 1), pc(b["val"], 1), pc(b["m"]["acc"], 1), f"{b['m']['f1']:.3f}",
                 pc(b["defect_caught"], 1), f"{100 * (b['train'] - b['val']):+.1f}", D.fit_status(b["train"], b["val"]), "-", "-"])
    for t in sorted([t for (mm, t) in pill_tune if mm == m], key=lambda t: (PILL_TAGS[t][0], order[t])):
        r = pill_tune[(m, t)]
        rows.append([m, PILL_TAGS[t][0], PILL_TAGS[t][1] + (" **(adopted)**" if pill_after[m][0] == t else ""), pc(r["train"], 1), pc(r["val"], 1), pc(r["m"]["acc"], 1), f"{r['m']['f1']:.3f}",
                     pc(r["defect_caught"], 1), f"{100 * (r['train'] - r['val']):+.1f}", D.fit_status(r["train"], r["val"]), f"{100 * (r['val'] - b['val']):+.2f}", f"{100 * (r['m']['acc'] - b['m']['acc']):+.2f}"])
A("**Table 3.5 - every tuning trial (changes relative to the untuned setting; val and test changes in points)**\n")
A(T(["Model", "Stage", "Setting", "Train %", "Val %", "Pooled test %", "Macro-F1", "Defective caught %", "Train-val gap", "Fit status", "Val change", "Test change"], rows))
A("\n### 3.4 Accuracy before and after tuning\n")
rows = []
for n in D.P_MODELS:
    b = pill[n]
    nm, a = pill_after[n]
    if nm != "untuned":
        rows.append([n, pc(b["val"], 1), f"**{pc(b['m']['acc'], 1)}**", f"{b['m']['f1']:.3f}", pc(b["defect_caught"], 1), pc(a["val"], 1), f"**{pc(a['m']['acc'], 1)}**", f"{a['m']['f1']:.3f}",
                     pc(a["defect_caught"], 1), f"**{100 * (a['m']['acc'] - b['m']['acc']):+.1f}**", PILL_TAGS[nm][1]])
    else:
        tried = [pill_tune[(n, t)] for (mm, t) in pill_tune if mm == n]
        best_try = max(tried, key=lambda r: r["val"])
        rows.append([n, pc(b["val"], 1), pc(b["m"]["acc"], 1), f"{b['m']['f1']:.3f}", pc(b["defect_caught"], 1), "unchanged", "unchanged", "unchanged", "unchanged", "0.0",
                     f"none cleared the 1-point rule ({len(tried)} trial{'s' if len(tried) != 1 else ''}; best validation gain {100 * (best_try['val'] - b['val']):+.2f})"])
A("**Table 3.6 - comparison before and after hyper-parameter tuning**\n")
A(T(["Model", "Before: val %", "Before: pooled test %", "Before: F1", "Before: defective caught %", "After: val %", "After: pooled test %", "After: F1", "After: defective caught %", "Test change (pts)", "Adopted change"], rows))
A("")
A(fig(F["p_ba"], "Figure 21. Pill: pooled test accuracy before (blue) and after (orange) tuning"))
pu = pill_after["custom_cnn"][1]
tt = lambda t: pill_tune[("custom_cnn", t)]
A("### 3.5 What caused the increase in accuracy (pill)\n")
A(f"- **Custom CNN, {100 * (pu['m']['acc'] - pc0['m']['acc']):+.1f} points ({pc(pc0['m']['acc'], 1)}% -> {pc(pu['m']['acc'], 1)}%; macro-F1 {pc0['m']['f1']:.2f} -> {pu['m']['f1']:.2f}; defective pills caught "
  f"{pc(pc0['defect_caught'], 0)}% -> {pc(pu['defect_caught'], 0)}%).** The untuned network under-fits (train {pc(pc0['train'], 1)}%) and answers `good` for almost everything. The gain came in four steps: "
  f"(1) **removing augmentation** (+{100 * (tt('aug-none')['m']['acc'] - pc0['m']['acc']):.1f} points, by far the biggest single step); (2) **training 120 instead of 60 epochs** "
  f"(+{100 * (tt('aug-none_ep120')['m']['acc'] - tt('aug-none')['m']['acc']):.1f}); (3) **200 epochs** (+{100 * (tt('s3-ep200')['m']['acc'] - tt('aug-none_ep120')['m']['acc']):.1f}); "
  f"(4) **adding max-pooling next to the average pooling** (+{100 * (tt('s4-gmp_ep200')['m']['acc'] - tt('s3-ep200')['m']['acc']):.1f}, validation +{100 * (tt('s4-gmp_ep200')['val'] - tt('s3-ep200')['val']):.1f}, "
  "which helps small local defects survive the pooling).")
A(f"- **Why removing augmentation helped is not established.** Putting augmentation back in *any* form (small shifts without flips: {pc(tt('s3-mild')['m']['acc'], 1)}%; brightness/contrast jitter only: "
  f"{pc(tt('s3-photo')['m']['acc'], 1)}%) returned the model to the untuned level (~{pc(pc0['m']['acc'], 0)}%), so the first explanation - that flips and 90-degree turns scramble the printed imprint - is not supported. "
  "An untested possibility is that the defects are subtle intensity or colour differences that any jitter hides from such a small network.")
A(f"- **What did not help the custom CNN:** a smaller batch, full class weights, lower dropout and higher learning rates, each tried on the untuned setting, were within about 1 point of it or worse; "
  f"extra weight decay, tried later on top of the no-augmentation setting, changed validation accuracy by only {100 * (tt('s3-wd1e-2')['val'] - tt('aug-none_ep120')['val']):+.2f} points.")
A(f"- **Inception V3, VGG16, ResNet50: no change.** Six different changes for Inception V3 (strong augmentation, weight decay, backbone learning rate, class weights, dropout, label smoothing) and mixup for all three were each "
  "within about one validation point of the original or worse. The only settings that narrowed the train-validation gap did so at the cost of accuracy or by well under a point. These networks are limited by the "
  "260 training images per fold, not by their settings.")
A("- **What did raise accuracy beyond tuning:** the soft-voting ensemble of the four models reaches "
  f"{pc(pill_ens['m']['acc'], 1)}% (vs {pc(pill[best_p]['m']['acc'], 1)}% for the best single model; the gain is {round((pill_ens['m']['acc'] - pill[best_p]['m']['acc']) * 434)} images, inside the noise).\n")
A(fig(F["p_lad"], "Figure 22. Pill custom CNN: validation and (pooled) test accuracy as the changes were adopted"))
A("### 3.6 Summary - pill\n")
A(f"The three pretrained networks clear the 80% target ({pc(min(pill[n]['m']['acc'] for n in pre_p), 1)}-{pc(max(pill[n]['m']['acc'] for n in pre_p), 1)}%) but are statistically indistinguishable from each other "
  f"(standard error {se_p:.1f} points; no pairwise test significant). The scratch-trained custom CNN started at {pc(pc0['m']['acc'], 1)}% and, after four rounds of tuning, reached {pc(pu['m']['acc'], 1)}%, "
  "still below the pretrained models. The hard classes for every model are contamination, combined, crack and scratch; the pretrained models over-fit; and with at most "
  "26 images per defect class no pill model should be trusted as the only check on a real line.\n")

# ---------------------------------------------------------------------------------------------------- 4
A("\n## 4. Hybrid models (both datasets)\n")
A("A **hybrid model** runs two different networks side by side on the same image, concatenates their pooled features and classifies them with one shared head. The hybrid built here fuses "
  "**ResNet50 and Inception V3** (the two strongest, fastest-to-train pretrained models), both starting from ImageNet weights (transfer learning). Two variants were built for each dataset:\n")
A("- **Fine-tuned hybrid:** both networks and the head are trained end to end, with the same recipe as the single models and a cooling safeguard that pauses training whenever the GPU passes 74 C.")
A("- **Light hybrid:** both networks are *frozen* (pure feature extraction). Their features are computed once, and only the shared head is trained on them - minutes of work instead of hours and almost no load on the laptop, but no augmentation is possible.\n")
A("Tuning followed the same rule as the single models (fixed in advance): one change at a time against the original settings; a change counts only if its (mean) validation accuracy is at least 1 point ahead; "
  "a combination run only if two or more changes qualify. Fine-tuned trials: backbone learning-rate multiplier 0.2 (the hybrid's default of 0.1 differs from the 0.2 used by the single models) and strong "
  "augmentation. Light trials: learning rate x3, dropout 0.2, weight decay 0.01, twice the epochs.\n")


def hyb_rows(parts, ft, light, ft_best, light_best, pill_mode):
    rows = []
    fmt = (lambda x: pc(x, 1)) if pill_mode else pc

    def add(label, setting, r, adopted=False):
        m = r["m"]
        row = [label + (" **(adopted)**" if adopted else ""), setting, fmt(r["train"]), fmt(r["val"]), f"**{fmt(m['acc'])}**", f"{m['prec']:.3f}", f"{m['rec']:.3f}", f"{m['f1']:.3f}", f"{m['auc']:.3f}",
               f"{100 * (r['train'] - r['val']):+.1f}", D.fit_status(r["train"], r["val"])]
        if pill_mode:
            row.insert(10, pc(r["defect_caught"], 1))
        rows.append(row)
    for n, r in parts:
        add(f"{n} (single model)", "all layers trained", r)
    for t, r in ft.items():
        mm = r["meta"]
        add(f"hybrid, fine-tuned: {t}", f"both backbones trained; backbone x{mm['bb_mult']:g}, aug {mm['aug']}, {mm['epochs_max']} ep", r, t == ft_best)
    for t, r in light.items():
        mm = r["meta"]
        add(f"hybrid, light: {t}", f"backbones frozen; lr {mm['lr']:g}, dropout {mm['dropout']:g}, wd {mm['wd']:g}, {mm['epochs_max']} ep", r, t == light_best)
    return rows


hdr = ["Model", "Setting", "Train %", "Val %", "Test %", "Precision", "Recall", "F1", "ROC-AUC", "Train-val gap", "Fit status"]
A("### 4.1 Aircraft hybrids\n")
A("**Table 4.1 - hybrids and their two parts on the aircraft test set (all trials)**\n")
A(T(hdr, hyb_rows([("resnet50", r50a), ("inception_v3", inca)], a_ft, a_light, a_ft_best, a_light_best, False)))
A("")
A(fig(F["ha_dots"], "Figure 23. Aircraft: hybrids vs their two parts"))
A(fig(F["ha_roc"], "Figure 24. Aircraft: ROC curves of the hybrids and their parts"))
A(fig(F["ha_cm"], "Figure 25. Aircraft: confusion matrix of the fine-tuned hybrid"))
A("**Table 4.2 - class-wise accuracy (recall, %) on the aircraft test set**\n")
A(classwise_table([("resnet50", r50a), ("inception_v3", inca), ("hybrid, fine-tuned", a_ft_b), ("hybrid, light", a_lt_b)], D.AIR_CLASSES))
A("\n### 4.2 Pill hybrids\n")
A("**Table 4.3 - hybrids and their two parts on the pill data (pooled out-of-fold, all trials)**\n")
hdr_p = hdr[:10] + ["Defective caught %"] + hdr[10:]
A(T(hdr_p, hyb_rows([("resnet50", r50p), ("inception_v3", incp)], p_ft, p_light, p_ft_best, p_light_best, True)))
A("")
A(fig(F["hp_dots"], "Figure 26. Pill: hybrids vs their two parts"))
A(fig(F["hp_roc"], "Figure 27. Pill: ROC curves of the hybrids and their parts"))
A(fig(F["hp_cm"], "Figure 28. Pill: confusion matrix of the fine-tuned hybrid"))
A("**Table 4.4 - class-wise accuracy (recall, %) on the pooled pill predictions**\n")
A(classwise_table([("resnet50", r50p), ("inception_v3", incp), ("hybrid, fine-tuned", p_ft_b), ("hybrid, light", p_lt_b)], D.PILL_CLASSES))
A("\n### 4.3 Accuracy before and after tuning (hybrids)\n")


def ba_row(label, dsname, base, best_t, best_r, setting_text, pill_mode):
    f = (lambda x: pc(x, 1)) if pill_mode else pc
    if best_t == base[0]:
        return [label, dsname, f(base[1]["val"]), f"**{f(base[1]['m']['acc'])}**", f"{base[1]['m']['f1']:.3f}", "unchanged", "unchanged", "unchanged", "0.0", setting_text]
    return [label, dsname, f(base[1]["val"]), f"**{f(base[1]['m']['acc'])}**", f"{base[1]['m']['f1']:.3f}", f(best_r["val"]), f"**{f(best_r['m']['acc'])}**", f"{best_r['m']['f1']:.3f}",
            f"**{100 * (best_r['m']['acc'] - base[1]['m']['acc']):+.1f}**", setting_text]


txt_a_ft = f"none cleared the 1-point rule (best trial {max(FT_TAGS_A[1:], key=lambda t: a_ft[t]['val'])}: {100 * (max(a_ft[t]['val'] for t in FT_TAGS_A[1:]) - a_ft['base']['val']):+.2f} validation points)"
txt_p_ft = "backbone learning-rate multiplier 0.2 (+1.6 validation points; strong augmentation +0.2 was not adopted)" if p_ft_best == "bb0.2" else "none"
txt_lt = lambda L: f"none cleared the 1-point rule (best trial: {100 * (max(L[t]['val'] for t in LIGHT_TAGS[1:]) - L['base']['val']):+.2f} validation points)"
A("**Table 4.5 - comparison before and after hyper-parameter tuning**\n")
A(T(["Hybrid", "Dataset", "Before: val %", "Before: test %", "Before: F1", "After: val %", "After: test %", "After: F1", "Test change (pts)", "Adopted change"],
    [ba_row("fine-tuned", "aircraft", ("base", a_ft["base"]), a_ft_best, a_ft_b, txt_a_ft, False),
     ba_row("light (frozen)", "aircraft", ("base", a_light["base"]), a_light_best, a_lt_b, txt_lt(a_light), False),
     ba_row("fine-tuned", "pill (pooled)", ("base", p_ft["base"]), p_ft_best, p_ft_b, txt_p_ft, True),
     ba_row("light (frozen)", "pill (pooled)", ("base", p_light["base"]), p_light_best, p_lt_b, txt_lt(p_light), True)]))
A("")
A(fig(F["h_ba"], "Figure 29. Hybrids: test accuracy before (blue) and after (orange) tuning"))
A("### 4.4 What caused the changes in accuracy (hybrids)\n")
A(f"- **Fine-tuning the backbones inside the hybrid is the large effect.** Training both networks end to end instead of freezing them raised accuracy from {pc(a_light['base']['m']['acc'])}% to "
  f"{pc(a_ft['base']['m']['acc'])}% on aircraft (+{100 * (a_ft['base']['m']['acc'] - a_light['base']['m']['acc']):.1f} points) and from {pc(p_light['base']['m']['acc'], 1)}% to {pc(p_ft['base']['m']['acc'], 1)}% on pills "
  f"(+{100 * (p_ft['base']['m']['acc'] - p_light['base']['m']['acc']):.1f} points; defective pills caught {pc(p_light['base']['defect_caught'], 0)}% -> {pc(p_ft['base']['defect_caught'], 0)}%). Frozen ImageNet features, pooled over the whole "
  "image, do not carry the small local marks that separate defect classes, especially on the pill data, and a frozen design cannot use augmentation.")
A(f"- **Tuning the fine-tuned hybrid:** on pills, raising the backbone learning-rate multiplier to the 0.2 used by the single models added "
  f"{100 * (p_ft_b['m']['acc'] - p_ft['base']['m']['acc']):+.1f} points pooled test ({pc(p_ft['base']['m']['acc'], 1)}% -> {pc(p_ft_b['m']['acc'], 1)}%, validation {100 * (p_ft['bb0.2']['val'] - p_ft['base']['val']):+.1f}); "
  "this passed the 1-point validation rule but is inside the noise of the test data. On aircraft no change passed the rule: strong augmentation scored the highest test accuracy "
  f"({pc(a_ft['aug-strong']['m']['acc'])}%) but led on validation by only {100 * (a_ft['aug-strong']['val'] - a_ft['base']['val']):+.2f} points, so under the rule fixed in advance it was not adopted.")
A(f"- **Tuning the light hybrid changed nothing** on either dataset (best trial {100 * (max(a_light[t]['val'] for t in LIGHT_TAGS[1:]) - a_light['base']['val']):+.2f} and "
  f"{100 * (max(p_light[t]['val'] for t in LIGHT_TAGS[1:]) - p_light['base']['val']):+.2f} validation points): its head is already fitted as well as frozen features allow.")
A(f"- **Hybrid vs its parts.** The fine-tuned hybrid is {100 * (a_ft_b['m']['acc'] - max(r50a['m']['acc'], inca['m']['acc'])):+.1f} points from the better aircraft part and "
  f"{100 * (p_ft_b['m']['acc'] - max(r50p['m']['acc'], incp['m']['acc'])):+.1f} points from the better pill part. Paired exact McNemar tests on the same images - aircraft: {mc_txt('air')}; "
  f"pill: {mc_txt('pill')}. " + ("At least one of these differences is significant at the 5% level, so the hybrid is not simply 'as good as' that part. " if mc_any("air") or mc_any("pill") else
                                  "None is significant at the 5% level, so the hybrids are about as good as their parts, not demonstrably better or worse. ")
  + "The hybrid was not needed to reach the 80% target (single models already do) - it was built to cover the hybrid item of the brief.\n")
A(fig(F["ha_lad"], "Figure 30. Aircraft hybrid: accuracy of the two variants"))
A(fig(F["hp_lad"], "Figure 31. Pill hybrid: accuracy as fine-tuning and then the backbone-learning-rate change were adopted"))
A("### 4.5 Summary - hybrids\n")
A(f"The fine-tuned ResNet50 + Inception V3 hybrid reaches {pc(a_ft_b['m']['acc'])}% on aircraft (ROC-AUC {a_ft_b['m']['auc']:.3f}, macro-F1 {a_ft_b['m']['f1']:.3f}) and {pc(p_ft_b['m']['acc'], 1)}% on pills "
  f"(ROC-AUC {p_ft_b['m']['auc']:.3f}, macro-F1 {p_ft_b['m']['f1']:.3f}, defective pills caught {pc(p_ft_b['defect_caught'], 1)}%) - above the 80% target and still over-fit. Against its parts, on aircraft it is {rel('air', 'resnet50')} and {rel('air', 'inception_v3')}; "
  f"on pills it is {rel('pill', 'inception_v3')} but {rel('pill', 'resnet50')}. "
  f"The light hybrid is a cheap alternative ({pc(a_lt_b['m']['acc'])}% aircraft, {pc(p_lt_b['m']['acc'], 1)}% pill) that is acceptable on aircraft but not on pills. Both weights are in `saved_models/` and `pill/saved_models/`.\n")

# ---------------------------------------------------------------------------------------------------- 5
A("\n## 5. Overall summary\n")
A("### 5.1 What we did, in order\n")
A(f"1. **Studied the datasets.** Aircraft: cropped {split['n_crops']:,} defect crops, discovered that {src['original_split_leakage']['test']['pct']}% of the original test crops share a source photo with the training set, "
  "and rebuilt a leak-free split. Pill: found MVTec AD, pooled and auto-cropped 434 images and set up 5-fold stratified cross-validation.")
A("2. **Trained the single models:** 8 on aircraft and 4 on pills with one common recipe - 7 and 3 of them by transfer learning from ImageNet, the custom CNN from scratch as the reference - plus soft-voting ensembles.")
A("3. **Evaluated them** with accuracy (train / validation / test), macro precision, recall, F1, ROC-AUC, balanced accuracy, class-wise accuracy, confusion matrices and ROC curves.")
A("4. **Diagnosed over- and under-fitting** (train-validation gap and train accuracy) and decided what to tune: the scratch-trained custom CNNs (under-fit) and the lowest pretrained models.")
A("5. **Tuned hyper-parameters** with one-change-at-a-time trials and a pre-declared rule (a change counts only if it is >= 1 validation point better), fixing the cause of the weak custom CNN and finding that the pretrained models were already near their ceiling.")
A("6. **Built the hybrid models** (ResNet50 + Inception V3): a light frozen version and a fine-tuned version, tuned and tested on both datasets.")
A("7. **Documented everything**, with the weights of the adopted models saved and re-tested.\n")
A("### 5.2 What raised the accuracy - ranked by size of effect\n")
gap_a = air[best_a]["m"]["acc"] - air["custom_cnn"]["m"]["acc"]
gap_p = pill[best_p]["m"]["acc"] - pill["custom_cnn"]["m"]["acc"]
A(T(["Rank", "Cause", "Aircraft effect", "Pill effect", "Evidence level"], [
    ["1", "Transfer learning with larger ImageNet-pretrained networks (instead of the small scratch-trained custom CNN)", f"+{100 * gap_a:.1f} points (best pretrained vs original custom CNN)", f"+{100 * gap_p:.1f} points",
     "large and consistent, but not a clean test of pretraining: the custom CNN is also a different, much smaller architecture"],
    ["2", "Fine-tuning the backbones instead of freezing them (hybrid)", f"+{100 * (a_ft['base']['m']['acc'] - a_light['base']['m']['acc']):.1f} points", f"+{100 * (p_ft['base']['m']['acc'] - p_light['base']['m']['acc']):.1f} points",
     "large; one run per aircraft setting, 5 folds on pills"],
    ["3", "Tuning a weak, under-fitting model (custom CNN: more training, less dropout; on pills also no augmentation and max-pooling)",
     f"+{100 * (air_after['custom_cnn'][1]['m']['acc'] - air['custom_cnn']['m']['acc']):.1f} points", f"+{100 * (pill_after['custom_cnn'][1]['m']['acc'] - pill['custom_cnn']['m']['acc']):.1f} points",
     "clear (several times the standard error); why augmentation hurts the pill CNN is unexplained"],
    ["4", "Ensembling several models", f"+{100 * (max(r['m']['acc'] for r in air_ens.values()) - air[best_a]['m']['acc']):.1f} points", f"+{100 * (pill_ens['m']['acc'] - pill[best_p]['m']['acc']):.1f} points",
     "small; inside the noise on pills; costs several networks at inference"],
    ["5", "Tuning an already-strong pretrained model (VGG16, Inception V3, ResNet50, hybrid)", f"{100 * (air_after['vgg16'][1]['m']['acc'] - air['vgg16']['m']['acc']):+.1f} points (VGG16)", "0.0 (nothing adopted)",
     "no measurable effect - these models are limited by the amount of data"]]))
A("\n### 5.3 What did not work, and what the results cannot tell\n")
A("- Augmentation of any kind hurt the pill custom CNN; mixup, extra weight decay, class weights and label smoothing did nothing measurable for the pretrained models; the best single change for the "
  "pretrained models was worth less than the noise.")
A(f"- **Over-fitting remains** in all pretrained models (train accuracy 97-100% against 88-92% validation) and for most tuned settings; for the pill custom CNN no tested setting was both free of over- and under-fitting. Only more data would address this.")
A(f"- **Noise:** the test set has a standard error of about {se_a:.1f} points (aircraft) and {se_p:.1f} points (pill); each setting was trained once; the validation fold of one pill run is the test fold of another, "
  "so tuned pill numbers are slightly optimistic and nested cross-validation was not run.")
A("- **Scope:** one aircraft dataset (Datasets 2 and 3 of the brief were not available) and one tablet type; the aircraft preprocessing/augmentation impact study, YOLOv8, Inception V4 / EfficientNet-B8, other hybrid pairs, "
  "and tuning of six aircraft models were not run (listed in each detailed report).\n")
A("### 5.4 Files and how to reproduce\n")
A(T(["What", "Where"], [
    ["This report", "`PROJECT_REPORT.pdf`; its charts are in `project_report_figures/` (rebuild the PDF with `python -I ml/make_project_report.py`; add `--md` to also write a Markdown copy)"],
    ["Detailed reports", "`report/REPORT.md` / `.html` (aircraft), `pill/report/REPORT.md` / `.html` (pill)"],
    ["Code", "`ml/` (aircraft pipeline), `pill/ml/` (pill pipeline); training queues `ml/run_queue.py`, `pill/ml/run_queue.py`; hybrids `ml/hybrid_fast.py` and the `hybft` queues"],
    ["Results", "`results/<run>/metrics.json` + `preds.npz` (aircraft), `pill/results/<run>_f<k>/` (pill)"],
    ["Trained weights", "`saved_models/` and `pill/saved_models/` with an index in `MODELS.md` (load with `build_model(name, classes, pretrained=True)` - always `pretrained=True`)"]]))
A("")

MD = "\n".join(md)
if "--md" in sys.argv:                                   # the Markdown copy is optional: by default only the PDF is left in the project folder
    (ROOT / "PROJECT_REPORT.md").write_text(MD, encoding="utf-8")


# ============================================================================================================ HTML + PDF
def img_tag(path, alt):
    p = ROOT / path
    from PIL import Image
    im = Image.open(p)
    buf = io.BytesIO()
    if p.stat().st_size > 600_000:                                  # photo-like figures: JPEG, max 1500 px wide
        im = im.convert("RGB")
        if im.width > 1500:
            im = im.resize((1500, int(im.height * 1500 / im.width)))
        im.save(buf, "JPEG", quality=84)
        mime = "jpeg"
    else:
        im.save(buf, "PNG", optimize=True)
        mime = "png"
    return f"<figure><img src='data:image/{mime};base64,{base64.b64encode(buf.getvalue()).decode()}' alt='{htmlmod.escape(alt)}'><figcaption>{htmlmod.escape(alt)}</figcaption></figure>"


def inline(s):
    s = htmlmod.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<em>\1</em>", s)
    return s


def to_html(text):
    out, lines, i, toc = [], text.split("\n"), 0, []
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            blk = []
            while i < len(lines) and lines[i].startswith("|"):
                blk.append(lines[i]); i += 1
            cells = lambda l: [c.strip() for c in l.strip().strip("|").split(" | ")]
            head = cells(blk[0]); body = [cells(l) for l in blk[2:]]
            out.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>" +
                       "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body) + "</tbody></table>")
            continue
        m = re.match(r"!\[(.*)\]\((.*)\)$", ln)
        if m:
            out.append(img_tag(m.group(2), m.group(1))); i += 1; continue
        m = re.match(r"(#{1,3}) (.*)", ln)
        if m:
            lvl, t = len(m.group(1)), m.group(2)
            aid = f"s{len(toc)}"
            if lvl <= 2:
                toc.append((lvl, t, aid))
            out.append(f"<h{lvl} id='{aid}'>{inline(t)}</h{lvl}>"); i += 1; continue
        if re.match(r"- ", ln):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(lines[i][2:]); i += 1
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>"); continue
        if re.match(r"\d+\. ", ln):
            items = []
            while i < len(lines) and re.match(r"\d+\. ", lines[i]):
                items.append(re.sub(r"^\d+\. ", "", lines[i])); i += 1
            out.append("<ol>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ol>"); continue
        if ln.strip() == "":
            i += 1; continue
        para = [ln]; i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"(#|\||!\[|- |\d+\. )", lines[i]):
            para.append(lines[i]); i += 1
        txt = ' '.join(para)
        out.append(f"<p class='keep'>{inline(txt)}</p>" if re.fullmatch(r"\*\*[^*]+\*\*", txt.strip()) else f"<p>{inline(txt)}</p>")   # bold-only line = mini heading, keep with next block
    nav = "<nav><strong>Contents</strong><ul>" + "".join(f"<li><a href='#{a}'>{inline(t)}</a></li>" for l, t, a in toc if l == 2) + "</ul></nav>"
    return "\n".join(out).replace("</h1>", "</h1>" + nav, 1)


CSS = """
@page { size: A4; margin: 13mm 11mm 14mm 11mm; }
* { box-sizing: border-box; }
body { font-family: 'Segoe UI', system-ui, sans-serif; font-size: 9.6pt; line-height: 1.42; color: #0b0b0b; margin: 0; }
h1 { font-size: 19pt; margin: 0 0 6px; } h2 { font-size: 14pt; border-bottom: 2px solid #2a78d6; padding-bottom: 3px; margin-top: 22px; page-break-before: always; }
h3 { font-size: 11.2pt; margin: 16px 0 6px; color: #184f95; } h1 + nav + p, h2:first-of-type { page-break-before: avoid; }
p, li { margin: 4px 0; } p.keep { break-after: avoid; page-break-after: avoid; } ul, ol { padding-left: 20px; margin: 4px 0; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 10px; font-size: 7.4pt; page-break-inside: auto; }
th, td { border: 1px solid #c3c2b7; padding: 2.5px 4px; vertical-align: top; text-align: left; }
th { background: #eef3fa; } tr { page-break-inside: avoid; } thead { display: table-header-group; }
td:not(:first-child) { }
code { background: #f0efec; padding: 0 3px; border-radius: 3px; font-size: 90%; }
figure { margin: 8px 0 10px; text-align: center; page-break-inside: avoid; } figure img { max-width: 100%; max-height: 215mm; }
figcaption { font-size: 8pt; color: #52514e; margin-top: 2px; }
nav { background: #f6f6f3; border: 1px solid #e1e0d9; border-radius: 4px; padding: 6px 12px; margin: 8px 0 12px; font-size: 9pt; } nav ul { list-style: none; padding-left: 0; margin: 3px 0; } nav a { color: #184f95; text-decoration: none; }
strong { font-weight: 600; }
"""
HTML = f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Aircraft and pill defect classification - project report</title><style>{CSS}</style></head><body>{to_html(MD)}</body></html>"
html_tmp = D.FIG / "_build.html"                        # temporary page that is printed to PDF, deleted afterwards
html_tmp.write_text(HTML, encoding="utf-8")

pdf = ROOT / "PROJECT_REPORT.pdf"
pdf.unlink(missing_ok=True)
subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", html_tmp.as_uri()], check=False, timeout=240,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
html_tmp.unlink(missing_ok=True)
print("PDF written:", pdf.exists(), f"{pdf.stat().st_size / 1e6:.1f} MB" if pdf.exists() else "")

bad = [d for d, ok in D.CHECKS if not ok]
print(f"cross-checks: {len(D.CHECKS) - len(bad)} of {len(D.CHECKS)} passed")
for d in bad:
    print("  FAILED:", d)
print("figures:", len(list(D.FIG.glob('*.png'))))
