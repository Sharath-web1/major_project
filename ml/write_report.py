"""Write report/REPORT.md and report/REPORT.html (self-contained) from the finished runs.

    python ml/make_report.py     # tables + comparison charts (run first, or this script does it)
    python ml/write_report.py

Every number in the tables comes from results/*/metrics.json. The text only states what was actually run;
anything from the project brief that was not run is listed in "What was not done".
"""
import base64
import html
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_report import build, md_table, pct  # noqa: E402
from paths import CLASS_NAMES, REPORT, RESULTS  # noqa: E402

TARGET = 0.80


def fmt_pct(x):
    return f"{100 * x:.2f}"


def main_table(df, with_ensembles=True):
    d = df if with_ensembles else df[df.type != "ensemble"]
    cols = ["run", "type", "params_M", "train_acc", "val_acc", "test_acc", "precision", "recall", "f1", "auc"]
    names = ["Model", "Type", "Params (M)", "Train acc %", "Val acc %", "Test acc %", "Precision", "Recall", "F1", "AUC"]
    fm = {c: fmt_pct for c in ("train_acc", "val_acc", "test_acc")}
    return md_table(d, cols, names, fm)


def classwise_table(df):
    cols = ["run"] + [f"acc_{c}" for c in CLASS_NAMES]
    names = ["Model"] + [c.capitalize() for c in CLASS_NAMES]
    return md_table(df, cols, names, {c: fmt_pct for c in cols[1:]})


def perclass_prf(runs, name):
    pc = runs[name]["test"]["per_class"]
    lines = ["| Class | Test crops | Precision | Recall | F1 | AUC |", "|---|---|---|---|---|---|"]
    for c in CLASS_NAMES:
        p = pc[c]
        lines.append(f"| {c} | {p['support']} | {p['precision']:.3f} | {p['recall_class_accuracy']:.3f} | {p['f1']:.3f} | {p['auc']:.3f} |")
    return "\n".join(lines)


# Hyper-parameter tuning study (custom_cnn and vgg16 only). Stage 1 = one change at a time against a control, stage 2 = the
# changes that raised VALIDATION accuracy combined. All numbers come from results/<run>/metrics.json.
TUNE_SPEC = [  # (run, model, what changed, stage)
    ("custom_cnn", "custom_cnn", "original setting", "baseline"),
    ("tune_custom_cnn_e30", "custom_cnn", "30 epochs instead of 20 (control)", "1"),
    ("tune_custom_cnn_e30_drop0.2", "custom_cnn", "control + dropout 0.2", "1"),
    ("tune_custom_cnn_e30_lr4e-3", "custom_cnn", "control + learning rate 4e-3", "1"),
    ("tune_custom_cnn_e30_bs32", "custom_cnn", "control + batch size 32", "1"),
    ("tune2_custom_cnn_e30_drop0.2_bs32", "custom_cnn", "control + dropout 0.2 + batch size 32", "2"),
    ("vgg16", "vgg16", "original setting", "baseline"),
    ("tune_vgg16_bb0.15", "vgg16", "backbone learning-rate multiplier 0.15", "1"),
    ("tune_vgg16_wd1e-2", "vgg16", "weight decay 1e-2", "1"),
    ("tune_vgg16_aug-strong", "vgg16", "strong augmentation", "1"),
    ("tune2_vgg16_bb0.15_aug-strong", "vgg16", "backbone multiplier 0.15 + strong augmentation", "2"),
]


def cfg_txt(r):
    parts = [f"{r['epochs_max']} ep", f"dropout {r['dropout']:g}", f"wd {r['wd']:g}", f"lr {r['lr']:g}"]
    if r["model"] != "custom_cnn":
        parts.append(f"backbone x{r['bb_mult']:g}")
    parts += [f"batch {r['batch_size']}", f"aug {r['aug']}"]
    return ", ".join(parts)


def tuning_section(runs, probe, n_test):
    have = [s for s in TUNE_SPEC if s[0] in runs]
    models = [m for m in ("custom_cnn", "vgg16") if sum(1 for s in have if s[1] == m) > 1]
    if not models:
        return ("**No systematic tuning was run.** Each model used one sensible setting chosen up front, not searched. "
                "The accuracies above are therefore a floor for what each architecture can do on this data."), ""
    rows = ["| Model | Stage | Change | Settings | Val % | Test % | Macro-F1 | Val change vs original (pts) | Test change vs original (pts) |",
            "|---|---|---|---|---|---|---|---|---|"]
    out, summary = [], []
    for m in models:
        spec = [s for s in have if s[1] == m]
        o = runs[spec[0][0]]
        for name, _, what, stage in spec:
            r = runs[name]
            dv, dt = 100 * (r["val"]["accuracy"] - o["val"]["accuracy"]), 100 * (r["test"]["accuracy"] - o["test"]["accuracy"])
            rows.append(f"| {m} | {stage} | {what} | {cfg_txt(r)} | {fmt_pct(r['val']['accuracy'])} | {fmt_pct(r['test']['accuracy'])} | "
                        f"{r['test']['f1_macro']:.3f} | {'-' if stage == 'baseline' else f'{dv:+.2f}'} | {'-' if stage == 'baseline' else f'{dt:+.2f}'} |")
        best = max(spec, key=lambda s: runs[s[0]]["val"]["accuracy"])        # selection on VALIDATION only
        b = runs[best[0]]
        vo, to = o["val"]["accuracy"], o["test"]["accuracy"]
        vb, tb = b["val"]["accuracy"], b["test"]["accuracy"]
        if best[3] == "baseline":
            out.append(f"- **{m}:** no tuning trial beat the original setting on validation accuracy ({fmt_pct(vo)}%), so tuning found no improvement; "
                       f"the original test accuracy of {fmt_pct(to)}% stands.")
            summary.append(f"{m}: no gain")
            continue
        s2 = [s for s in spec if s[3] == "2"]
        s2_txt = ""
        if s2:
            c = runs[s2[0][0]]
            single = max([s for s in spec if s[3] == "1"], key=lambda s: runs[s[0]]["val"]["accuracy"])
            better = c["val"]["accuracy"] > runs[single[0]]["val"]["accuracy"]
            s2_txt = (f" The stage-2 combination ({s2[0][2]}) reached {fmt_pct(c['val']['accuracy'])}% validation / {fmt_pct(c['test']['accuracy'])}% test, which "
                      + (f"is better than the best single change (`{single[0]}`, {fmt_pct(runs[single[0]]['val']['accuracy'])}% validation)."
                         if better else f"is **not** better on validation than the best single change (`{single[0]}`, {fmt_pct(runs[single[0]]['val']['accuracy'])}% validation), so the changes do not add up and the single change is kept."))
        ctrl = runs.get("tune_custom_cnn_e30") if m == "custom_cnn" else None
        ctrl_txt = (f" Of the custom CNN's gain, {100 * (ctrl['test']['accuracy'] - to):+.2f} test points come from the longer 30-epoch budget alone (the control)."
                    if ctrl is not None else "")
        out.append(f"- **{m}:** the highest validation accuracy is `{best[0]}` ({best[2]}): validation {fmt_pct(vb)}% (original {fmt_pct(vo)}%), "
                   f"**test {fmt_pct(tb)}%** (original {fmt_pct(to)}%, change {100 * (tb - to):+.2f} points).{ctrl_txt}{s2_txt}")
        summary.append(f"{m} {fmt_pct(to)}% -> {fmt_pct(tb)}% test ({100 * (tb - to):+.2f} points)")
    noise = (f" The earlier repeat of an identical ResNet18 run differed by {abs(100 * (probe['test']['accuracy'] - runs['resnet18']['test']['accuracy'])):.2f} points."
             if probe and "resnet18" in runs else "")
    ref = runs["vgg16"] if "vgg16" in models else runs[models[0]]
    se_pts = 100 * (ref["test"]["accuracy"] * (1 - ref["test"]["accuracy"]) / n_test) ** 0.5
    md = f"""Tuning was run for two models, the **custom CNN and VGG16**; the other six models were not tuned. **Design:** stage 1 changes one setting at a time against a control (custom CNN: the original recipe with a 30-epoch budget; VGG16: the original recipe); stage 2 combines the changes that raised **validation** accuracy. The winner of each model is the run with the highest validation accuracy, including the original setting as a candidate; test accuracy was only read off afterwards. Each configuration was trained once.

{chr(10).join(rows)}

{chr(10).join(out)}

**How much to trust these gains.** The test set has {n_test:,} crops, so one standard error on an accuracy near 90% is about {se_pts:.2f} points.{noise} Differences below roughly one point between two runs are therefore not distinguishable from noise: a change that moved validation or test accuracy by less than that should be read as "no clear effect", not as a win. Only one change per setting was tried (no full grid or random search), with one seed each, and the tuned models use a different recipe from the six untuned ones, so a tuned model's score is not a like-for-like comparison with the other rows of section 5. The tuned runs are kept out of the main table and the ensembles for that reason (`results/tune_*`, `results/tune2_*`)."""
    return md, "; ".join(summary)


HYB_ORDER = ["hyb_base", "hyb_lr3x", "hyb_drop0.2", "hyb_wd1e-2", "hyb_ep2x", "hyb_combo"]


FT_ORDER = ["hyb_ft_base", "hyb_ft_bb0.2", "hyb_ft_aug-strong", "hyb_ft_combo"]
MIN_VAL_GAIN = 0.01      # a tuning change must lead the current best setting by >= 1 point of validation accuracy to count


def hybrid_section(runs, n_crops):
    """Section 6b from results/hyb_* (light hybrid with frozen backbones, ml/hybrid_fast.py) and results/hyb_ft_* (fine-tuned hybrid, ml/run_queue.py hybft);
    returns (markdown, one-line summary) or (None, '')."""
    froz = [n for n in HYB_ORDER if n in runs]
    ft = [n for n in FT_ORDER if n in runs] if "hyb_ft_base" in runs else []
    if not froz and not ft:
        return None, ""
    fit = lambda m: " + ".join(n for n, c in (("over-fit", m["train"]["accuracy"] - m["val"]["accuracy"] > 0.05), ("under-fit", m["train"]["accuracy"] < 0.90)) if c) or "ok"
    val = lambda m: m["val"]["accuracy"]
    acc = lambda m: m["test"]["accuracy"]
    r50, inc = runs["resnet50"], runs["inception_v3"]
    parts_best = max(acc(r50), acc(inc))

    def pick(order, base):
        """Winner chain: the best single change replaces the base only if >= 1 validation point ahead; the combination (last in `order`) only if >= 1 point ahead of that."""
        names = [n for n in order if n in runs]
        trials = [n for n in names if n not in (base, order[-1])]
        best, top = base, None
        if trials:
            top = max(trials, key=lambda n: val(runs[n]))
            if val(runs[top]) - val(runs[best]) >= MIN_VAL_GAIN:
                best = top
        if order[-1] in runs and val(runs[order[-1]]) - val(runs[best]) >= MIN_VAL_GAIN:
            best = order[-1]
        return best, top

    def setting(m):
        s = f"lr {m['lr']:g}, dropout {m['dropout']:g}, weight decay {m['wd']:g}, {m['epochs_max']} epochs"
        return f"backbones frozen; {s}" if m.get("frozen_backbones") else f"both backbones trained (backbone lr x{m['bb_mult']:g}, augmentation {m['aug']}); {s}"

    def row(label, n):
        m = runs[n]
        return (f"| {label} (`{n}`) | {setting(m)} | {fmt_pct(m['train']['accuracy'])} | {fmt_pct(val(m))} | {fmt_pct(acc(m))} | {m['test']['f1_macro']:.3f} | "
                f"{m['test']['auc_macro_ovr']:.3f} | {100 * (m['train']['accuracy'] - val(m)):+.1f} | {fit(m)} |")

    def outcome(order, base, best, top):
        others = [n for n in order if n in runs and n not in (base, order[-1], best)]
        combo_txt = "" if order[-1] in runs else " No combination run was needed (fewer than two changes qualified)."
        if best == base:
            return ("No tuning change cleared the 1-point validation minimum" + (f" (the largest was `{top}`: {100 * (val(runs[top]) - val(runs[base])):+.2f} points)" if top else "")
                    + ", so this hybrid keeps its original settings." + combo_txt)
        return (f"The adopted setting is `{best}` ({100 * (val(runs[best]) - val(runs[base])):+.2f} validation points over the original)."
                + (" Not adopted: " + ", ".join(f"`{n}` ({100 * (val(runs[n]) - val(runs[base])):+.2f} points)" for n in others) + "." if others else "") + combo_txt)

    def okmsg(names, best):
        ok = [n for n in names if fit(runs[n]) == "ok"]
        if ok and all(val(runs[n]) < val(runs[best]) for n in ok):
            return " Only " + ", ".join(f"`{n}` (test {fmt_pct(acc(runs[n]))}%)" for n in ok) + f" {'is' if len(ok) == 1 else 'are'} flagged neither over-fit nor under-fit, not adopted because validation accuracy fell."
        return ""

    rows = ["| Model | Setting | Train % | Val % | Test % | Macro-F1 | AUC | Train-val gap (pts) | Fit status |", "|---|---|---|---|---|---|---|---|---|"]
    for n, m in (("resnet50", r50), ("inception_v3", inc)):
        rows.append(f"| {n} (fine-tuned, section 5) | all layers trained | {fmt_pct(m['train']['accuracy'])} | {fmt_pct(val(m))} | {fmt_pct(acc(m))} | {m['test']['f1_macro']:.3f} | "
                    f"{m['test']['auc_macro_ovr']:.3f} | {100 * (m['train']['accuracy'] - val(m)):+.1f} | {fit(m)} |")
    rows += [row("hybrid ResNet50 + Inception V3, fine-tuned", n) for n in ft]
    rows += [row("hybrid ResNet50 + Inception V3, light (frozen backbones)", n) for n in froz]

    md = ["Two hybrids of **ResNet50 + Inception V3** were built, both by transfer learning (ImageNet weights) and both fusing the two networks' pooled features into the same shared classifier head "
          "(Dropout - Linear(4096, 256) - ReLU - Dropout - Linear(256, 5)). Tuning for each followed the single-model rule, fixed before the runs: one change at a time against the original settings, a change "
          f"counting only if it is at least 1 point of validation accuracy ahead of the current best, a combination run only if two or more changes qualify; test accuracy was read off afterwards and not used to choose."]
    if ft:
        best_ft, top_ft = pick(FT_ORDER, "hyb_ft_base") if "hyb_ft_base" in runs else (None, None)
        gpu_min = sum(runs[n]["train_time_min"] for n in ft)
        pauses = sum((RESULTS / "_logs" / f"{n}.log").read_text(encoding="utf-8", errors="ignore").count("- cooling") for n in ft if (RESULTS / "_logs" / f"{n}.log").exists())
        b = runs[best_ft]
        hi = max(ft, key=lambda n: acc(runs[n]))
        hi_txt = (f" `{hi}` has the highest test accuracy of the fine-tuned runs ({fmt_pct(acc(runs[hi]))}%), but its validation lead over the base was only "
                  f"{100 * (val(runs[hi]) - val(runs['hyb_ft_base'])):+.2f} points, so under the rule fixed in advance it is not adopted; test accuracy is not used to choose."
                  if hi != best_ft else "")
        n_test = sum(map(sum, b["test"]["confusion_matrix"]))
        se = 100 * (acc(b) * (1 - acc(b)) / n_test) ** 0.5
        md.append(f"**1. Fine-tuned hybrid (both backbones trained end to end).** Run with a cooling safeguard for the laptop: training paused whenever the GPU passed 74 C "
                  f"({pauses} cooling pause{'s' if pauses != 1 else ''} logged; GPU temperature read during training: 73-75 C). A fixed rest after every epoch was tried for the first epoch of "
                  f"`hyb_ft_base` only and then dropped to finish sooner. These {len(ft)} runs took {gpu_min:.0f} min of GPU training in total (the two fine-tuned single models took {r50['train_time_min']:.0f} and {inc['train_time_min']:.0f} min). "
                  f"Tuning trials: backbone learning-rate multiplier 0.2 (the hybrid's default of 0.1 differs from the 0.2 of the single models) and strong augmentation, and their combination if both qualified. "
                  f"{outcome(FT_ORDER, 'hyb_ft_base', best_ft, top_ft)}")
    md.append("**2. Light hybrid (backbones frozen).** The frozen networks always give the same features for the same crop, so the features of all "
              f"{n_crops:,} crops were computed once and only the head was trained on them (`ml/hybrid_fast.py`): {runs['hyb_base']['feature_extraction_min']:.2f} min of feature extraction, about "
              f"{runs['hyb_base']['train_time_min']:.2f} min per head-training run, {runs['hyb_base']['feature_extraction_min'] + sum(runs[n]['train_time_min'] for n in froz):.1f} min for all {len(froz)} runs, "
              f"GPU 53-56 C when read after the runs. No augmentation is possible (cached features). Tuning trials: learning rate x3, dropout 0.2, weight decay 0.01, twice the epochs. "
              + (outcome(HYB_ORDER, "hyb_base", *pick(HYB_ORDER, "hyb_base")) if "hyb_base" in runs else "") if froz else "")
    md.append("\n".join(rows))
    res = []
    summary = []
    if ft:
        res.append(f"**Fine-tuned hybrid:** {fmt_pct(acc(b))}% test accuracy (macro-F1 {b['test']['f1_macro']:.3f}, AUC {b['test']['auc_macro_ovr']:.3f}; setting `{best_ft}`), "
                   f"{'above' if acc(b) > parts_best else 'below'} the better of its two fine-tuned parts ({fmt_pct(parts_best)}%) by {abs(100 * (acc(b) - parts_best)):.1f} points - differences of this size "
                   f"are close to the {se:.2f}-point standard error of the {n_test:,}-crop test set, so read it as 'about as good as its parts', not as a proven gain; fit status {fit(b)} "
                   f"(train {fmt_pct(b['train']['accuracy'])}%, validation {fmt_pct(val(b))}%).{okmsg(ft, best_ft)}{hi_txt}")
        summary.append(f"fine-tuned hybrid ResNet50 + Inception V3 {fmt_pct(acc(b))}% test ({100 * (acc(b) - parts_best):+.1f} points vs its better part)")
    if froz:
        bf = runs[pick(HYB_ORDER, "hyb_base")[0]] if "hyb_base" in runs else None
        res.append(f"**Light hybrid:** {fmt_pct(acc(bf))}% test accuracy (macro-F1 {bf['test']['f1_macro']:.3f}), {100 * (parts_best - acc(bf)):.1f} points below the better fine-tuned part: a quick, cheap model, "
                   f"not a more accurate one, because nothing in the frozen backbones is adapted to aircraft defects.{okmsg(froz, pick(HYB_ORDER, 'hyb_base')[0])}")
        summary.append(f"light frozen-backbone hybrid {fmt_pct(acc(bf))}%")
    res.append("The hybrid runs are kept out of the main table and the ensembles (`results/hyb_*`, `results/hyb_ft_*`).")
    md.append("\n\n".join(res))
    return "\n\n".join(md), "; ".join(summary)


def adopted_custom_cnn(runs):
    """Run name of the custom-CNN setting with the highest VALIDATION accuracy among the original and the tuning trials (same rule as tuning_section), or None."""
    cand = [s[0] for s in TUNE_SPEC if s[1] == "custom_cnn" and s[0] in runs]
    return max(cand, key=lambda n: runs[n]["val"]["accuracy"]) if len(cand) > 1 else None


def fit_txt(train, val):
    return " + ".join(n for n, c in (("over-fit", train - val > 0.05), ("under-fit", train < 0.90)) if c) or "ok"


def final_results(runs, singles):
    """Table 'results with the ADOPTED settings' for the summary: the tuned custom CNN replaces the original one; the other seven single models are unchanged.
    Returns (markdown, tuned run name, tuned test accuracy) or ('', None, None) if the custom CNN was not tuned."""
    from make_report import row as run_row
    name = adopted_custom_cnn(runs)
    if name is None or name == "custom_cnn":
        return "", None, None
    t = run_row(name, runs[name])
    label = f"custom_cnn (tuned: `{name}`)"
    recs = [(r["run"], r) for r in singles.to_dict("records") if r["run"] != "custom_cnn"] + [(label, t)]
    recs.sort(key=lambda x: -x[1]["test_acc"])
    rows = [[lab, fmt_pct(r["train_acc"]), fmt_pct(r["val_acc"]), fmt_pct(r["test_acc"]), f"{r['f1']:.3f}", f"{r['auc']:.3f}",
             f"{100 * (r['train_acc'] - r['val_acc']):+.1f}", fit_txt(r["train_acc"], r["val_acc"])] for lab, r in recs]
    o = singles[singles.run == "custom_cnn"].iloc[0]
    kth = sorted((r["val_acc"] for lab, r in recs if lab != label), reverse=True)[4]
    ens_txt = ("The soft-voting ensembles are unchanged: they are built from the best models by validation accuracy, and the tuned custom CNN "
               f"({fmt_pct(t['val_acc'])}% validation) is below the fifth-best model ({fmt_pct(kth)}%), so it is not a member."
               if t["val_acc"] <= kth else "The tuned custom CNN would now rank among the best five by validation accuracy; the ensembles in section 5 were not recomputed with it.")
    m = runs[name]
    md = (f"**Final results with the adopted settings.** The seven pretrained models keep their original settings; **the custom CNN uses the tuned setting `{name}`** "
          f"({m['epochs_max']} epochs, dropout {m['dropout']:g}, batch {m['batch_size']}), which replaces the original one in this table. Original custom CNN, for comparison: "
          f"train {fmt_pct(o.train_acc)}%, test {fmt_pct(o.test_acc)}%, macro-F1 {o.f1:.3f}, fit status {fit_txt(o.train_acc, o.val_acc)}.\n\n"
          + md_table(pd_frame(rows), list(range(8)), ["Model", "Train %", "Val %", "Test %", "Macro-F1", "AUC", "Train-val gap (pts)", "Fit status"]) + "\n\n"
          f"The tuned custom CNN is no longer under-fit (train {fmt_pct(t['train_acc'])}%), but it now shows the same kind of train-validation gap as the pretrained models "
          f"({fit_txt(t['train_acc'], t['val_acc'])}) and is {'still ' if min(recs, key=lambda x: x[1]['test_acc'])[0] == label else 'not '}the weakest model by test accuracy. "
          f"{'All ' + str(len(recs)) + ' models are above the 80% target.' if all(r['test_acc'] > TARGET for _, r in recs) else 'Not every model is above the 80% target.'} {ens_txt} "
          "Sections 4, 5 and 7 below keep the original settings of every model for a like-for-like comparison.\n")
    return md, name, t["test_acc"]


def pd_frame(rows):
    import pandas as pd
    return pd.DataFrame(rows, columns=list(range(len(rows[0]))))


def build_md():
    runs, df, prep_df, tune_df, leak_df, ens = build()
    ins = json.loads((RESULTS / "dataset_insights.json").read_text())
    split = json.loads((RESULTS / "split_summary.json").read_text())
    singles = df[df.type == "single"].sort_values("test_acc", ascending=False)
    best_test = singles.iloc[0]
    best_val = singles.sort_values("val_acc", ascending=False).iloc[0]
    pre = singles[singles.run != "custom_cnn"]           # the pretrained singles
    light = pre.sort_values("params_M").iloc[:2]
    fastest = singles.sort_values("img_per_s", ascending=False).iloc[0]
    ensd = df[df.type == "ensemble"].sort_values("test_acc", ascending=False)
    top_ens = ensd.iloc[0]
    above = int((singles.test_acc > TARGET).sum())
    cc = ins["class_counts"]
    lk = ins["original_split_leakage"]
    n_train = sum(split["grouped_split"]["train"].values())
    n_val = sum(split["grouped_split"]["val"].values())
    n_test = sum(split["grouped_split"]["test"].values())
    test_n = split["grouped_split"]["test"]
    vgg = df[df.run == "vgg19"].iloc[0]
    probe = runs.get("probe_resnet18")
    r18 = runs["resnet18"]
    noise_txt = ""
    if probe:
        noise_txt = (f" An earlier ResNet18 probe run with identical settings scored {fmt_pct(probe['test']['accuracy'])}% against "
                     f"{fmt_pct(r18['test']['accuracy'])}% for the reported ResNet18 run, so gaps of about half a point between models are within run-to-run noise.")

    tuning_md, tuning_sum = tuning_section(runs, probe, sum(test_n.values()))
    tuning_bullet = (f"- **Hyper-parameter tuning (custom CNN and VGG16 only):** {tuning_sum}; changes of about one point or less are within run-to-run noise (section 6).\n"
                     if tuning_sum else "")
    hyb_md, hyb_sum = hybrid_section(runs, n_train + n_val + n_test)
    hyb_bullet = f"- **Hybrid model (section 6b):** {hyb_sum}.\n" if hyb_md else ""
    final_md, tuned_name, tuned_acc = final_results(runs, singles)
    cc_txt = (f"{fmt_pct(singles[singles.run == 'custom_cnn'].test_acc.iloc[0])}% with its original settings and {fmt_pct(tuned_acc)}% after tuning"
              if tuned_name else f"{fmt_pct(singles[singles.run == 'custom_cnn'].test_acc.iloc[0])}%")

    md = f"""# Aircraft surface-defect classification - comparative study

Classes: crack, dent, scratch, corrosion, other. Framework: PyTorch (CUDA), all backbones initialised from ImageNet weights.

## 1. Summary

- **Target met.** All {above} single models that were trained to completion beat the 80% accuracy target on a held-out, leak-free test set; the {len(pre)} pretrained ones score {fmt_pct(pre.test_acc.min())}% to {fmt_pct(pre.test_acc.max())}% and the from-scratch custom CNN {cc_txt}. A soft-voting ensemble of the {top_ens.run.replace('ensemble_top', '')} best-on-validation models reaches **{fmt_pct(top_ens.test_acc)}%** (macro-F1 {top_ens.f1:.3f}, AUC {top_ens.auc:.3f}).
- **Highest single-model test accuracy:** {best_test.run} ({fmt_pct(best_test.test_acc)}%). Chosen by validation accuracy instead, the pick would be {best_val.run} ({fmt_pct(best_val.val_acc)}% val, {fmt_pct(best_val.test_acc)}% test).{noise_txt}
- **Cheapest good models:** the two smallest pretrained networks, {light.iloc[0].run} ({light.iloc[0].params_M} M parameters, {fmt_pct(light.iloc[0].test_acc)}%) and {light.iloc[1].run} ({light.iloc[1].params_M} M, {fmt_pct(light.iloc[1].test_acc)}%), are within about one point of the 22-24 M-parameter networks.
- **The original dataset split leaks.** {lk['test']['pct']}% of the original test crops and {lk['valid']['pct']}% of the validation crops come from photos that also appear in the training set. All numbers below use a leak-free split grouped by source photo.
- **Weak spot:** the small classes. `other` has only {test_n['other']} test crops and `corrosion` {test_n['corrosion']}, so their per-class numbers move by several points when one or two crops change.
{tuning_bullet}{hyb_bullet}- **Not everything in the brief was run** - see section 8.

{final_md}
## 2. Step 1 - Data collection

Only one dataset was available: *{ins['source']['name']}* ({ins['source']['license']}, {ins['source']['images']:,} images, YOLOv8 bounding boxes). It was cropped to one image per annotated defect, giving {split['n_crops']:,} crops. **Datasets 2 and 3 from the brief were not available, so the study uses a single source and cannot say how the models transfer to other aircraft, cameras or lighting.**

| Class | Crops | Share |
|---|---|---|
""" + "\n".join(f"| {c} | {cc[c]:,} | {100 * cc[c] / split['n_crops']:.1f}% |" for c in CLASS_NAMES) + f"""

The classes are heavily imbalanced (max:min = {ins['imbalance_ratio_max_to_min']:.0f}:1; crack and dent are {ins['majority_two_classes_pct']}% of all crops). Training uses class-weighted loss (weight power 0.5) and label smoothing 0.05, and reports macro-averaged metrics next to accuracy so the small classes are not hidden.

![class distribution](figures/dataset_class_distribution.png)
![dataset samples](figures/dataset_samples.png)

**Leakage.** The source export contains about {ins['versions_per_source_photo_train_mean']:.1f} augmented versions of each photo ({ins['source']['roboflow_augmentation'][-1]}), and the original train/valid/test folders put versions of the same photo in different folders. Measured on crops: {lk['valid']['crops_from_photos_also_in_train']} of {lk['valid']['crops']} validation crops ({lk['valid']['pct']}%) and {lk['test']['crops_from_photos_also_in_train']} of {lk['test']['crops']} test crops ({lk['test']['pct']}%) come from photos that are also in train. A model evaluated on that split would partly be scored on images it has effectively seen. `ml/prepare_data.py` therefore regroups all crops by source-photo name and splits the groups, giving train {n_train:,} / validation {n_val:,} / test {n_test:,} crops with no photo shared between splits. The size of the inflation on the original split was **not measured** (the planned comparison run was not executed).

![leakage](figures/dataset_leakage.png)

## 3. Step 2 - Preprocessing and augmentation

Implemented in `ml/preprocessing.py` and applied on the GPU in `ml/train.py`:

- **Preprocessing options:** CLAHE, global histogram equalisation, grayscale, unsharp sharpening, median filter. The Roboflow export is already auto-oriented, resized to 640x640 and contrast-equalised. Crops are resized to 160x160 (128x128 for the custom CNN) and normalised with ImageNet mean/std.
- **Augmentation (used for every reported run, `basic`):** random horizontal flip, random rotation by 0/90/180/270 degrees, and brightness/contrast jitter of up to 20%. A `strong` level (extra +/-20 degree rotation, +/-15% scale, +/-10% shift, noise, random erasing) exists but was not used for any reported model.

All reported models were trained with `prep=none, aug=basic`. **The experiment that measures the accuracy effect of each preprocessing and augmentation choice was not run**, so these techniques are shown below but their individual impact is not quantified.

![preprocessing techniques](figures/preprocessing_techniques.png)
![augmentation examples](figures/augmentation_examples.png)

## 4. Step 3 - Models

Trained to completion (single models): {", ".join(singles.run)}. Every network except the custom CNN starts from ImageNet weights, is fine-tuned end to end with AdamW, a one-cycle schedule (15% warm-up, then cosine decay), a lower learning rate for the pretrained backbone (multiplier 0.05-0.3 depending on the model), dropout 0.4, weight decay 1e-4 and mixed precision. The custom CNN is a small 1.2 M-parameter network trained from scratch for 20 epochs. Batch sizes are 32-64 and the epoch budget is 10-12 (EfficientNet-B0 stopped early at 10 of 12; patience 5). The best-validation checkpoint of each run is evaluated once on the test set.

Soft-voting ensembles average the class probabilities of already-trained models. Members were chosen by **validation** accuracy, not test accuracy: `ensemble_top2` = the two best, `ensemble_top3`, `ensemble_top5` likewise.

## 5. Step 4 - Evaluation

Metrics: accuracy (train / validation / test), macro precision, macro recall, macro F1, one-vs-rest AUC, balanced accuracy, class-wise accuracy, confusion matrices and ROC curves per model (in `report/figures/<model>/`).

{main_table(df)}

![accuracy](figures/cmp_accuracy.png)

**Class-wise accuracy** (share of each class's test crops classified correctly):

{classwise_table(df)}

![class-wise](figures/cmp_classwise.png)

Per-class precision / recall / F1 / AUC for the highest-accuracy single model ({best_test.run}):

{perclass_prf(runs, best_test.run)}

The test split has {test_n['crack']} crack, {test_n['dent']} dent, {test_n['scratch']} scratch, {test_n['corrosion']} corrosion and {test_n['other']} other crops. One `other` crop is worth {100 / test_n['other']:.0f} points of that class's accuracy and one corrosion crop {100 / test_n['corrosion']:.1f} points.

## 6. Step 5 - Hyper-parameter tuning

{tuning_md}

The rest of the report (sections 4, 5 and 7) uses the original, untuned settings for every model (the tuned custom CNN is in the final-results table of section 1), so the ranking between models whose scores differ by less than about half a point should not be over-read.
{f"{chr(10)}## 6b. Hybrid model (transfer learning){chr(10)}{chr(10)}{hyb_md}{chr(10)}" if hyb_md else ""}
## 7. Step 6 - Comparative analysis

1. **Everything pretrained clears 80% by a wide margin.** The single models range from {fmt_pct(singles.test_acc.min())}% (custom CNN, trained from scratch) to {fmt_pct(singles.test_acc.max())}%; the five pretrained networks other than VGG16/VGG19 sit within about 1 point of each other ({fmt_pct(pre[~pre.run.isin(['vgg16', 'vgg19'])].test_acc.min())}-{fmt_pct(pre[~pre.run.isin(['vgg16', 'vgg19'])].test_acc.max())}%), and VGG19 and VGG16 are close behind. Transfer learning matters more than the choice of backbone here.
2. **Small models are enough.** MobileNetV3 ({singles[singles.run == 'mobilenetv3'].params_M.iloc[0]} M parameters) and EfficientNet-B0 ({singles[singles.run == 'efficientnet_b0'].params_M.iloc[0]} M) are within about 1 point of ResNet50 ({singles[singles.run == 'resnet50'].params_M.iloc[0]} M) and have the highest macro-F1 among singles ({singles[singles.run == 'mobilenetv3'].f1.iloc[0]:.3f} and {singles[singles.run == 'efficientnet_b0'].f1.iloc[0]:.3f}), which is the better indicator on this imbalanced data. ResNet18 has the highest throughput ({singles[singles.run == 'resnet18'].img_per_s.iloc[0]:.0f} img/s on the laptop GPU).
3. **Accuracy hides class balance.** ResNet18 and VGG16 have accuracy close to the leaders but the lowest macro-F1 among the pretrained models ({singles[singles.run == 'resnet18'].f1.iloc[0]:.3f} and {singles[singles.run == 'vgg16'].f1.iloc[0]:.3f}) because their macro precision is lower ({singles[singles.run == 'resnet18'].precision.iloc[0]:.3f} and {singles[singles.run == 'vgg16'].precision.iloc[0]:.3f} against about 0.88-0.90 for MobileNetV3, EfficientNet-B0 and VGG19); the confusion matrices in `report/figures/<model>/` show where. VGG16 ({fmt_pct(singles[singles.run == 'vgg16'].acc_corrosion.iloc[0])}%) and VGG19 ({fmt_pct(vgg.acc_corrosion)}%) also find the fewest corrosion crops; the Inception, EfficientNet and ensemble models are best on corrosion.
4. **Ensembling helps a little and costs a lot.** The best ensemble ({top_ens.run}, {fmt_pct(top_ens.test_acc)}%) is about {100 * (top_ens.test_acc - best_test.test_acc):.1f} points above the best single model, with {top_ens.params_M} M parameters and the inference cost of every member. `ensemble_top2` ({fmt_pct(ensd[ensd.run == 'ensemble_top2'].test_acc.iloc[0])}%, {ensd[ensd.run == 'ensemble_top2'].params_M.iloc[0]} M parameters) (EfficientNet-B0 + MobileNetV3) is the most accurate model under 10 M parameters.
5. **Overfitting.** Train accuracy is 98-99.8% for the pretrained models against {fmt_pct(pre.val_acc.min())}-{fmt_pct(pre.val_acc.max())}% on validation, a gap of about {100 * (pre.train_acc - pre.val_acc).min():.1f}-{100 * (pre.train_acc - pre.val_acc).max():.1f} points. Augmentation and dropout were on; more data (the missing Datasets 2 and 3) would be the real fix.
6. **The brief's fallback was not needed.** The brief asks for hybrids of two models if no single model reaches the target. Every pretrained single model reached it, so hybrids were not needed for accuracy{"; two ResNet50 + Inception V3 hybrids were built anyway to cover the brief's hybrid item (section 6b): the fine-tuned one is about as good as its parts and the light frozen-backbone one is clearly worse" if hyb_md else " and none were trained"}.

![accuracy vs size](figures/cmp_size_vs_acc.png)

## 8. What was not done

- **Datasets 2 and 3** - not available; single-dataset study only.
- **Inception V4 and EfficientNet-B8** - the code supports them (`timm`), but they were not trained. Inception V3 and EfficientNet-B0 stand in.
- **YOLOv8** (classification and detection) - scripts exist (`ml/yolo_cls.py`, `ml/yolo_det.py`), not run for this report; there are no YOLO results here.
- **Two-backbone hybrid models** - {"only one pair was built, in two variants (ResNet50 + Inception V3, fine-tuned and with frozen backbones, section 6b); the other pairs of the queue (`python ml/run_queue.py hybrid`) and the lightweight-hybrid variants were not run" if hyb_md else "queue defined (`python ml/run_queue.py hybrid`), not run"}. Besides that, only soft-voting ensembles are reported.
- **Preprocessing / augmentation study** and **leakage-inflation run** - queues defined (`prep`, `leak`), not run.
- **Hyper-parameter tuning** - run for the custom CNN and VGG16 only (section 6), as a one-change-at-a-time search plus one combination per model; the other six models were not tuned and no grid or random search was done.
- **Repeated runs / confidence intervals** - each model was trained once, so no spread is available beyond the single repeat noted in section 1.

## 9. Files and reproduction

- Code: `ml/` (`prepare_data.py` leak-free split, `train.py`, `models.py`, `run_queue.py`, `make_report.py`, `write_report.py`).
- Per-run metrics, predictions and logs: `results/<run>/`, `results/_logs/`; summary table: `report/results_summary.csv`; per-model confusion matrix / ROC / curves: `report/figures/<run>/`.
- Trained weights: `saved_models/` (index in `saved_models/MODELS.md`), including the two tuned models `custom_cnn_tuned.pt` and `vgg16_tuned.pt` (section 6); the other tuning trials' weights are only in `%LOCALAPPDATA%\\aircraft_defect\\checkpoints\\`.
- Hybrid model (section 6b): `python ml/hybrid_fast.py` (light variant: features cached once, only the shared head is trained) and `python ml/run_queue.py hybft` (fine-tuned variant); both resume by skipping finished runs.
- Rebuild the report: `python ml/make_report.py` then `python ml/write_report.py`.
- Hardware: RTX 3050 Laptop GPU (4 GB). Training times are 8-41 minutes per model; VGG19 was resumed from its epoch-8 checkpoint after a CUDA error.
"""
    return md


def inline(s):
    s = html.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    return s


def to_html(md):
    out, i, lines = [], 0, md.split("\n")
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("# "):
            out.append(f"<h1>{inline(ln[2:])}</h1>")
        elif ln.startswith("## "):
            out.append(f"<h2>{inline(ln[3:])}</h2>")
        elif ln.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", ln)
            p = REPORT / m.group(2)
            data = base64.b64encode(p.read_bytes()).decode()
            out.append(f'<img alt="{html.escape(m.group(1))}" src="data:image/png;base64,{data}">')
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i]); i += 1
            i -= 1
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
            t = ["<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells[0]) + "</tr></thead><tbody>"]
            for r in cells[2:]:
                t.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
            out.append("".join(t) + "</tbody></table>")
        elif ln.startswith("- ") or re.match(r"\d+\. ", ln):
            tag = "ul" if ln.startswith("- ") else "ol"
            items = []
            while i < len(lines) and (lines[i].startswith("- ") or re.match(r"\d+\. ", lines[i])):
                items.append(re.sub(r"^(- |\d+\. )", "", lines[i])); i += 1
            i -= 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>")
        elif ln.strip():
            out.append(f"<p>{inline(ln)}</p>")
        i += 1
    css = ("body{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:2em auto;padding:0 1em;line-height:1.5;color:#222}"
           "table{border-collapse:collapse;margin:1em 0;font-size:.9em}th,td{border:1px solid #ccc;padding:4px 8px;text-align:right}"
           "th:first-child,td:first-child{text-align:left}th{background:#f0f4f8}img{max-width:100%;margin:.6em 0}"
           "code{background:#f3f3f3;padding:1px 4px;border-radius:3px}h2{border-bottom:1px solid #ddd;padding-bottom:.2em;margin-top:1.8em}")
    return f"<!doctype html><html><head><meta charset='utf-8'><title>Aircraft defect classification report</title><style>{css}</style></head><body>" + "\n".join(out) + "</body></html>"


if __name__ == "__main__":
    md = build_md()
    (REPORT / "REPORT.md").write_text(md, encoding="utf-8")
    (REPORT / "REPORT.html").write_text(to_html(md), encoding="utf-8")
    print("wrote", REPORT / "REPORT.md", "and REPORT.html")
