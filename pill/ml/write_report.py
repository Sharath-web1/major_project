"""Step 6 - write report/REPORT.md and report/REPORT.html (self-contained) for the pill-defect study.

    python ml/evaluate.py      # tables + charts (this script also calls it)
    python ml/write_report.py

Every number comes from results/pill_<model>_f<k>/ (5 cross-validation folds per model). The text only claims what was run;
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
from evaluate import build, pooled, row  # noqa: E402
from paths import CLASS_NAMES, N_FOLDS, REPORT, RESULTS  # noqa: E402

BASE = 293 / 434          # accuracy of always answering "good"
TARGET = 0.80


def pc(x, d=1):
    return f"{100 * x:.{d}f}"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _trial_row(model, tag):
    """Pooled / mean-of-folds numbers of one tuning trial (all 5 folds must be finished), or None."""
    folds = []
    for k in range(N_FOLDS):
        d = RESULTS / f"pilltune_{model}_{tag}_f{k}"
        if (d / "metrics.json").exists():
            folds.append((json.loads((d / "metrics.json").read_text()), np.load(d / "preds.npz")))
    if len(folds) < N_FOLDS:
        return None
    P, Y = pooled(folds)
    return row(f"{model}/{tag}", "single", P, Y, folds, folds[0][0]["params_total_M"])[0]


def fit_flag(r):
    """Same definitions as ml/fit_diagnosis.py: over-fit = train - val > 5 points, under-fit = train < 90%."""
    flags = [n for n, c in (("over-fit", r["train_acc"] - r["val_acc"] > 0.05), ("under-fit", r["train_acc"] < 0.90)) if c]
    return " + ".join(flags) or "ok"


HYB_ORDER = ["base", "lr3x", "drop0.2", "wd1e-2", "ep2x", "combo"]


def _hyb_row(tag):
    """Pooled / mean-of-folds numbers of one hybrid setting (results/pillhyb_<tag>_f0..4), or (None, None) if not all folds exist."""
    folds = []
    for k in range(N_FOLDS):
        d = RESULTS / f"pillhyb_{tag}_f{k}"
        if (d / "metrics.json").exists():
            folds.append((json.loads((d / "metrics.json").read_text()), np.load(d / "preds.npz")))
    if len(folds) < N_FOLDS:
        return None, None
    P, Y = pooled(folds)
    return row(f"hybrid/{tag}", "single", P, Y, folds, folds[0][0]["params_total_M"])[0], folds


FT_ORDER = ["ft_base", "ft_bb0.2", "ft_aug-strong", "ft_combo"]


def hybrid_section(S):
    """Section 6b from results/pillhyb_* : the light hybrid with frozen backbones (ml/hybrid_fast.py) and the fine-tuned hybrid (ml/run_queue.py hybft);
    returns (markdown, one-line summary) or (None, '')."""
    got = {t: _hyb_row(t) for t in HYB_ORDER + FT_ORDER}
    got = {t: v for t, v in got.items() if v[0] is not None}
    froz = [t for t in HYB_ORDER if t in got]
    ft = [t for t in FT_ORDER if t in got] if "ft_base" in got else []
    if not froz and not ft:
        return None, ""
    R_ = {t: v[0] for t, v in got.items()}
    meta = lambda t: got[t][1][0][0]
    val = lambda t: R_[t]["val_acc"]
    parts_best = max(S["resnet50"].pooled_acc, S["inception_v3"].pooled_acc)

    def pick(order, base):
        """Winner chain: the best single change replaces the base only if >= 1 validation point ahead; the combination (last in `order`) only if >= 1 point ahead of that."""
        names = [t for t in order if t in got]
        trials = [t for t in names if t not in (base, order[-1])]
        best, top = base, None
        if trials:
            top = max(trials, key=val)
            if val(top) - val(best) >= MIN_VAL_GAIN:
                best = top
        if order[-1] in got and val(order[-1]) - val(best) >= MIN_VAL_GAIN:
            best = order[-1]
        return best, top

    def setting(t):
        m = meta(t)
        s = f"lr {m['lr']:g}, dropout {m['dropout']:g}, weight decay {m['wd']:g}, {m['epochs_max']} epochs"
        return f"backbones frozen; {s}" if m.get("frozen_backbones") else f"both backbones trained (backbone lr x{m['bb_mult']:g}, augmentation {m['aug']}); {s}"

    def line(label, how, r):
        return (f"| {label} | {how} | {pc(r['train_acc'])} | {pc(r['val_acc'])} | {pc(r['pooled_acc'])} | {r['f1']:.3f} | {pc(r['defect_recall'])} | "
                f"{100 * (r['train_acc'] - r['val_acc']):+.1f} | {fit_flag(r)} |")

    def outcome(order, base, best, top):
        others = [t for t in order if t in got and t not in (base, order[-1], best)]
        combo_txt = "" if order[-1] in got else " No combination run was needed (fewer than two changes qualified)."
        if best == base:
            return ("No tuning change cleared the 1-point validation minimum" + (f" (the largest was `{top}`: {100 * (val(top) - val(base)):+.2f} points)" if top else "")
                    + ", so this hybrid keeps its original settings." + combo_txt)
        return (f"The adopted setting is `{best}` ({100 * (val(best) - val(base)):+.2f} validation points over the original)."
                + (" Not adopted: " + ", ".join(f"`{t}` ({100 * (val(t) - val(base)):+.2f} points)" for t in others) + "." if others else "") + combo_txt)

    def okmsg(names, best):
        ok = [t for t in names if fit_flag(R_[t]) == "ok"]
        if ok and all(val(t) < val(best) for t in ok):
            return " Only " + ", ".join(f"`{t}`" for t in ok) + f" {'is' if len(ok) == 1 else 'are'} flagged neither over-fit nor under-fit, not adopted because validation accuracy fell."
        return ""

    def pauses(names):
        n = 0
        for t in names:
            for k in range(N_FOLDS):
                f = RESULTS / "_logs" / f"pillhyb_{t}_f{k}.log"
                if f.exists():
                    n += f.read_text(encoding="utf-8", errors="ignore").count("- cooling")
        return n

    rows = ["| Model | Setting | Train % | Val % | Pooled test % | Macro-F1 | Defective caught % | Train-val gap (pts) | Fit status |", "|---|---|---|---|---|---|---|---|---|"]
    for n in ("resnet50", "inception_v3"):
        rows.append(line(f"{n} (fine-tuned, section 5)", "all layers trained", dict(train_acc=S[n].train_acc, val_acc=S[n].val_acc, pooled_acc=S[n].pooled_acc, f1=S[n].f1, defect_recall=S[n].defect_recall)))
    rows += [line(f"hybrid ResNet50 + Inception V3, fine-tuned (`{t}`)", setting(t), R_[t]) for t in ft]
    rows += [line(f"hybrid ResNet50 + Inception V3, light (frozen backbones) (`{t}`)", setting(t), R_[t]) for t in froz]

    md = ["Two hybrids of **ResNet50 + Inception V3** were built, both by transfer learning (ImageNet weights) and both fusing the two networks' pooled features into the same shared classifier head "
          "(Dropout - Linear(4096, 256) - ReLU - Dropout - Linear(256, 8)); each setting was run on all "
          f"{N_FOLDS} cross-validation folds. Tuning for each followed the single-model rule, fixed before the runs: one change at a time against the original settings, a change counting only if its mean "
          "validation accuracy is at least 1 point ahead of the current best, a combination run only if two or more changes qualify; test accuracy was read off afterwards and not used to choose."]
    summary, res = [], []
    if ft:
        best_ft, top_ft = pick(FT_ORDER, "ft_base")
        b = R_[best_ft]
        gpu_min = sum(f[0]["train_time_min"] for t in ft for f in got[t][1])
        pz = pauses(ft)
        se = 100 * (b["pooled_acc"] * (1 - b["pooled_acc"]) / 434) ** 0.5
        from scipy.stats import binomtest

        def correct(prefix):       # which of the 434 images a setting classifies correctly (pooled over the folds, same image order for every setting)
            return np.concatenate([(lambda z: z["test_probs"].argmax(1) == z["test_y"])(np.load(RESULTS / f"{prefix}_f{k}" / "preds.npz")) for k in range(N_FOLDS)])
        ca, mcs = correct(f"pillhyb_{best_ft}"), []
        for n_ in ("resnet50", "inception_v3"):
            cb = correct(f"pill_{n_}")
            n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
            mcs.append((n_, n10, n01, 1.0 if n10 + n01 == 0 else float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue)))
        mc_sent = ("Paired exact McNemar tests on the same 434 images: " + "; ".join(f"against {n_}, {n10} images only the hybrid gets right and {n01} only {n_} (p = {p:.3f})" for n_, n10, n01, p in mcs)
                   + ". " + ("The hybrid is significantly different from at least one part at the 5% level (not corrected for the two comparisons), so it should not be called as good as that part."
                             if min(p for *_, p in mcs) < 0.05 else "Neither difference is significant at the 5% level, so the hybrid is not shown to be better or worse than its parts."))
        md.append(f"**{'1. ' if froz else ''}Fine-tuned hybrid (both backbones trained end to end).** Run with a cooling safeguard for the laptop: training paused whenever the GPU passed 74 C "
                  f"({pz} cooling pause{'s' if pz != 1 else ''} logged; GPU temperature read during training: 46-59 C). These {len(ft) * N_FOLDS} runs took {gpu_min:.0f} min of GPU training in total "
                  f"(the five folds of the two fine-tuned single models took {S['resnet50'].train_min_total:.0f} and {S['inception_v3'].train_min_total:.0f} min). "
                  "Tuning trials: backbone learning-rate multiplier 0.2 (the hybrid's default of 0.1 differs from the 0.2 of the single models) and strong augmentation, and their combination if both qualified. "
                  f"{outcome(FT_ORDER, 'ft_base', best_ft, top_ft)}")
        res.append(f"**Fine-tuned hybrid:** {pc(b['pooled_acc'])}% pooled test accuracy (macro-F1 {b['f1']:.3f}, defective pills caught {pc(b['defect_recall'])}%; setting `{best_ft}`), "
                   f"{'above' if b['pooled_acc'] > TARGET else '**below**'} the 80% target, {100 * abs(b['pooled_acc'] - parts_best):.1f} points {'above' if b['pooled_acc'] > parts_best else 'below'} the better of its two "
                   f"fine-tuned parts ({pc(parts_best)}%). The standard error of a pooled accuracy on 434 images is about {se:.1f} points. {mc_sent} Fit status {fit_flag(b)} "
                   f"(train {pc(b['train_acc'])}%, validation {pc(b['val_acc'])}%).{okmsg(ft, best_ft)}")
        summary.append(f"fine-tuned hybrid ResNet50 + Inception V3 {pc(b['pooled_acc'])}% pooled test ({100 * (b['pooled_acc'] - parts_best):+.1f} points vs its better part)")
    if froz:
        m0 = meta("base")
        total_min = m0["feature_extraction_min"] + sum(f[0]["train_time_min"] for t in froz for f in got[t][1])
        best_fz, top_fz = pick(HYB_ORDER, "base")
        bf = R_[best_fz]
        md.append(f"**{'2. ' if ft else ''}Light hybrid (backbones frozen).** The frozen networks always give the same features for the same image, so the features of all 434 images were computed once "
                  f"({m0['feature_extraction_min'] * 60:.0f} s of GPU time) and only the head was trained on them (`ml/hybrid_fast.py`): {len(froz) * N_FOLDS} runs took {total_min:.1f} min in total, "
                  "GPU 53-56 C when read after the runs. No augmentation is possible (cached features). Tuning trials: learning rate x3, dropout 0.2, weight decay 0.01, twice the epochs. "
                  + outcome(HYB_ORDER, "base", best_fz, top_fz))
        res.append(f"**Light hybrid:** {pc(bf['pooled_acc'])}% pooled test accuracy (macro-F1 {bf['f1']:.3f}, defective pills caught {pc(bf['defect_recall'])}%), "
                   f"{'above' if bf['pooled_acc'] > TARGET else '**below**'} the 80% target and only {100 * (bf['pooled_acc'] - BASE):.1f} points above answering \"good\" for everything ({pc(BASE)}%): frozen ImageNet "
                   f"features pooled over the whole image do not capture the small local marks that separate the defect classes, so it is a quick, cheap model but not a good one.{okmsg(froz, best_fz)}")
        summary.append(f"light frozen-backbone hybrid {pc(bf['pooled_acc'])}% pooled test")
    md.append("\n".join(rows))
    res.append("The hybrid runs are kept out of the main tables and the ensemble (`results/pillhyb_*`).")
    md.append("\n\n".join(res))
    return "\n\n".join(md), "; ".join(summary)


MIN_VAL_GAIN = 0.01     # a tuning run must lead the current best setting by >= 1 point of mean validation accuracy to count as an improvement
TUNED = {}              # model -> dict(tag, what, row, base) of the adopted tuned setting ('untuned' if none); filled by tuning_section()


def tuning_section(R):
    """Section 6 text from results/pilltune_*; returns (markdown, one-line summary) or (None, '') if no trial has finished."""
    from run_queue import TUNE2_TRIALS, TUNE3_TRIALS, TUNE4_TRIALS, TUNE_TRIALS
    rows =["| Model | Stage | Change | Train % | Val % | Pooled test % | Macro-F1 | Defective caught % | Train-val gap (pts) | Fit status | Val change (pts) | Test change (pts) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    notes, summary, unfinished, n_done, best_rows = [], [], 0, 0, []
    for m in list(TUNE_TRIALS) + [k for k in TUNE4_TRIALS if k not in TUNE_TRIALS]:
        if not R.get(m) or len(R[m]) < N_FOLDS:
            continue
        P, Y = pooled(R[m])
        base = row(f"{m}/untuned", "single", P, Y, R[m], R[m][0][0]["params_total_M"])[0]
        cand = [("untuned", "untuned setting", "-", base)]
        for stage, trials in (("1", TUNE_TRIALS.get(m, [])), ("2", TUNE2_TRIALS.get(m, [])), ("3", TUNE3_TRIALS.get(m, [])), ("4", TUNE4_TRIALS.get(m, []))):
            for tag, extra in trials:
                r = _trial_row(m, tag)
                if r is None:
                    unfinished += 1
                    continue
                cand.append((tag, extra.replace("--", "").replace("_", " "), stage, r))
        if len(cand) == 1:
            continue
        n_done += len(cand) - 1
        for tag, what, stage, r in cand:
            dv, dt = 100 * (r["val_acc"] - base["val_acc"]), 100 * (r["pooled_acc"] - base["pooled_acc"])
            rows.append(f"| {m} | {stage} | {what} | {pc(r['train_acc'])} | {pc(r['val_acc'])} | {pc(r['pooled_acc'])} | {r['f1']:.3f} | {pc(r['defect_recall'])} | "
                        f"{100 * (r['train_acc'] - r['val_acc']):+.1f} | {fit_flag(r)} | {'-' if tag == 'untuned' else f'{dv:+.2f}'} | {'-' if tag == 'untuned' else f'{dt:+.2f}'} |")
        # Winner chain: the best run of each stage (highest mean VALIDATION accuracy) replaces the current best only if it leads it by >= MIN_VAL_GAIN;
        # a smaller lead is a tie and the current best (the untuned setting to begin with) is kept.
        best, skipped = cand[0], []
        for st in ("1", "2", "3", "4"):
            pool = [c for c in cand if c[2] == st]
            if not pool:
                continue
            top = max(pool, key=lambda c: c[3]["val_acc"])
            if top[3]["val_acc"] - best[3]["val_acc"] >= MIN_VAL_GAIN:
                best = top
            else:
                skipped.append((st, top, best))
        tag, what, stage, b = best
        TUNED[m] = dict(tag=tag, what=what, row=b, base=base)
        tie = next(((t[0], t[3]) for st, t, cur in skipped if cur[0] == "untuned" and t[3]["val_acc"] > base["val_acc"]), None)
        if tag == "untuned":
            if tie:
                t_tag, t_b = tie
                why = (f"the highest validation accuracy is `{t_tag}` ({pc(t_b['val_acc'])}% vs {pc(base['val_acc'])}% untuned, {100 * (t_b['val_acc'] - base['val_acc']):+.2f} points, "
                       f"about {abs(round((t_b['val_acc'] - base['val_acc']) * 435))} of the 435 validation images), a tie with the untuned setting "
                       f"(its pooled test accuracy is {pc(t_b['pooled_acc'])}% vs {pc(base['pooled_acc'])}%)")
            else:
                why = f"no trial beat the untuned setting on mean validation accuracy ({pc(base['val_acc'])}%)"
                hi = max(cand[1:], key=lambda c: c[3]["pooled_acc"])
                if hi[3]["pooled_acc"] - base["pooled_acc"] >= 0.01:
                    why += (f" (`{hi[0]}` has a higher pooled test accuracy, {pc(hi[3]['pooled_acc'])}% vs {pc(base['pooled_acc'])}%, but test accuracy is not used to choose a setting "
                            f"and a gain of this size is within the noise)")
            gap0 = base["train_acc"] - base["val_acc"]
            smaller = [(t, r) for t, _, _, r in cand[1:] if r["train_acc"] - r["val_acc"] < gap0]
            shrink = ""
            if gap0 > 0.05 and smaller:
                shrink = (" The only change(s) that narrowed the train-validation gap: " + "; ".join(
                    f"`{t}` (gap {100 * (r['train_acc'] - r['val_acc']):+.1f} vs {100 * gap0:+.1f} points, validation {100 * (r['val_acc'] - base['val_acc']):+.2f} points)"
                    for t, r in smaller) + " - none of them cleared the 1-point validation minimum, so a narrower gap came with no accuracy benefit.")
            notes.append(f"- **{m}:** {why}; the untuned model is kept ({pc(base['pooled_acc'])}% pooled test, macro-F1 {base['f1']:.3f}, fit status: {fit_flag(base)}).{shrink}")
            summary.append(f"{m}: no gain")
        else:
            notes.append(f"- **{m}:** best mean validation accuracy is `{tag}` ({what}): validation {pc(b['val_acc'])}% (untuned {pc(base['val_acc'])}%), "
                         f"**pooled test {pc(b['pooled_acc'])}%** (untuned {pc(base['pooled_acc'])}%, change {100 * (b['pooled_acc'] - base['pooled_acc']):+.1f} points), "
                         f"macro-F1 {b['f1']:.3f} (untuned {base['f1']:.3f}), defective pills caught {pc(b['defect_recall'])}% (untuned {pc(base['defect_recall'])}%). "
                         f"Fit status: {fit_flag(base)} -> {fit_flag(b)}."
                         + "".join(f" Stage {st} best `{t[0]}` was not adopted: validation {pc(t[3]['val_acc'])}% vs {pc(cur[3]['val_acc'])}% for the current best "
                                   f"({100 * (t[3]['val_acc'] - cur[3]['val_acc']):+.2f} points, below the {100 * MIN_VAL_GAIN:.0f}-point minimum)."
                                   for st, t, cur in skipped if cur[0] != "untuned"))
            summary.append(f"{m} {pc(base['pooled_acc'])}% -> {pc(b['pooled_acc'])}% pooled test ({100 * (b['pooled_acc'] - base['pooled_acc']):+.1f} points)")
        if not any(fit_flag(r) == "ok" for _, _, _, r in cand):
            notes[-1] += (" **No tested setting of this model is neither over-fit nor under-fit:** every one has either a train-validation gap above 5 points "
                          "or a train accuracy below 90%.")
        best_rows.append(b)
    if not n_done:
        return None, ""
    se = max(100 * (r["pooled_acc"] * (1 - r["pooled_acc"]) / 434) ** 0.5 for r in best_rows)
    unf = f" {unfinished} planned trial(s) had not finished when this report was built and are not shown." if unfinished else ""
    md = f"""Tuning was run in full for the **two lowest-scoring models, custom_cnn and inception_v3**. vgg16 and resnet50 were not searched: they got a single extra run each (mixup, stage 4, the same one-run test given to inception_v3), which did not help, so they keep their original settings (they already exceed the 80% target). **Design:** stage 1 changes one setting at a time against the untuned recipe, every trial on all {N_FOLDS} folds; stage 2 combines the stage-1 changes that raised mean **validation** accuracy (a model with no such change gets no stage 2). Stage 3 (custom_cnn only, because it was still borderline under/over-fit after stage 2) again changes one setting at a time, this time against the stage-2 setting. Stage 4 combines the two stage-3 changes that each cleared the minimum below (custom_cnn) and, for the three pretrained networks, adds one mixup run each as a last remedy for their over-fit. The winner of each model is found stage by stage: the best run of a stage (highest mean validation accuracy over the {N_FOLDS} folds) replaces the current best only if it is at least {100 * MIN_VAL_GAIN:.0f} point of validation accuracy ahead of it (about 4 of the 435 validation images); a smaller lead is treated as a tie and the current best is kept (the untuned setting, to begin with). This minimum was fixed after stage 1 had finished, when one inception_v3 trial turned out to lead by a single image; the stage-3 trials and the rule for them were written down before they were run. Fit status uses the definitions *over-fit = train accuracy more than 5 points above validation accuracy* and *under-fit = train accuracy below 90%*.{unf}

{chr(10).join(rows)}

{chr(10).join(notes)}

**How much to trust these gains.** The pooled test accuracy rests on 434 images, so one standard error is about {se:.1f} points, and fold-to-fold standard deviations in the main table are 1-4 points; a gain of a few points or less is not distinguishable from noise. The hyper-parameters were chosen on the validation folds, and in this cross-validation the validation fold of one run is the test fold of another, so the tuned test numbers are **slightly optimistic**; nested cross-validation, which would remove that effect, was not run. Each configuration was trained once (one seed) and the search was one change at a time plus, where two or more changes had raised validation accuracy, one combination of them, a third round of single changes and a final combination (custom_cnn only), not a grid. A smaller train-validation gap is not by itself an improvement; the accuracy and macro-F1 columns decide."""
    return md, "; ".join(summary)


def final_results(singles, results):
    """Section 1 table 'results with the ADOPTED settings': the three pretrained models keep their original settings, custom_cnn is the tuned setting adopted by
    tuning_section() (TUNED must be filled first). The 4-model soft-vote ensemble is recomputed with the tuned custom_cnn. Returns '' if custom_cnn was not tuned."""
    tc = TUNED.get("custom_cnn")
    if not tc or tc["tag"] == "untuned":
        return ""
    d0 = [RESULTS / f"pilltune_custom_cnn_{tc['tag']}_f{k}" for k in range(N_FOLDS)]
    folds = [(json.loads((d / "metrics.json").read_text()), np.load(d / "preds.npz")) for d in d0]
    P_t, Y_t = pooled(folds)
    meta, t, orig = folds[0][0], tc["row"], singles[singles.run == "custom_cnn"].iloc[0]
    items = [(f"custom_cnn (tuned: `{tc['tag']}`)", t)] + [(r.run, r._asdict()) for r in singles.itertuples() if r.run != "custom_cnn"]
    items.sort(key=lambda it: -it[1]["pooled_acc"])
    rows = [[lab, pc(r["train_acc"]), pc(r["val_acc"]), pc(r["pooled_acc"]), f"{r['f1']:.3f}", pc(r["defect_recall"]),
             f"{100 * (r['train_acc'] - r['val_acc']):+.1f}", fit_flag(r)] for lab, r in items]
    others = [m for m in ("vgg16", "inception_v3", "resnet50") if m in results]
    ens_txt = ""
    if len(others) == 3:
        for m in others:
            assert (results[m][1] == Y_t).all(), "fold order differs between models"
        P_e = np.mean([results[m][0] for m in others] + [P_t], 0)
        e, _ = row("ensemble_all4", "ensemble", P_e, Y_t, None, None)
        ens_txt = (f" The soft-voting ensemble of the four, recomputed with the tuned custom_cnn instead of the original one, scores **{pc(e['pooled_acc'])}%** pooled "
                   f"(macro-F1 {e['f1']:.3f}, defective pills caught {pc(e['defect_recall'])}%).")
    return f"""**Final results with the adopted settings.** The three pretrained models keep their original settings (no tuning trial cleared the 1-point validation rule for them, section 6). **custom_cnn uses the tuned setting `{tc['tag']}`** ({meta['epochs_max']} epochs, augmentation `{meta['aug']}`, {meta['model']}), which replaces the original one in this table. Original custom_cnn, for comparison: train {pc(orig.train_acc)}%, pooled test {pc(orig.pooled_acc)}%, macro-F1 {orig.f1:.3f}, fit status {fit_flag(orig.to_dict())}.

{table(["Model", "Train %", "Val %", "Pooled test %", "Macro-F1", "Defective pills caught %", "Train-val gap (pts)", "Fit status"], rows)}

The tuned custom_cnn is no longer under-fit (it learns the training images, train {pc(t['train_acc'])}%), but it now shows the same kind of train-validation gap as the pretrained models ({fit_flag(t)}), and it stays the weakest of the four on macro-F1. All four are above the 80% target.{ens_txt} Sections 4, 5 and 7 below keep the original settings of all four models for a like-for-like comparison.
"""


def build_md():
    R, df, per_fold, results = build()
    tuning_md, tuning_sum = tuning_section(R)
    final_md = final_results(df[df.type == "single"].sort_values("pooled_acc", ascending=False), results)
    tuning_bullet = (f"- **Hyper-parameter tuning (searched for custom_cnn and inception_v3; one mixup run each for vgg16 and resnet50):** {tuning_sum}; see section 6 for the trials, the fit diagnosis and the caveats.\n"
                     if tuning_sum else "")
    ins = json.loads((RESULTS / "dataset_insights.json").read_text())
    cc = ins["class_counts"]
    singles = df[df.type == "single"].sort_values("pooled_acc", ascending=False)
    ens = df[df.type == "ensemble"]
    best = singles.iloc[0]
    S = {r.run: r for r in singles.itertuples()}
    hyb_md, hyb_sum = hybrid_section(S)
    hyb_bullet = f"- **Hybrid model (section 6b):** {hyb_sum}.\n" if hyb_md else ""
    pre = singles[singles.run != "custom_cnn"]
    above = [r.run for r in singles.itertuples() if r.pooled_acc > TARGET]
    cfg = {m: R[m][0][0] for m in R if R[m]}

    main_rows = [[r.run, r.folds, f"{r.params_M:.1f}", pc(r.train_acc), pc(r.val_acc), f"{pc(r.test_acc_mean)} +/- {pc(r.test_acc_std)}",
                  pc(r.pooled_acc), f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}", f"{r.auc:.3f}", f"{r.balanced_acc:.3f}"]
                 for r in singles.itertuples()]
    for r in ens.itertuples():
        main_rows.append([r.run, "-", f"{r.params_M:.1f}", "-", "-", "-", pc(r.pooled_acc), f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}", f"{r.auc:.3f}", f"{r.balanced_acc:.3f}"])
    main_tbl = table(["Model", "Folds", "Params (M)", "Train acc %", "Val acc %", "Test acc % (mean +/- std over folds)", "Pooled test acc %",
                      "Precision", "Recall", "F1", "AUC", "Balanced acc"], main_rows)

    allr = list(singles.itertuples()) + list(ens.itertuples())
    cw_tbl = table(["Model"] + CLASS_NAMES, [[r.run] + [pc(getattr(r, f"acc_{c}")) for c in CLASS_NAMES] for r in allr])
    qc_tbl = table(["Model", "Defective pills caught %", "Good pills wrongly rejected %", "Good-vs-defective accuracy %"],
                   [[r.run, pc(r.defect_recall), pc(r.false_reject), pc(r.binary_acc)] for r in allr])
    fold_tbl = table(["Model"] + [f"Fold {k}" for k in range(N_FOLDS)],
                     [[m] + [pc(per_fold[(per_fold.model == m) & (per_fold.fold == k)].test_acc.iloc[0]) if len(per_fold[(per_fold.model == m) & (per_fold.fold == k)]) else "-" for k in range(N_FOLDS)]
                      for m in singles.run])
    cfg_tbl = table(["Model", "Input", "Batch", "Head LR", "Backbone LR x", "Epochs", "Weights", "Time for 5 folds (min)", "Test img/s"],
                    [[m, f"{cfg[m]['size']}x{cfg[m]['size']}", cfg[m]["batch_size"], cfg[m]["lr"], cfg[m]["bb_mult"], cfg[m]["epochs_max"],
                      "ImageNet" if cfg[m]["pretrained"] and m != "custom_cnn" else "scratch", f"{S[m].train_min_total:.0f}", f"{S[m].img_per_s:.0f}"] for m in singles.run])
    cls_tbl = table(["Class", "Images", "Share"], [[c, cc[c], f"{100 * cc[c] / ins['n_images']:.1f}%"] for c in CLASS_NAMES])

    md = f"""# Pill defect classification (pharmaceutical manufacturing) - comparative study

Classes: {", ".join(CLASS_NAMES)}. Framework: PyTorch (CUDA). Same pipeline as the aircraft-defect study, retargeted to pills.

## 1. Summary

- **Dataset.** MVTec AD, category *pill* ({ins['n_images']} images of one tablet type, 800x800 px): {cc['good']} good pills and {ins['n_images'] - cc['good']} defective ones in 7 defect types. This is the only pill-defect dataset used.
- **Protocol.** 5-fold stratified cross-validation (60% train / 20% validation / 20% test per fold). Each image is predicted exactly once by a model that never trained on it, so the headline numbers are *pooled over all {ins['n_images']} images*; fold-to-fold spread is shown as mean +/- std.
- **Baseline to beat.** A model that always answers "good" scores **{pc(BASE)}%** accuracy (and 0 on every defect class), so accuracy alone is a weak measure on this data; macro-F1 and class-wise accuracy are reported next to it.
- **Results.** {", ".join(f"{r.run} {pc(r.pooled_acc)}% (macro-F1 {r.f1:.3f})" for r in singles.itertuples())}. {"Soft-voting ensemble of all four: " + pc(ens.iloc[0].pooled_acc) + "% (macro-F1 " + f"{ens.iloc[0].f1:.3f})." if len(ens) else ""}
- **Target.** Models above 80% pooled accuracy (original settings): {", ".join(above) if above else "none"}.{f" After tuning, custom_cnn also passes it ({pc(TUNED['custom_cnn']['row']['pooled_acc'])}%)." if TUNED.get("custom_cnn") and TUNED["custom_cnn"]["tag"] != "untuned" and TUNED["custom_cnn"]["row"]["pooled_acc"] > TARGET and "custom_cnn" not in above else ""}
{tuning_bullet}{hyb_bullet}- **Not everything in the brief was run** - see section 8. In particular, only the four requested models{" and two ResNet50 + Inception V3 hybrids (fine-tuned and frozen-backbone)" if hyb_md else ""} were trained, and only two of the four were tuned beyond a single mixup run.

{final_md}
## 2. Step 1 - Data collection

Search result: public pill-defect data is scarce and small. Candidates found were Roboflow Universe tablet sets (a few hundred images, account/API key needed to download), the MATLAB `pillqc` set (3 classes, small) and **MVTec AD "pill"**, the standard industrial-inspection benchmark, which can be downloaded without login from the official site. MVTec AD was chosen for its recognised provenance, controlled imaging and seven well-defined defect types.

- Source: {ins['source']['name']} - {ins['source']['url']}
- License: {ins['source']['license']}. Citation: {ins['source']['citation']}.
- Layout: {ins['source']['original_layout']}.

{cls_tbl}

MVTec AD is normally used for *unsupervised anomaly detection* (train on good pills only, find anomalies at test time). That protocol is not used here: we treat it as **supervised 8-class classification** (good + 7 defect types), so the results are not comparable with anomaly-detection scores published for this dataset. The original train/test folders were pooled ({ins['n_images']} images) and re-split into {N_FOLDS} stratified folds.

The data are small and imbalanced (max:min = {ins['imbalance_ratio_max_to_min']}:1, {ins['good_share_pct']}% good). Each defect class has only {min(cc[c] for c in CLASS_NAMES if c != 'good')}-{max(cc[c] for c in CLASS_NAMES if c != 'good')} images, i.e. 1-6 per class in each test fold. **Per-class results therefore rest on very few images and move by tens of points when a single image changes.** All images show the same tablet type from the same camera set-up, so the study says nothing about other pills, cameras or lighting.

Duplicate check: no exact duplicate images, and no near-copies (each image's nearest neighbour differs by an RMSE of at least {ins['nearest_neighbour_rmse']['min']} grey levels, median {ins['nearest_neighbour_rmse']['median']}; for calibration, a copy of an image shifted by one pixel scores about 6.6, so the closest pair is nearer than that but not identical). The closest pair (RMSE 2.49) is two *pill_type* images in different folds; the next four closest pairs (RMSE 6.7-6.9, about a one-pixel shift) are all pairs of *good* pills, also in different folds. So a few near-copies may straddle train and test, but among the five closest pairs none involves a defect class other than pill_type, and good / pill_type are already the easiest classes (their scores may be slightly flattered), so there is no sign of the near-duplicate leakage found in the aircraft dataset.

![class distribution](figures/dataset_class_distribution.png)
![samples](figures/dataset_samples.png)

## 3. Step 2 - Preprocessing and augmentation

- **Auto-crop:** the pill (about {pc(ins['pill_box_frac_of_image']['median'], 0)}% of the 800x800 frame) is found by Otsu thresholding on the dark background, cropped with a 3% margin and resized to **224x224** (stretched to square, applied identically to all images). Pixels are then normalised with ImageNet mean/std.
- **Preprocessing techniques explored** (figure below): grayscale, histogram equalisation, CLAHE, unsharp mask, median blur, Gaussian blur, Canny edges. They were *shown but not evaluated*; all models use the plain cropped colour image.
- **Augmentation (used for every run, `basic`, on the GPU):** random horizontal flip, rotation by 0/90/180/270 degrees, brightness/contrast jitter of up to 20%. Caveat: all pills carry the same upright "FF" imprint, so flips and rotations create imprint orientations that never occur in production; an augmentation better suited to this data may do better (the tuning study in section 6 tried a milder augmentation without flips on the custom CNN and it did not help).

![autocrop](figures/dataset_autocrop.png)
![preprocessing techniques](figures/preprocessing_techniques.png)
![augmentation examples](figures/augmentation_examples.png)

## 4. Step 3 - Models

Four models, as requested: a small custom CNN trained from scratch, and VGG16, Inception V3 and ResNet50 initialised from ImageNet weights and fine-tuned end to end. Optimiser AdamW with a one-cycle schedule (15% warm-up then cosine decay), lower learning rate for the pretrained backbone, dropout 0.4, weight decay 1e-4, label smoothing 0.05, class-weighted cross-entropy (weights proportional to (1/class frequency)^0.5), mixed precision. These are the settings of the aircraft study carried over unchanged; sections 5 and 7 report these original settings for all four models, and the later tuning of custom_cnn and inception_v3 is kept separate in section 6. Early stopping is off; the epoch with the best **validation** accuracy is kept and then evaluated once on the test fold.

{cfg_tbl}

Each model was trained 5 times (once per fold). The soft-voting ensemble averages the class probabilities of all four models.

## 5. Step 4 - Evaluation

Metrics: accuracy (train / validation / test), macro precision, recall, F1, one-vs-rest AUC, balanced accuracy, class-wise accuracy, confusion matrices and ROC curves. Pooled metrics use all {ins['n_images']} out-of-fold predictions.

{main_tbl}

Test accuracy per fold (%):

{fold_tbl}

![accuracy](figures/cmp_accuracy.png)

**Class-wise accuracy** (% of each class's images classified correctly, pooled over folds):

{cw_tbl}

![class-wise](figures/cmp_classwise.png)

**Quality-control view** - ignoring *which* defect it is, does the model tell good pills from defective ones?

{qc_tbl}

Confusion matrices and ROC curves (pooled): `report/figures/<model>/confusion_matrix_pooled.png` and `roc_pooled.png`; learning curves of fold 0: `report/figures/pill_<model>_f0/curves.png`.

![confusion matrix of the best model](figures/{best.run}/confusion_matrix_pooled.png)

## 6. Step 5 - Hyper-parameter tuning

{tuning_md if tuning_md else f"**Not run.** Every model uses the single setting listed in section 4, chosen up front and not searched. The numbers above are a floor for what each architecture can reach on this data. Tuning is cheap here (all five folds of one model took {min(S[m].train_min_total for m in S):.0f}-{max(S[m].train_min_total for m in S):.0f} minutes of training) and is the obvious next step."}

Sections 4, 5 and 7 report the untuned settings of all four models, so they stay like-for-like (the tuned custom_cnn is in the final-results table of section 1); tuned runs (`results/pilltune_*`) are kept out of the main tables and the ensemble.
{f"{chr(10)}## 6b. Hybrid model (transfer learning){chr(10)}{chr(10)}{hyb_md}{chr(10)}" if hyb_md else ""}
## 7. Step 6 - Comparative analysis

@@ANALYSIS@@

## 8. What was not done

- **Hyper-parameter tuning** (brief step 5) - {"searched for custom_cnn and inception_v3 (section 6); vgg16 and resnet50 got one mixup run each and were not otherwise tuned, and there was no grid search, no repeated seeds and no nested cross-validation." if tuning_md else "not run."}
- **Other models from the brief** - VGG19, Inception V4, EfficientNet-B8 and YOLOv8 were not trained; only the four requested models{", plus two hybrids of ResNet50 + Inception V3 (fine-tuned and with frozen backbones, section 6b); other hybrid pairs and lightweight hybrids were not run" if hyb_md else ", and no hybrids"}.
- **Other pill datasets / second data source** - none used; one tablet type only, so no cross-dataset generalisation test.
- **Anomaly-detection formulation** (train on good pills only), the usual MVTec AD protocol - not attempted.
- **Preprocessing / augmentation impact study** - techniques are shown, not evaluated.
- **Repeated runs with different seeds** - each fold was trained once; the spread across folds is the only variability estimate.

## 9. Files and reproduction

- Code: `pill/ml/` (`prepare_data.py`, `preprocessing.py`, `train.py`, `models.py`, `run_queue.py`, `evaluate.py`, `write_report.py`). The aircraft-defect pipeline in `ml/` is untouched. For the tuning study `train.py` gained the options `--mixup` and `--aug photo|mild` and `models.py` the `custom_cnn_gmp` model (average + max pooling); the 20 main runs use none of them.
- Per-run metrics and predictions: `pill/results/pill_<model>_f<k>/` (tuning runs: `pill/results/pilltune_<model>_<setting>_f<k>/`); tables: `pill/report/results_summary.csv`, `results_per_fold.csv`; trained weights (the best-validation epoch of each run): the 20 main files and the 5 files of the tuned custom CNN are copied to `pill/saved_models/` (about 1.2 GB, index in `pill/saved_models/MODELS.md`); all runs' weights are in `%LOCALAPPDATA%\\pill_defect\\checkpoints\\`.
- Raw data and caches live outside OneDrive in `%LOCALAPPDATA%\\pill_defect` (download from the MVTec AD site, see section 2).
- Rebuild: `python ml/prepare_data.py`, `python ml/run_queue.py main`, then for the tuning section `python ml/run_queue.py tune`, `tune2`, `tune3`, `tune4`, `python ml/hybrid_fast.py` (light hybrid) and `python ml/run_queue.py hybft` (fine-tuned hybrid) for section 6b, and finally `python ml/write_report.py` (from the `pill` folder).
- Hardware: RTX 3050 Laptop GPU (4 GB).
"""
    return md, singles, ens, df, results


def uncertainty(results, models):
    """Bootstrap 95% CI of pooled accuracy / macro-F1 and exact McNemar tests between models (same 434 images)."""
    from scipy.stats import binomtest
    from sklearn.metrics import f1_score
    Y = results[models[0]][1]
    assert all((results[m][1] == Y).all() for m in models), "models were evaluated on different image orders"
    pred = {m: results[m][0].argmax(1) for m in models}
    rng = np.random.default_rng(0)
    boots = rng.integers(0, len(Y), size=(2000, len(Y)))
    ci = {}
    for m in models:
        ok = (pred[m] == Y)
        acc = ok[boots].mean(1)
        f1 = np.array([f1_score(Y[b], pred[m][b], average="macro", zero_division=0) for b in boots[:500]])
        ci[m] = (np.percentile(acc, 2.5), np.percentile(acc, 97.5), np.percentile(f1, 2.5), np.percentile(f1, 97.5))
    mc = {}
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            only_a = int(((pred[a] == Y) & (pred[b] != Y)).sum()); only_b = int(((pred[a] != Y) & (pred[b] == Y)).sum())
            mc[(a, b)] = (only_a, only_b, binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0)
    return ci, mc


def analysis(singles, ens, df, results):
    tuning_ran = any(RESULTS.glob("pilltune_inception_v3_*_f4/metrics.json"))     # inception_v3 stage-1 trials exist (checked: all finished)
    S = {r.run: r for r in singles.itertuples()}
    E = ens.iloc[0] if len(ens) else None
    pre = [m for m in S if m != "custom_cnn"]
    mx = {m: _trial_row(m, "mixup0.4") for m in ("inception_v3", "vgg16", "resnet50")}          # mixup runs of the pretrained networks (stage 4)
    mx_ok = all(v is not None for v in mx.values()) and all(m in S for m in mx)
    shrink = [100 * ((S[m].train_acc - S[m].val_acc) - (mx[m]["train_acc"] - mx[m]["val_acc"])) for m in mx] if mx_ok else [0.0]
    tc = TUNED.get("custom_cnn")                                    # adopted tuned setting of the custom CNN (filled by tuning_section in build_md)
    cc_t = tc["row"] if tc and tc["tag"] != "untuned" else None
    if cc_t is not None:
        cc0, weakest = S["custom_cnn"], min(S[m].pooled_acc for m in pre)
        s3 = {t: _trial_row("custom_cnn", t) for t in ("s3-mild", "s3-photo")}
        if all(v is not None for v in s3.values()):
            aug_txt = (f" Putting augmentation back in any form hurt: small shifts and rotations without flips ({pc(s3['s3-mild']['pooled_acc'])}% pooled test) and brightness/contrast jitter alone "
                       f"({pc(s3['s3-photo']['pooled_acc'])}%) both fall back to about the untuned level ({pc(cc0.pooled_acc)}%). So the first guess, that flips and 90-degree turns scramble the tablet's "
                       f"printed imprint, is **not supported**; why augmentation hurts this small network was not found (one untested candidate: the defects are subtle intensity or colour differences that jitter masks).")
        else:
            aug_txt = " Why dropping augmentation helps was not established."
        cc_tuned = (f" - these causes were only partly tested (section 6). Tuning did raise the score: with the tuned setting (`{tc['tag']}`: {tc['what']}) the pooled test accuracy is "
                    f"{pc(cc_t['pooled_acc'])}% ({100 * (cc_t['pooled_acc'] - cc0.pooled_acc):+.1f} points; macro-F1 {cc_t['f1']:.3f} vs {cc0.f1:.3f}; defective pills caught {pc(cc_t['defect_recall'])}% vs {pc(cc0.defect_recall)}%). "
                    f"That is still {100 * (weakest - cc_t['pooled_acc']):.0f} points below the weakest pretrained network; its fit status is {fit_flag(cc_t)} "
                    f"(train accuracy {pc(cc_t['train_acc'])}%, train-validation gap {100 * (cc_t['train_acc'] - cc_t['val_acc']):+.1f} points). "
                    f"Switching augmentation off helped most; training longer (120, then 200 epochs) and adding max pooling to the average pooling helped further; dropout, batch size, class weights, "
                    f"learning rate and weight decay did not help." + aug_txt)
    else:
        cc_tuned = (" - but none of these causes was tested here, and a longer or differently tuned run might do better. Its accuracy is *not* a fair statement of what a from-scratch CNN can do on pills; "
                    "it is the result of this one untuned setting.")
    ci, mc = uncertainty(results, list(S))
    ci_tbl = table(["Model", "Pooled accuracy % (95% bootstrap CI)", "Macro-F1 (95% bootstrap CI)"],
                   [[m, f"{pc(S[m].pooled_acc)} ({pc(ci[m][0])} - {pc(ci[m][1])})", f"{S[m].f1:.3f} ({ci[m][2]:.3f} - {ci[m][3]:.3f})"] for m in S])
    mc_tbl = table(["Pair", "Only first correct", "Only second correct", "p (exact McNemar)"],
                   [[f"{a} vs {b}", x, y, f"{p:.3f}"] for (a, b), (x, y, p) in mc.items() if "custom_cnn" not in (a, b)])
    gap = {m: S[m].train_acc - S[m].test_acc_mean for m in pre}
    top = singles.iloc[0]
    widths = [100 * (ci[m][1] - ci[m][0]) for m in pre]
    sig = [f"{a} vs {b}" for (a, b), (_, _, p) in mc.items() if "custom_cnn" not in (a, b) and p < 0.05]
    sig_txt = ("no pairwise McNemar test is significant at the 5% level" if not sig
               else "the McNemar test is significant at 5% for " + ", ".join(sig))
    miss = [1 - getattr(S[m], f"acc_{c}") for m in pre for c in ("contamination", "combined", "crack", "scratch")]
    passed = [1 - S[m].defect_recall for m in pre]
    same_qc = abs(E.defect_recall - top.defect_recall) < 1e-9 and abs(E.false_reject - top.false_reject) < 1e-9 if E is not None else False
    most_defects = max(pre, key=lambda m: S[m].defect_recall)
    return f"""**Ranking by pooled test accuracy:** {" > ".join(f"{m} ({pc(S[m].pooled_acc)}%)" for m in S)}{f", and the soft-voting ensemble of all four reaches {pc(E.pooled_acc)}%" if E is not None else ""}. By macro-F1 the order is the same for the pretrained models ({", ".join(f"{m} {S[m].f1:.3f}" for m in sorted(pre, key=lambda m: -S[m].f1))}).

**1. The three pretrained networks cannot be told apart reliably.** Their pooled accuracies span {pc(min(S[m].pooled_acc for m in pre))}-{pc(max(S[m].pooled_acc for m in pre))}%, while the bootstrap intervals below are each {min(widths):.1f}-{max(widths):.1f} points wide and overlap heavily, and {sig_txt}. With 434 images, a one-point difference is about four images. The ranking above is the order of the point estimates, not an established difference. What the data do support: all three are far above the 80% target and above the always-"good" baseline ({pc(BASE)}%), and all three are far better than the untuned custom CNN.

{ci_tbl}

{mc_tbl}

**2. The custom CNN under-fits with the original settings; tuning closes most, but not all, of the gap to the pretrained networks.** It scores {pc(S['custom_cnn'].pooled_acc)}%, only {100 * (S['custom_cnn'].pooled_acc - BASE):.1f} points above answering "good" for everything, with macro-F1 {S['custom_cnn'].f1:.3f}. Its confusion matrix shows why: it labels almost every defective pill "good" (it catches {pc(S['custom_cnn'].defect_recall)}% of defective pills), recognising only the wrong-pill-type images and a third of the colour defects. Its train accuracy ({pc(S['custom_cnn'].train_acc)}%) is as low as its test accuracy, so this is under-fitting, not over-fitting. The likely reasons are that it starts from random weights, has only ~260 training images per fold and ~9 optimiser steps per epoch, and that the defects are small local marks that an untrained small network does not pick up in 60 epochs{cc_tuned} (On the larger aircraft-defect dataset the same architecture reached 81.6% against 90.8-92.4% for the pretrained networks, a gap of 9-11 points compared with {100 * (min(S[m].pooled_acc for m in pre) - S['custom_cnn'].pooled_acc):.0f}-{100 * (max(S[m].pooled_acc for m in pre) - S['custom_cnn'].pooled_acc):.0f} here for the untuned custom CNN.)

**3. Over-fitting of the pretrained models.** Train accuracy is {", ".join(f"{m} {pc(S[m].train_acc)}%" for m in pre)} against test {", ".join(f"{pc(S[m].test_acc_mean)}%" for m in pre)}: gaps of {", ".join(f"{100 * gap[m]:.0f}" for m in pre)} points. They essentially memorise the 260 training images. Validation accuracy ({", ".join(f"{pc(S[m].val_acc)}" for m in pre)}%) is higher than test accuracy, as expected when the best epoch is picked on the validation fold; the test figures are the unbiased ones. {(f"Regularisation was tried on inception_v3 (section 6: stronger augmentation, more weight decay, more dropout, more label smoothing) and mixup on all three networks: the settings that narrowed the gap either did so at the cost of accuracy (strong augmentation) or only slightly (mixup narrowed the train-validation gap by just {min(shrink):.1f}-{max(shrink):.1f} points), and none raised validation accuracy by a clear margin, so the over-fit does not look like what limits these models. vgg16 and resnet50 were not otherwise tuned. More data is the lever that was not tried." if mx_ok else "Regularisation was tried on inception_v3 only (section 6); none of it raised validation accuracy by a clear margin. vgg16 and resnet50 were left untuned. More data is the lever that was not tried.") if tuning_ran else "More data, stronger regularisation or augmentation suited to pills (section 3) are the obvious levers; none was tried."}

**4. Where the errors are.** All models handle the easy cases: good pills ({", ".join(pc(S[m].acc_good, 0) for m in pre)}% correct) and the wrong-pill-type class (100%). The defects that need a close look are the hard ones: contamination ({", ".join(pc(S[m].acc_contamination, 0) for m in pre)}%), combined ({", ".join(pc(S[m].acc_combined, 0) for m in pre)}%), crack ({", ".join(pc(S[m].acc_crack, 0) for m in pre)}%) and scratch ({", ".join(pc(S[m].acc_scratch, 0) for m in pre)}%), where the models miss roughly {100 * min(miss):.0f}-{100 * max(miss):.0f}% of the images. (The order of models in each bracket is {", ".join(pre)}.) These classes have only 17-26 images in total, so these percentages rest on a handful of pills each. Pooled accuracy therefore looks better than the defect-finding ability really is: macro-F1 is {min(S[m].f1 for m in pre):.2f}-{max(S[m].f1 for m in pre):.2f}, well below the {pc(min(S[m].pooled_acc for m in pre), 0)}%+ accuracy.

**5. Quality-control view.** Telling good from defective pills, the pretrained models reach {pc(min(S[m].binary_acc for m in pre))}-{pc(max(S[m].binary_acc for m in pre))}% accuracy. {most_defects} catches the most defective pills ({pc(S[most_defects].defect_recall)}%) but wrongly rejects {pc(S[most_defects].false_reject)}% of good pills; resnet50 rejects the fewest good pills ({pc(S['resnet50'].false_reject)}%) but lets through {pc(1 - S['resnet50'].defect_recall)}% of defective ones. Which is preferable depends on the cost of a missed defect versus a wasted good pill; with {100 * min(passed):.0f}-{100 * max(passed):.0f}% of defective pills passed as good, none of these models would be acceptable as the only check in a real pharmaceutical line.

**6. Stability and cost.** Fold-to-fold standard deviation of test accuracy: {", ".join(f"{m} {pc(S[m].test_acc_std)}" for m in S)} points (5 folds, so these are rough). Training time for all five folds: {", ".join(f"{m} {S[m].train_min_total:.0f} min" for m in S)}; parameters: {", ".join(f"{m} {S[m].params_M:.1f} M" for m in S)}. Inference speed measured during the runs: {", ".join(f"{m} {S[m].img_per_s:.0f} img/s" for m in S)} (measured on a laptop GPU with other programs running; the much lower vgg16 figure was not investigated, so treat all of these as indicative only).

{f"**7. Ensemble.** Averaging the four models' probabilities gives {pc(E.pooled_acc)}% accuracy, macro-F1 {E.f1:.3f} and AUC {E.auc:.3f}, versus {pc(top.pooled_acc)}% / {top.f1:.3f} / {top.auc:.3f} for the best single model ({top.run}). The accuracy gain is {100 * (E.pooled_acc - top.pooled_acc):.1f} points (about {round((E.pooled_acc - top.pooled_acc) * 434)} images) - small relative to the uncertainty above - while the cost is four forward passes and {E.params_M:.0f} M parameters. Its false-rejection rate and defect recall are {pc(E.false_reject)}% and {pc(E.defect_recall)}%{f", identical to {top.run} on the good-vs-defective question, so the gain comes from telling defect types apart rather than from finding more defects" if same_qc else ""}. The weak custom CNN is included in the average, so the ensemble was not selected to be as good as possible." if E is not None else ""}

**Conclusion.** For this dataset, a fine-tuned ImageNet network {"is the better choice" if cc_t is not None else "is clearly needed"} (custom CNN from scratch: {pc(S['custom_cnn'].pooled_acc)}% untuned{f", {pc(cc_t['pooled_acc'])}% after tuning, against {pc(min(S[m].pooled_acc for m in pre))}-{pc(max(S[m].pooled_acc for m in pre))}% for the pretrained networks" if cc_t is not None else ""}). Among the three, **{top.run}** has the best point estimates (accuracy {pc(top.pooled_acc)}%, macro-F1 {top.f1:.3f}), the lowest false-rejection rate and the smallest fold-to-fold spread, so it is the sensible default - but the evidence does not show it is better than {" or ".join(m for m in pre if m != top.run)}. Results are for one tablet type under one imaging set-up and use a supervised classification framing, so they do not transfer to other pills, cameras or to published anomaly-detection scores. {"Hyper-parameter tuning (section 6) helped the custom CNN and left inception_v3 unchanged; the hard defect classes remain the weak point of every model, and none of the tuning tried here fixed that." if tuning_ran else "Hyper-parameter tuning, which was not run, is the most promising way to improve the hard defect classes."}"""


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
           "table{border-collapse:collapse;margin:1em 0;font-size:.85em}th,td{border:1px solid #ccc;padding:4px 8px;text-align:right}"
           "th:first-child,td:first-child{text-align:left}th{background:#f0f4f8}img{max-width:100%;margin:.6em 0}"
           "code{background:#f3f3f3;padding:1px 4px;border-radius:3px}h2{border-bottom:1px solid #ddd;padding-bottom:.2em;margin-top:1.8em}")
    return f"<!doctype html><html><head><meta charset='utf-8'><title>Pill defect classification report</title><style>{css}</style></head><body>" + "\n".join(out) + "</body></html>"


if __name__ == "__main__":
    md, singles, ens, df, results = build_md()
    md = md.replace("@@ANALYSIS@@", analysis(singles, ens, df, results))
    (REPORT / "REPORT.md").write_text(md, encoding="utf-8")
    (REPORT / "REPORT.html").write_text(to_html(md), encoding="utf-8")
    print("wrote", REPORT / "REPORT.md", "and REPORT.html")
