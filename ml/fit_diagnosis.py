"""Over-fit / under-fit diagnosis of every finished run, aircraft or pill project.

    python ml/fit_diagnosis.py aircraft
    python ml/fit_diagnosis.py pill

Operational definitions (stated in the report, not hidden):
    OVER-FIT  : train accuracy - validation accuracy > 5 points
    UNDER-FIT : train accuracy < 90%  (pretrained networks fit the same training images to 97-100%, so the data can be fitted)
Pill runs are cross-validated: the 5 folds of a run (names ending _f0.._f4) are averaged. A run that is neither flag is "OK".
Reaching "OK" does not by itself mean a better model; accuracy / macro-F1 on the test data are reported beside the flags.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OVER_GAP, UNDER_TRAIN = 0.05, 0.90


def load(project):
    res = ROOT / ("pill/results" if project == "pill" else "results")
    groups = {}
    for d in sorted(res.iterdir()):
        f = d / "metrics.json"
        if not (d.is_dir() and f.exists()):
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        if "train" not in m or m.get("task") == "detection":
            continue
        key = re.sub(r"_f\d$", "", d.name) if project == "pill" else d.name
        groups.setdefault(key, []).append(m)
    return groups


def summarise(groups):
    rows = []
    for k, ms in groups.items():
        mean = lambda g: sum(g(m) for m in ms) / len(ms)  # noqa: E731
        tr, va, te = mean(lambda m: m["train"]["accuracy"]), mean(lambda m: m["val"]["accuracy"]), mean(lambda m: m["test"]["accuracy"])
        flags = [n for n, c in (("OVER-FIT", tr - va > OVER_GAP), ("UNDER-FIT", tr < UNDER_TRAIN)) if c]
        rows.append(dict(run=k, folds=len(ms), train=tr, val=va, test=te, gap=tr - va, f1=mean(lambda m: m["test"]["f1_macro"]),
                         verdict=" + ".join(flags) or "OK"))
    return rows


def main(project):
    rows = sorted(summarise(load(project)), key=lambda r: r["run"])
    print(f"{'run':44s} {'n':>2s} {'train%':>7s} {'val%':>6s} {'test%':>6s} {'gap(tr-val)':>11s} {'F1':>6s}  verdict")
    for r in rows:
        print(f"{r['run']:44s} {r['folds']:>2d} {100 * r['train']:7.2f} {100 * r['val']:6.2f} {100 * r['test']:6.2f} {100 * r['gap']:+11.2f} {r['f1']:6.3f}  {r['verdict']}")
    return rows


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "aircraft")
