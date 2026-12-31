"""Run the pill-defect experiments one after another (skips runs that already finished).

    python ml/run_queue.py main      # custom_cnn, vgg16, inception_v3, resnet50 x 5 cross-validation folds (20 runs)

Logs go to results/_logs/<name>.log. Create %LOCALAPPDATA%\\pill_defect\\checkpoints\\STOP to pause cleanly
(the running model finishes its epoch and saves; run the same command again to continue).
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paths import CHECKPOINTS, N_FOLDS, RESULTS  # noqa: E402

STOP = CHECKPOINTS / "STOP"
LOGS = RESULTS / "_logs"
LOGS.mkdir(parents=True, exist_ok=True)

# Fixed (untuned) settings. 224 px; --patience 100 turns early stopping off, the best-validation epoch is kept instead.
# Only ~9-17 optimiser steps per epoch (260 training images), hence more epochs than in the aircraft study.
MODELS = {
    "custom_cnn": "--model custom_cnn --epochs 60 --patience 100",
    "vgg16": "--model vgg16 --epochs 40 --patience 100",
    "inception_v3": "--model inception_v3 --epochs 40 --patience 100",
    "resnet50": "--model resnet50 --epochs 40 --patience 100",
}
QUEUES = {"main": [(f"pill_{m}_f{k}", f"{a} --fold {k}") for k in range(N_FOLDS) for m, a in MODELS.items()]}

# Hyper-parameter tuning of the two lowest-scoring models (pooled test acc: custom_cnn 71.4%, inception_v3 86.4%).
# Stage 1 = ONE change at a time against the untuned setting above, every trial on all 5 folds. Judged by mean VALIDATION accuracy
# over the 5 folds (test accuracy is only read off for the final table). A later --epochs/--dropout/... overrides the base setting.
#   custom_cnn   predicts "good" for almost everything (train acc = test acc = 71%): under-fits  -> more epochs, less dropout,
#                smaller batch (more optimiser steps per epoch), full inverse-frequency class weights
#   inception_v3 over-fits (train 98% vs test 86%, fold std 3.8 pts)                              -> strong augmentation, more weight
#                decay, smaller backbone learning rate, full class weights
TUNE_TRIALS = {
    "custom_cnn": [("ep120", "--epochs 120"), ("drop0.1", "--dropout 0.1"), ("bs16", "--bs 16"), ("cw1.0", "--cw_power 1.0"),
                   # added after ep120 / drop0.1 left train acc at 71-73% (still under-fit): optimisation and regularisation levers
                   ("lr5e-3", "--lr 0.005"), ("lr1e-2", "--lr 0.01"), ("aug-none", "--aug none")],
    "inception_v3": [("aug-strong", "--aug strong"), ("wd1e-2", "--wd 0.01"), ("bb0.1", "--bb_mult 0.1"), ("cw1.0", "--cw_power 1.0"),
                     # added after the baseline learning curves showed train 99% vs val 88%: two more ways to shrink the gap
                     ("drop0.6", "--dropout 0.6"), ("smooth0.2", "--smoothing 0.2")],
}


def tune_queue(trials):
    return [(f"pilltune_{m}_{tag}_f{k}", f"{MODELS[m]} {extra} --fold {k}")
            for m, lst in trials.items() for tag, extra in lst for k in range(N_FOLDS)]


QUEUES["tune"] = tune_queue(TUNE_TRIALS)
# Stage 2 (each model's stage-1 changes that raised mean validation accuracy, combined) is filled in after stage 1 finishes.
TUNE2_TRIALS = {
    # custom_cnn stage-1 changes that raised mean validation accuracy over the untuned 72.81%: aug-none 79.73 (+6.9), ep120 73.96 (+1.2).
    # drop0.1 (72.58), bs16 (72.35), cw1.0 (71.67), lr5e-3 (71.42), lr1e-2 (68.43) did not, so they are left out.
    "custom_cnn": [("aug-none_ep120", "--aug none --epochs 120")],
    # inception_v3: filled in after its stage-1 trials finish
}
QUEUES["tune2"] = tune_queue({m: [(tag, extra) for tag, extra in lst] for m, lst in TUNE2_TRIALS.items()})

# Stage 3 (custom_cnn only; it was still borderline under/over-fit, 77.6% pooled test, after stage 2). One change at a time against the STAGE-2 setting
# (--aug none --epochs 120, mean validation 82.73%); each must be >= 1 point of mean validation accuracy ahead of it to count (fixed before the runs).
#   photo / mild : augmentation WITHOUT flips and 90-degree turns (tests the guess that those scramble the printed imprint; "none" beat "basic" by 6.9 val points)
#   gmp          : average + max global pooling (a small local defect survives max pooling, not averaging)
#   wd1e-2 / ep200: the over-fit gap is +6 now, so more weight decay; train acc was still rising, so more epochs
TUNE3_TRIALS = {
    "custom_cnn": [("s3-mild", "--aug mild --epochs 120"), ("s3-photo", "--aug photo --epochs 120"),
                   ("s3-gmp", "--model custom_cnn_gmp --aug none --epochs 120"), ("s3-wd1e-2", "--aug none --epochs 120 --wd 0.01"),
                   ("s3-ep200", "--aug none --epochs 200")],
}
QUEUES["tune3"] = tune_queue(TUNE3_TRIALS)

# Stage 4 = ONE extra over-fit remedy for the three pretrained networks (train 98-100% vs val 89-91%): mixup (Beta(0.4, 0.4) blend of two training images and
# their labels), a standard regulariser for small data that none of the earlier trials covered. One setting each, against that model's untuned recipe; adopted only if
# mean validation accuracy rises by >= 1 point (same rule as before, fixed before the runs). The fit diagnosis keeps using the CLEAN train-set accuracy.
TUNE4_TRIALS = {m: [("mixup0.4", "--mixup 0.4")] for m in ("inception_v3", "vgg16", "resnet50")}
# custom_cnn stage 4 = combination of the two stage-3 changes that each cleared the 1-point rule (200 epochs: val 85.94 vs 82.73; max+avg pooling: 84.10), written down
# before it was run; adopted only if >= 1 point of validation accuracy ahead of the stage-3 winner (200 epochs).
TUNE4_TRIALS["custom_cnn"] = [("s4-gmp_ep200", "--model custom_cnn_gmp --aug none --epochs 200")]
QUEUES["tune4"] = tune_queue(TUNE4_TRIALS)

# FINE-TUNED hybrid ResNet50 + Inception V3 (both ImageNet backbones trained end to end, transfer learning), 5 folds per setting, gentle on the laptop: the GPU rests
# after every epoch (--duty 0.6) and pauses while hotter than 74 C. Names pillhyb_ft_*. Tuning = 2 single changes against `base` (backbone lr x2: the hybrid default is
# 0.1, the single models use 0.2; strong augmentation); the combination (hybft2) is run ONLY if BOTH are >= 1 point of mean validation accuracy ahead of the base.
# Rule fixed before the runs.
HYB_FT = "--model resnet50+inception_v3 --epochs 40 --patience 100 --max_temp 74"      # 74 C cooling pause only (no fixed rest between epochs, to finish sooner)
QUEUES["hybft"] = [(f"pillhyb_ft_{tag}_f{k}", f"{HYB_FT} {extra} --fold {k}")
                   for tag, extra in (("base", ""), ("bb0.2", "--bb_mult 0.2"), ("aug-strong", "--aug strong")) for k in range(N_FOLDS)]
QUEUES["hybft2"] = [(f"pillhyb_ft_combo_f{k}", f"{HYB_FT} --bb_mult 0.2 --aug strong --fold {k}") for k in range(N_FOLDS)]


def run_queue(name):
    env = dict(os.environ, PYTHONWARNINGS="ignore", PYTHONUNBUFFERED="1")
    STOP.unlink(missing_ok=True)
    for run_name, args in QUEUES[name]:
        if (RESULTS / run_name / "metrics.json").exists():
            print(f"skip {run_name} (done)", flush=True)
            continue
        if STOP.exists():
            print("STOP file found - queue paused. Run the same command again to continue.", flush=True)
            return
        print(f"=== {run_name}: {args}", flush=True)
        mode = "a" if (CHECKPOINTS / f"{run_name}.resume.pt").exists() else "w"
        with open(LOGS / f"{run_name}.log", mode, encoding="utf-8") as log:
            rc = subprocess.run([sys.executable, str(HERE / "train.py"), *args.split(), "--name", run_name, "--resume"],
                                stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        tail = (LOGS / f"{run_name}.log").read_text(encoding="utf-8", errors="ignore").strip().splitlines()
        print(f"    rc={rc} | {tail[-1] if tail else ''}", flush=True)
        if rc == 3:
            print("paused; run the same command again to continue.", flush=True)
            return
        if rc != 0:
            print("run failed - queue stopped (fix the problem, then run the same command again).", flush=True)
            return


if __name__ == "__main__":
    run_queue(sys.argv[1])
