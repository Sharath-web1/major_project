"""Run a named queue of experiments one after another (skips ones already finished).

    python ml/run_queue.py main      # every single model from the project brief
    python ml/run_queue.py hybrid    # two-backbone hybrid models
    python ml/run_queue.py prep      # preprocessing + augmentation study
    python ml/run_queue.py tune      # hyper-parameter fine-tuning of the best model
Logs go to results/_logs/<name>.log
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paths import RESULTS, CHECKPOINTS  # noqa: E402

STOP = CHECKPOINTS / "STOP"  # create this file to pause: the running model finishes its epoch, saves, and the queue halts

LOGS = RESULTS / "_logs"
LOGS.mkdir(parents=True, exist_ok=True)

QUEUES = {
    "main": [
        ("custom_cnn", "--model custom_cnn --epochs 20"),
        ("efficientnet_b0", "--model efficientnet_b0 --epochs 12"),
        ("resnet50", "--model resnet50 --epochs 10"),
        ("inception_v3", "--model inception_v3 --epochs 10"),
        ("vgg16", "--model vgg16 --epochs 10"),
        ("vgg19", "--model vgg19 --epochs 10"),
    ],
}

# hybrid models: two backbones fused at feature level (concatenate pooled features -> shared classifier head)
QUEUES["hybrid"] = [
    ("hybrid_resnet18_effnetb0", "--model resnet18+efficientnet_b0 --epochs 12"),
    ("hybrid_effnetb0_mobilenetv3", "--model efficientnet_b0+mobilenetv3 --epochs 12"),
    ("hybrid_custom_resnet18", "--model custom_cnn+resnet18 --epochs 12 --bb_mult 0.5"),
    ("hybrid_resnet50_inceptionv3", "--model resnet50+inception_v3 --epochs 10"),
    ("hybrid_vgg16_resnet50", "--model vgg16+resnet50 --epochs 10"),
]

# FINE-TUNED hybrid ResNet50 + Inception V3 (both ImageNet backbones trained end to end, transfer learning), gentle on the laptop: the GPU rests after every
# epoch (--duty 0.6) and pauses while hotter than 74 C. Names hyb_ft_* (kept out of the main tables). Tuning = 2 single changes against hyb_ft_base (backbone lr x2:
# the hybrid default is 0.1, the single models use 0.2; strong augmentation); the combination (hybft2) is run ONLY if BOTH are >= 1 point of validation accuracy
# ahead of the base. Rule fixed before the runs.
GENTLE = "--max_temp 74"      # was "--duty 0.6 --max_temp 74" for the first epoch of hyb_ft_base only; the fixed rest was dropped to finish sooner, the 74 C cooling pause stays
QUEUES["hybft"] = [(n, f"--model resnet50+inception_v3 --epochs 10 {a} {GENTLE}") for n, a in
                   (("hyb_ft_base", ""), ("hyb_ft_bb0.2", "--bb_mult 0.2"), ("hyb_ft_aug-strong", "--aug strong"))]
QUEUES["hybft2"] = [("hyb_ft_combo", f"--model resnet50+inception_v3 --epochs 10 --bb_mult 0.2 --aug strong {GENTLE}")]

# how much does the original (leaky) split inflate the numbers? same ResNet18, original train/valid/test folders
QUEUES["leak"] = [("leakcheck_resnet18_original", "--model resnet18 --epochs 12 --split original")]

# preprocessing / augmentation study: identical ResNet18, 8 epochs, only the input treatment changes
QUEUES["prep"] = (
    [(f"prepstudy_{p}_aug-basic", f"--model resnet18 --epochs 8 --prep {p} --aug basic")
     for p in ("none", "clahe", "histeq", "gray", "sharpen", "median")]
    + [(f"prepstudy_none_aug-{a}", f"--model resnet18 --epochs 8 --prep none --aug {a}") for a in ("none", "strong")]
)


# Hyper-parameter tuning of custom_cnn and vgg16 (Step 5). Stage 1 = one change at a time vs. the original setting,
# judged on VALIDATION accuracy (test is only read off for the final table). Baselines: custom_cnn 20 ep, vgg16 10 ep.
#   custom_cnn underfits (train 84.5%, val still rising at ep 20, dropout 0.4)  -> more epochs / less dropout / higher lr / smaller batch
#   vgg16 overfits (train 98.5% vs val 91%, plateau by ep 7)                    -> bigger backbone lr / stronger weight decay / stronger augmentation
QUEUES["tune"] = [
    ("tune_custom_cnn_e30", "--model custom_cnn --epochs 30"),                         # control: only the epoch budget changes
    ("tune_custom_cnn_e30_drop0.2", "--model custom_cnn --epochs 30 --dropout 0.2"),
    ("tune_custom_cnn_e30_lr4e-3", "--model custom_cnn --epochs 30 --lr 0.004"),
    ("tune_custom_cnn_e30_bs32", "--model custom_cnn --epochs 30 --bs 32"),
    ("tune_vgg16_bb0.15", "--model vgg16 --epochs 10 --bb_mult 0.15"),
    ("tune_vgg16_wd1e-2", "--model vgg16 --epochs 10 --wd 0.01"),
    ("tune_vgg16_aug-strong", "--model vgg16 --epochs 10 --aug strong"),
]
# Stage 2 = combine every stage-1 change that raised VALIDATION accuracy over its control (chosen after stage 1 finished):
#   custom_cnn (control e30 val 84.37): drop0.2 86.25 (+1.88) and bs32 85.25 (+0.88) helped, lr4e-3 83.83 (-0.54) hurt -> e30 + drop0.2 + bs32
#   vgg16 (baseline val 91.06):         bb0.15 91.53 (+0.47) and aug-strong 91.48 (+0.42) helped, wd1e-2 90.96 (-0.10) did not -> bb0.15 + aug-strong
# The vgg16 gains are about the size of run-to-run noise (val set 4095 images), so they are not a clear win.
QUEUES["tune2"] = [
    ("tune2_custom_cnn_e30_drop0.2_bs32", "--model custom_cnn --epochs 30 --dropout 0.2 --bs 32"),
    ("tune2_vgg16_bb0.15_aug-strong", "--model vgg16 --epochs 10 --bb_mult 0.15 --aug strong"),
]


def run_queue(name):
    env = dict(os.environ, HF_HUB_DISABLE_SYMLINKS_WARNING="1", PYTHONWARNINGS="ignore", PYTHONUNBUFFERED="1")
    STOP.unlink(missing_ok=True)  # a STOP file left over from an earlier pause must not block a fresh start
    for run_name, args in QUEUES[name]:
        if (RESULTS / run_name / "metrics.json").exists():
            print(f"skip {run_name} (done)", flush=True)
            continue
        if STOP.exists():
            print("STOP file found - queue paused. Run the same command again to continue.", flush=True)
            return
        print(f"=== {run_name}: {args}", flush=True)
        # a resumed run appends to its log (keeps the epochs already logged); a fresh run starts a clean log.
        # --resume is a no-op when there is no resume file.
        mode = "a" if (CHECKPOINTS / f"{run_name}.resume.pt").exists() else "w"
        with open(LOGS / f"{run_name}.log", mode, encoding="utf-8") as log:
            rc = subprocess.run([sys.executable, str(HERE / "train.py"), *args.split(), "--name", run_name, "--resume"],
                                stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        tail = (LOGS / f"{run_name}.log").read_text(encoding="utf-8", errors="ignore").strip().splitlines()
        print(f"    rc={rc} | {tail[-1] if tail else ''}", flush=True)
        if rc == 3:  # train.py paused itself after an epoch because of the STOP file
            print("paused; run the same command again to continue.", flush=True)
            return


if __name__ == "__main__":
    run_queue(sys.argv[1])
