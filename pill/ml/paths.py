"""Central place for every path used by the PILL-defect pipeline (MVTec AD 'pill' category).

Code, metrics, figures and the report live inside pill/. Heavy things (raw images, crop cache,
checkpoints) live OUTSIDE OneDrive so OneDrive does not sync them.
"""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent            # .../Major_project_AI/pill
RESULTS = PROJECT / "results"                                 # metrics json / csv, one folder per run
FIGURES = PROJECT / "report" / "figures"
REPORT = PROJECT / "report"
SAVED = PROJECT / "saved_models"

ARTIFACTS = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "pill_defect"
RAW = ARTIFACTS / "raw" / "pill"                              # extracted MVTec AD pill.tar.xz (train/, test/, ground_truth/)
CACHE = ARTIFACTS / "cache"
CHECKPOINTS = ARTIFACTS / "checkpoints"

CLASS_NAMES = ["good", "color", "combined", "contamination", "crack", "faulty_imprint", "pill_type", "scratch"]
CACHE_SIZE = 224          # pill is auto-cropped from the 800x800 photo and resized to 224x224
N_FOLDS = 5               # stratified cross-validation: fold k = test, fold (k+1)%5 = validation, the other 3 = train

for _p in (RESULTS, FIGURES, REPORT, SAVED, CACHE, CHECKPOINTS):
    _p.mkdir(parents=True, exist_ok=True)
