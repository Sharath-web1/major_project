"""Central place for every path used by the pipeline.

Small things (code, metrics, figures, report) live inside the project folder.
Heavy things (crop cache, model checkpoints) live OUTSIDE OneDrive so that
OneDrive does not try to sync gigabytes of data.
"""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
DATASET = PROJECT / "dataset"                 # original Roboflow export (Dataset 1)
RESULTS = PROJECT / "results"                 # metrics json / csv, one folder per run
FIGURES = PROJECT / "report" / "figures"
REPORT = PROJECT / "report"

ARTIFACTS = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "aircraft_defect"
CACHE = ARTIFACTS / "cache"
CHECKPOINTS = ARTIFACTS / "checkpoints"
GROUPED = ARTIFACTS / "dataset_grouped"       # leak-free image lists for YOLO

CLASS_NAMES = ["crack", "dent", "scratch", "corrosion", "other"]
CACHE_SIZE = 160

for _p in (RESULTS, FIGURES, REPORT, CACHE, CHECKPOINTS, GROUPED):
    _p.mkdir(parents=True, exist_ok=True)
