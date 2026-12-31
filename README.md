# Aircraft and pill inspection demo

## Run locally

From the project folder, create and activate a virtual environment, then install the dependencies:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py aircraft_demo\app.py
```

Open http://127.0.0.1:5051 in a browser. The app uses the included detector and pill-classifier checkpoints; no training dataset is needed for inference.
