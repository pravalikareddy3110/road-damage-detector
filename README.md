# Road Damage Detector

A Flask web app that finds road damage (longitudinal cracks, transverse cracks, alligator cracks and potholes) in a photo.
It uses a Faster R-CNN with a MobileNetV3-Large-FPN backbone, fine-tuned in Google Colab on the India part of
[RDD2022](https://doi.org/10.6084/m9.figshare.21431547), and it runs on a normal laptop CPU.

> **What it is for:** a student prototype that helps a person decide which road photos to look at first.
> It is not a safety or maintenance decision tool. It was trained only on Indian roads, misses many defects
> (validation mAP@50 0.25 on Indian roads, 0.01 on Czech roads) and transfers poorly to other countries.

## Run it in GitHub Codespaces (nothing to install)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/pravalikareddy3110/road-damage-detector?quickstart=1)

1. Click the button above (or **Code → Codespaces → Create codespace on main**).
2. Wait for the setup to finish. The first start takes about 3–5 minutes, because it installs PyTorch and downloads the model.
3. The app starts by itself in the terminal. When port 5000 pops up, click **Open in Browser**,
   or open the **Ports** tab and click the globe icon next to port 5000.
4. Upload a JPG or PNG road photo, or click one of the four sample photos under the upload form.
   Use the **confidence threshold** slider (default 50%) to show more or fewer boxes; on the result page it updates live.
   The result page can also hide or show each damage type, highlight a box by clicking it, and download the annotated image.

If the browser shows **HTTP ERROR 502**, the app is not running yet: open the **Terminal** tab and wait for
`Running on http://0.0.0.0:5000` (the first start installs PyTorch first), then reload the page.
If the terminal shows only a `$` prompt, or an error such as `No module named 'flask'`, run
`bash .devcontainer/setup.sh && python app.py` (it installs anything missing, then starts the app), and reload. To run the tests, open a second terminal and run `python -m pytest -v`.

## What the website shows

- **Landing page**: a 3D road animation, a walkthrough of the six things the model does to a photo (using its real
  outputs for a sample photo), the four damage types with how well the model finds each, the model and data, and the upload form.
- **Result page**: the verdict and the time each stage took; *What happened to your photo*, the six real layers of this
  photo (network input, feature-strength map, RPN objectness and proposals, scored candidates, final boxes) stacked in 3D
  as you scroll; a 3D view where every detection stands up from the photo, taller when more confident; then the boxes,
  the list, the threshold slider and the other controls.
- The feature-strength map shows where the backbone responds strongly, not where damage is. Both pages end with the
  system's limits. All 3D effects are plain CSS, with no external libraries, so the site also works offline.

## Repository layout

```
app.py               Flask routes: GET / (landing + upload), POST /predict (result page), POST /api/predict (JSON),
                     GET /samples/<name> (the four sample photos)
inference.py         Loads the model once; image checks, preprocessing, predict(), explain() (the same model run
                     stage by stage, keeping each stage's output for the web page), drawing boxes
model/
  model.pth          Exported weights (state_dict) of the best checkpoint
  config.json        Architecture, class labels, thresholds, versions and validation metrics
  parity_notebook.json + parity_images/   Notebook outputs for the parity check
templates/           HTML pages (Jinja2); _pipeline.html is the six-step walkthrough used on both pages
static/              style.css (dark theme, CSS 3D), app.js (upload checks, samples, scroll story, 3D drag, live slider,
                     filters, download), demo/ (the model's real stage outputs for the landing page)
colab/               The Colab notebook that retrains the model and writes everything in model/
scripts/             parity_check.py, collect_evidence.py, time_inference.py, check_architecture.py,
                     make_demo.py (re-run after replacing model.pth to refresh static/demo/)
tests/test_app.py    Automated tests, including invalid inputs and the confidence threshold
unseen_inputs/       Road photos that are not from the dataset (see SOURCES.md)
.devcontainer/       GitHub Codespaces setup (Python 3.12, Git LFS, CPU PyTorch, starts the app)
evidence/            Test outputs used in the Milestone 3 report
report/              Milestone3_report.pdf and the script that builds it
```

## How to run it (Windows, PowerShell)

Needs Python 3.10–3.12 and Git (with Git LFS, because `model.pth` is stored with LFS).
If you use GitHub's *Download ZIP* instead of `git clone`, the ZIP contains only a small placeholder for `model/model.pth`:
download the real file from the [v1.0 release](https://github.com/pravalikareddy3110/road-damage-detector/releases/tag/v1.0) and put it in `model/`.

```powershell
git lfs install
git clone https://github.com/pravalikareddy3110/road-damage-detector.git
cd road-damage-detector
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python app.py
```

Then open <http://127.0.0.1:5000> in a browser and upload a JPG or PNG road photo.

If PowerShell refuses to run `Activate.ps1` ("running scripts is disabled"), run `Set-ExecutionPolicy -Scope Process Bypass` in that window first.
On macOS or Linux, activate the environment with `source .venv/bin/activate` instead.

## How to test it

With the app running in one terminal, in a second terminal (environment activated):

```powershell
python scripts/parity_check.py       # notebook vs app probabilities, to 3 decimal places
python scripts/time_inference.py     # CPU time for one prediction
python -m pytest -v                  # valid and invalid inputs, and the confidence threshold
```

## Re-creating the model

Open `colab/Milestone2_revised.ipynb` in Google Colab with a T4 GPU runtime and run all cells (about 2 hours).
It downloads RDD2022, makes the grouped 70/15/15 India train/validation/test split, runs the baseline rule,
trains two configurations for 10 epochs each (without and with horizontal flip), saving a checkpoint to Google Drive
after every epoch, and writes the best one to `MyDrive/road_damage_m2_revised/export/`:
`model.pth`, `config.json`, `parity_notebook.json` and `parity_images/` (copy these into `model/`), plus
`experiments.csv`, `training_history.json`, `training_curves.png` and `split.json` (in `evidence/`).
The run with all its outputs is `colab/Milestone2_revised_executed.ipynb`. The test split is not evaluated in these notebooks.

`colab/Milestone3_export.ipynb` is the earlier retraining (80/20 split, no test set), kept for reference.
