"""Parity check: the app's inference module must reproduce the notebook's outputs.

Reads model/parity_notebook.json (written by the export cell of
colab/Milestone2_revised.ipynb), sends each of the
three images through the running Flask app's /api/predict endpoint, and
compares the top-5 detection scores and labels to 3 decimal places.

Usage:  python scripts/parity_check.py            (app must be running on :5000)
"""

import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import MODEL_DIR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:5000/api/predict"
DECIMALS = 3

notebook = json.loads((MODEL_DIR / "parity_notebook.json").read_text())
rows, all_ok = [], True

for name, expected in notebook.items():
    path = MODEL_DIR / "parity_images" / name
    with open(path, "rb") as f:
        got = requests.post(URL, files={"image": (name, f, "image/jpeg")}, timeout=60).json()["detections"][:5]
    for rank, (e, g) in enumerate(zip(expected, got), start=1):
        same = e["label"] == g["label"] and round(e["score"], DECIMALS) == round(g["score"], DECIMALS)
        all_ok &= same
        rows.append((name, rank, e["label"].split(" - ")[0], f'{e["score"]:.4f}', f'{g["score"]:.4f}',
                     f'{abs(e["score"] - g["score"]):.1e}', "OK" if same else "MISMATCH"))
    if len(expected) != len(got):
        all_ok = False

header = ("image", "rank", "class", "notebook", "app", "|diff|", "match@3dp")
widths = [max(len(str(r[i])) for r in rows + [header]) for i in range(len(header))]
for r in [header] + rows:
    print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))
print("\nPARITY", "PASSED" if all_ok else "FAILED")
(ROOT / "evidence").mkdir(exist_ok=True)
(ROOT / "evidence" / "parity_results.json").write_text(json.dumps(
    [dict(zip(header, r)) for r in rows], indent=2))
sys.exit(0 if all_ok else 1)
