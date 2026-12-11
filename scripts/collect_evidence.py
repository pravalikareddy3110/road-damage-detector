"""Run the unseen and invalid inputs through the running app and save the results.

Usage:  python scripts/collect_evidence.py      (app must be running on :5000)
Writes evidence/unseen_results.json, evidence/unseen/*.jpg (boxes drawn) and
evidence/invalid_results.json.
"""

import io
import json
import sys
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference import RoadDamageDetector  # noqa: E402  (only used to draw the boxes)

URL = "http://127.0.0.1:5000"
EVIDENCE = ROOT / "evidence"
(EVIDENCE / "unseen").mkdir(parents=True, exist_ok=True)
drawer = RoadDamageDetector()

# ---- unseen inputs -----------------------------------------------------------
unseen = []
for path in sorted((ROOT / "unseen_inputs").glob("*.jpg")):
    with open(path, "rb") as f:
        r = requests.post(f"{URL}/api/predict", files={"image": (path.name, f, "image/jpeg")}, timeout=120)
    body = r.json()
    image = drawer.load_image(path.read_bytes())
    drawer.draw(image, body["shown"]).save(EVIDENCE / "unseen" / path.name, quality=85)
    unseen.append({
        "file": path.name,
        "status": r.status_code,
        "n_shown": len(body["shown"]),
        "shown": [(d["label"], round(d["score"], 3)) for d in body["shown"]],
        "top": (body["detections"][0]["label"], round(body["detections"][0]["score"], 3)) if body["detections"] else None,
        "inference_ms": body["inference_ms"],
    })
    print(unseen[-1])
(EVIDENCE / "unseen_results.json").write_text(json.dumps(unseen, indent=2))

# ---- invalid inputs ----------------------------------------------------------
png = io.BytesIO()
Image.new("RGB", (8, 8)).save(png, "PNG")
cases = [
    ("Wrong file type (.txt)", "notes.txt", b"this is a text file, not a photo"),
    ("Wrong file type (.pdf)", "report.pdf", b"%PDF-1.4 fake"),
    ("Empty file", "empty.jpg", b""),
    ("Corrupt file renamed to .jpg", "fake.jpg", b"\xff\xd8 not really a jpeg"),
    ("No file selected", "", b""),
    ("Over 10 MB upload", "huge.jpg", b"\xff" * (11 * 1024 * 1024)),
    ("Valid image, threshold 150%", "road.png", png.getvalue(), {"threshold": "150"}),
]
invalid = []
for name, filename, data, *form in cases:
    files = {"image": (filename, io.BytesIO(data), "application/octet-stream")}
    r = requests.post(f"{URL}/api/predict", files=files, data=form[0] if form else None, timeout=60)
    invalid.append({"case": name, "status": r.status_code, "message": r.json().get("error"),
                    "server_still_up": requests.get(URL, timeout=10).status_code == 200})
    print(invalid[-1])
(EVIDENCE / "invalid_results.json").write_text(json.dumps(invalid, indent=2))
