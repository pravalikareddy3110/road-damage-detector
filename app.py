"""Flask web app: upload a road photo, get detected damage with confidences.

Routes
  GET  /                 landing page with the upload form and sample photos
  POST /predict          HTML result page, including what each stage of the model produced
  POST /api/predict      same prediction as JSON (used by the parity and evidence scripts)
  GET  /samples/<name>   one of the bundled sample photos (?thumb=1 for a small preview)

Both POST routes take the photo as the form field "image" and an optional
"threshold": the confidence, in percent (5-95), a box needs to be shown. It
defaults to 50. On the result page a slider then changes it live in the browser.
The JSON reports the threshold used as a fraction (e.g. 0.3).

The model is loaded once, at start-up, by inference.RoadDamageDetector.
"""

import base64
import io
import json
import os
import subprocess
import sys
from pathlib import Path

from functools import lru_cache

# In Codespaces, "python app.py" first finishes any missing setup (packages, model), then restarts itself
# so the new packages are found. Without this, starting it too early fails with "No module named 'flask'".
if __name__ == "__main__" and os.environ.get("CODESPACES") == "true" and not os.environ.get("RDD_SETUP_DONE"):
    setup = Path(__file__).resolve().parent / ".devcontainer" / "setup.sh"
    if subprocess.run(["bash", str(setup)], env={**os.environ, "PYTHON": sys.executable}).returncode:
        sys.exit("Setup failed: see the messages above, then run python app.py again.")
    os.environ["RDD_SETUP_DONE"] = "1"
    os.execv(sys.executable, [sys.executable, *sys.argv])

from flask import Flask, abort, jsonify, redirect, render_template, request, send_file

from inference import InvalidImageError, RoadDamageDetector

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_UPLOAD_MB = 10
THRESHOLD_MIN, THRESHOLD_MAX = 5, 95  # percent; the model returns nothing below 5%

# Sample photos (not from RDD2022) that visitors can try with one click; credits from unseen_inputs/SOURCES.md.
SAMPLE_DIR = Path(__file__).parent / "unseen_inputs"
SAMPLES = [
    {"file": "unseen4_northern_ireland_damaged_road.jpg", "place": "Northern Ireland", "author": "Kenneth Allen", "licence": "CC BY-SA 2.0",
     "url": "https://commons.wikimedia.org/wiki/File:Damaged_road_surface,_Leglands_Road,_Garvaghullion_-_geograph.org.uk_-_6285465.jpg"},
    {"file": "unseen1_bengaluru_potholes.jpg", "place": "Bengaluru, India", "author": "Mallikarjunasj", "licence": "CC0",
     "url": "https://commons.wikimedia.org/wiki/File:Potholes_in_Bengaluru_road.jpg"},
    {"file": "unseen3_croatia_cracked_road.jpg", "place": "Croatia", "author": "Mnalis", "licence": "CC BY-SA 4.0",
     "url": "https://commons.wikimedia.org/wiki/File:Old_cracked_asphalt_road,_Mu%C5%BEilov%C4%8Dica.jpg"},
    {"file": "unseen2_montreal_pothole.jpg", "place": "Montréal, Canada", "author": "Miguel Tremblay", "licence": "Public domain",
     "url": "https://commons.wikimedia.org/wiki/File:Pothole_in_Villeray,_Montr%C3%A9al.jpg"},
]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
detector = RoadDamageDetector()


def load_demo():
    """Real stage outputs for one sample photo (made by scripts/make_demo.py), for the landing page."""
    folder = Path(app.static_folder) / "demo"
    if not (folder / "demo.json").exists():
        return None
    d = json.loads((folder / "demo.json").read_text(encoding="utf-8"))
    url = lambda name: f"/static/demo/{name}"  # noqa: E731
    files = d["files"]
    return dict(photo=url(files["photo"]), input=url(files["input"]), heat=url(files["heat"]), obj=url(files["obj"]),
                channels=[url(c) for c in files["channels"]], size=d["image_size"], resized=d["resized"],
                padded=d["padded"], feature_maps=d["feature_maps"], n_proposals=d["n_proposals"],
                proposals=d["proposals"], candidates=d["detections"], threshold=round(d["threshold"] * 100),
                stage_ms=None, live=False)


DEMO = load_demo()


class UploadError(ValueError):
    pass


def read_upload() -> tuple[str, bytes]:
    """Return (filename, bytes) of the uploaded image, or raise UploadError."""
    file = request.files.get("image")
    if file is None or file.filename == "":
        raise UploadError("No file was selected. Please choose a JPG or PNG road photo.")
    ext = Path(file.filename).suffix.lower().lstrip(".")
    if ext not in ALLOWED_EXTENSIONS:
        raise UploadError(
            f"'.{ext or '?'}' files are not supported. Please upload a JPG or PNG image."
        )
    data = file.read()
    if not data:
        raise UploadError("The uploaded file is empty.")
    return file.filename, data


def default_threshold() -> int:
    return round(detector.display_threshold * 100)


def read_threshold(raw: str | None) -> int:
    """Parse the threshold field (percent). Empty means the default; anything else must be 5-95."""
    if raw is None or raw.strip() == "":
        return default_threshold()
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not THRESHOLD_MIN <= value <= THRESHOLD_MAX:  # also False for NaN
        raise UploadError(
            f"The confidence threshold must be a number from {THRESHOLD_MIN} to {THRESHOLD_MAX} (percent)."
        )
    return round(value)


def run(data: bytes, threshold: int, explain: bool = False):
    image = detector.load_image(data)
    if explain:  # same model and detections, plus what each stage produced (for the web page)
        return image, detector.explain(image, threshold / 100)
    return image, detector.predict(image, threshold / 100)


def page_args(threshold: int | None = None) -> dict:
    """Values every page template needs."""
    return dict(config=detector.config, threshold=threshold or default_threshold(),
                threshold_min=THRESHOLD_MIN, threshold_max=THRESHOLD_MAX, samples=SAMPLES, demo=DEMO)


def remembered_threshold() -> int:
    """Threshold to pre-set on the upload form (kept when coming back from a result)."""
    try:
        return read_threshold(request.values.get("threshold"))
    except UploadError:
        return default_threshold()


def to_data_url(image, quality: int = 90) -> str:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def index():
    return render_template("index.html", **page_args(remembered_threshold()))


@app.get("/predict")
def predict_link():
    """A result page is not stored, so a copied /predict link opens the upload form instead of an error."""
    return redirect("/#try")


@app.post("/predict")
def predict():
    try:
        threshold = read_threshold(request.form.get("threshold"))
        filename, data = read_upload()
        image, result = run(data, threshold, explain=True)
    except (UploadError, InvalidImageError) as exc:
        return render_template("index.html", error=str(exc), **page_args(remembered_threshold())), 400
    # Boxes are drawn in the page as HTML overlays (animated, hoverable, filtered live by the
    # slider), so send the clean photo plus every candidate the model returned (up to 100, all
    # >= 5%). Sending all of them keeps the live count equal to the server's count at any setting.
    image_url = to_data_url(image)          # full size: the main photo and the Download button
    preview = image.copy()
    preview.thumbnail((1280, 1280))         # the stage layers and the 3D view only need a smaller copy
    preview_url = to_data_url(preview, quality=85)
    ex = result.pop("explain")
    pipeline = dict(photo=preview_url, input=ex["input_view"], heat=ex["heatmap"], obj=ex["objectness"],
                    channels=ex["channels"], size=result["image_size"], resized=ex["resized"], padded=ex["padded"],
                    feature_maps=ex["feature_maps"], n_proposals=ex["n_proposals"], proposals=ex["proposals"],
                    candidates=result["detections"], threshold=threshold, stage_ms=ex["stage_ms"], live=True)
    return render_template(
        "result.html",
        filename=filename,
        result=result,
        candidates=result["detections"],
        image_url=image_url,
        preview_url=preview_url,
        pipeline=pipeline,
        **page_args(threshold),
    )


@lru_cache(maxsize=len(SAMPLES))
def sample_thumbnail(name: str) -> bytes:
    from PIL import Image
    image = Image.open(SAMPLE_DIR / name).convert("RGB")
    image.thumbnail((480, 320))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


@app.get("/samples/<name>")
def sample(name):
    if name not in {s["file"] for s in SAMPLES}:  # only the listed files, never a path from the URL
        abort(404)
    if request.args.get("thumb"):
        return send_file(io.BytesIO(sample_thumbnail(name)), mimetype="image/jpeg", max_age=86400)
    return send_file(SAMPLE_DIR / name, mimetype="image/jpeg", max_age=86400)


@app.post("/api/predict")
def api_predict():
    try:
        threshold = read_threshold(request.form.get("threshold"))
        filename, data = read_upload()
        _, result = run(data, threshold)
    except (UploadError, InvalidImageError) as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(filename=filename, **result)


@app.errorhandler(413)
def too_large(_):
    message = f"The file is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller image."
    if request.path.startswith("/api/"):
        return jsonify(error=message), 413
    return render_template("index.html", error=message, **page_args()), 413


if __name__ == "__main__":
    # HOST=0.0.0.0 is set in Codespaces (.devcontainer) so the forwarded port can reach the app.
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=5000, debug=False)
