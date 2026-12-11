"""Flask web app: upload a road photo, get detected damage with confidences.

Routes
  GET  /             upload form
  POST /predict      HTML result page
  POST /api/predict  same prediction as JSON (used by the parity and evidence scripts)

Both POST routes take the photo as the form field "image" and an optional
"threshold": the confidence, in percent (5-95), a box needs to be shown. It
defaults to 50. On the result page a slider then changes it live in the browser.
The JSON reports the threshold used as a fraction (e.g. 0.3).

The model is loaded once, at start-up, by inference.RoadDamageDetector.
"""

import base64
import io
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from inference import InvalidImageError, RoadDamageDetector

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_UPLOAD_MB = 10
THRESHOLD_MIN, THRESHOLD_MAX = 5, 95  # percent; the model returns nothing below 5%

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
detector = RoadDamageDetector()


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


def run(data: bytes, threshold: int):
    image = detector.load_image(data)
    return image, detector.predict(image, threshold / 100)


def page_args(threshold: int | None = None) -> dict:
    """Values every page template needs."""
    return dict(config=detector.config, threshold=threshold or default_threshold(),
                threshold_min=THRESHOLD_MIN, threshold_max=THRESHOLD_MAX)


def remembered_threshold() -> int:
    """Threshold to pre-set on the upload form (kept when coming back from a result)."""
    try:
        return read_threshold(request.values.get("threshold"))
    except UploadError:
        return default_threshold()


def to_data_url(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def index():
    return render_template("index.html", **page_args(remembered_threshold()))


@app.post("/predict")
def predict():
    try:
        threshold = read_threshold(request.form.get("threshold"))
        filename, data = read_upload()
        image, result = run(data, threshold)
    except (UploadError, InvalidImageError) as exc:
        return render_template("index.html", error=str(exc), **page_args(remembered_threshold())), 400
    # Boxes are drawn in the page as HTML overlays (animated, hoverable, filtered live by the
    # slider), so send the clean photo plus every candidate the model returned (up to 100, all
    # >= 5%). Sending all of them keeps the live count equal to the server's count at any setting.
    return render_template(
        "result.html",
        filename=filename,
        result=result,
        candidates=result["detections"],
        image_url=to_data_url(image),
        **page_args(threshold),
    )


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
