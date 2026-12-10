"""Flask web app: upload a road photo, get detected damage with confidences.

Routes
  GET  /             upload form
  POST /predict      HTML result page
  POST /api/predict  same prediction as JSON (used by the parity and timing scripts)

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


def run(data: bytes):
    image = detector.load_image(data)
    return image, detector.predict(image)


def to_data_url(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def index():
    return render_template("index.html", config=detector.config)


@app.post("/predict")
def predict():
    try:
        filename, data = read_upload()
        image, result = run(data)
    except (UploadError, InvalidImageError) as exc:
        return render_template("index.html", config=detector.config, error=str(exc)), 400
    # Boxes are drawn in the page as HTML overlays (animated, hoverable), so send the clean photo.
    return render_template(
        "result.html",
        filename=filename,
        result=result,
        image_url=to_data_url(image),
        config=detector.config,
    )


@app.post("/api/predict")
def api_predict():
    try:
        filename, data = read_upload()
        _, result = run(data)
    except (UploadError, InvalidImageError) as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(filename=filename, **result)


@app.errorhandler(413)
def too_large(_):
    message = f"The file is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller image."
    if request.path.startswith("/api/"):
        return jsonify(error=message), 413
    return render_template("index.html", config=detector.config, error=message), 413


if __name__ == "__main__":
    # HOST=0.0.0.0 is set in Codespaces (.devcontainer) so the forwarded port can reach the app.
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=5000, debug=False)
