"""Automated checks of the Flask app, including invalid inputs.

Run with:  python -m pytest -v
"""

import io
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import app  # noqa: E402
from inference import MODEL_DIR  # noqa: E402

PARITY_DIR = MODEL_DIR / "parity_images"


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def post(client, url, data: bytes, filename: str):
    return client.post(url, data={"image": (io.BytesIO(data), filename)}, content_type="multipart/form-data")


def test_home_page_loads(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Upload a road photo" in r.data


def test_valid_image_returns_prediction(client):
    path = next(PARITY_DIR.glob("*.jpg"))
    r = post(client, "/api/predict", path.read_bytes(), path.name)
    body = r.get_json()
    assert r.status_code == 200
    assert {"detections", "shown", "damage_found", "inference_ms"} <= body.keys()
    assert all(0.0 <= d["score"] <= 1.0 for d in body["detections"])


def test_result_page_renders(client):
    path = next(PARITY_DIR.glob("*.jpg"))
    r = post(client, "/predict", path.read_bytes(), path.name)
    assert r.status_code == 200
    assert b"Detections (confidence" in r.data and b"What this system is for" in r.data
    assert b'class="box"' in r.data  # parity images all contain a box above the threshold


def test_png_is_accepted(client):
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), "grey").save(buf, format="PNG")
    assert post(client, "/api/predict", buf.getvalue(), "grey.png").status_code == 200


@pytest.mark.parametrize("data,filename,message", [
    (b"hello, I am not an image", "notes.txt", b"not supported"),       # wrong file type
    (b"", "empty.jpg", b"empty"),                                       # empty file
    (b"\xff\xd8 definitely not a real jpeg", "fake.jpg", b"not a readable"),  # corrupt / renamed file
])
def test_invalid_inputs_give_message_not_crash(client, data, filename, message):
    r = post(client, "/predict", data, filename)
    assert r.status_code == 400
    assert message in r.data


def test_no_file_selected(client):
    r = client.post("/predict", data={}, content_type="multipart/form-data")
    assert r.status_code == 400 and b"No file was selected" in r.data
