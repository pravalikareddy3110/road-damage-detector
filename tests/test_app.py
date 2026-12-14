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


# ---- confidence threshold (slider) ----

def post_with_threshold(client, url, threshold):
    path = PARITY_DIR / "India_000053.jpg"
    return client.post(url, data={"image": (io.BytesIO(path.read_bytes()), path.name), "threshold": threshold},
                       content_type="multipart/form-data")


def test_threshold_filters_shown_detections(client):
    low = post_with_threshold(client, "/api/predict", "10").get_json()
    high = post_with_threshold(client, "/api/predict", "90").get_json()
    assert low["threshold"] == 0.10 and high["threshold"] == 0.90
    assert low["detections"] == high["detections"]            # the model output does not change...
    assert all(d["score"] >= 0.10 for d in low["shown"])       # ...only which boxes count as shown
    assert all(d["score"] >= 0.90 for d in high["shown"])
    assert len(low["shown"]) >= len(high["shown"])


def test_default_threshold_is_50_percent(client):
    body = post(client, "/api/predict", (PARITY_DIR / "India_000053.jpg").read_bytes(), "a.jpg").get_json()
    assert body["threshold"] == 0.5


@pytest.mark.parametrize("bad", ["abc", "200", "-5", "nan", "4", "96"])
def test_invalid_threshold_gives_message(client, bad):
    r = post_with_threshold(client, "/predict", bad)
    assert r.status_code == 400 and b"confidence threshold must be a number from 5 to 95" in r.data
    assert post_with_threshold(client, "/api/predict", bad).status_code == 400


def test_result_page_has_live_slider(client):
    r = post_with_threshold(client, "/predict", "30")
    html = r.data.decode()
    assert r.status_code == 200
    assert 'type="range"' in html and 'value="30"' in html
    assert html.count("data-score=") >= 2                      # candidates carry scores for live filtering
    assert 'href="/?threshold=30"' in html                     # "Try another photo" keeps the setting


def test_upload_form_remembers_threshold(client):
    assert b'value="30"' in client.get("/?threshold=30").data
    assert b'value="50"' in client.get("/?threshold=oops").data  # bad value falls back to the default


def test_result_page_has_working_controls(client):
    """The widgets app.js drives must be in the page: type filters, reset, labels switch, download."""
    html = post_with_threshold(client, "/predict", "30").data.decode()
    assert html.count('data-filter="') == 4 and 'aria-pressed="true"' in html
    assert "data-reset" in html and 'id="all-labels"' in html and "data-download" in html
    assert html.count("data-box=") == html.count('class="box')    # every box carries its pixel coordinates


def test_upload_page_has_remove_button_and_dark_theme(client):
    html = client.get("/").data.decode()
    assert 'id="clear"' in html and 'id="client-error"' in html
    assert '<meta name="color-scheme" content="dark">' in html


# ---- the walkthrough of the model's stages, sample photos, landing page ----

def test_explain_gives_the_same_detections_as_predict():
    """The web page runs the model stage by stage; it must find exactly what predict() finds."""
    from app import detector
    image = detector.load_image((PARITY_DIR / "India_000053.jpg").read_bytes())
    plain, staged = detector.predict(image, 0.3), detector.explain(image, 0.3)
    assert staged["detections"] == plain["detections"] and staged["shown"] == plain["shown"]
    ex = staged["explain"]
    assert ex["n_proposals"] > 0 and 0 < len(ex["proposals"]) <= 150
    assert set(ex["stage_ms"]) == {"prepare", "backbone", "proposals", "classify", "finish"}
    assert all(ex[k].startswith("data:image/jpeg;base64,") for k in ("input_view", "heatmap", "objectness"))
    assert len(ex["channels"]) == 12


def test_result_page_shows_every_stage_and_3d_view(client):
    html = post_with_threshold(client, "/predict", "30").data.decode()
    assert "What happened to your photo" in html and html.count('class="layer') == 6
    assert html.count('class="step"') == 6 and "data-terrain" in html
    assert html.count('class="fb') == html.count('class="box')   # final layer has one box per candidate


def test_landing_page_has_walkthrough_and_samples(client):
    html = client.get("/").data.decode()
    assert "Six things happen to every photo" in html and html.count('class="layer') == 6
    assert html.count("data-sample=") == 4 and "CC BY-SA 2.0" in html


def test_sample_photos_are_served_and_nothing_else(client):
    r = client.get("/samples/unseen1_bengaluru_potholes.jpg?thumb=1")
    assert r.status_code == 200 and r.mimetype == "image/jpeg"
    assert Image.open(io.BytesIO(r.data)).width <= 480
    assert client.get("/samples/unseen1_bengaluru_potholes.jpg").status_code == 200
    assert client.get("/samples/model.pth").status_code == 404
    assert client.get("/samples/..%2Fapp.py").status_code == 404


def test_large_photo_is_embedded_full_size_only_once(client):
    """The stage layers and 3D view use a smaller copy, so a phone photo does not make a huge page."""
    buf = io.BytesIO()
    Image.open(PARITY_DIR / "India_000053.jpg").resize((4000, 3000)).save(buf, format="JPEG", quality=90)
    r = post(client, "/predict", buf.getvalue(), "big.jpg")
    html = r.data.decode()
    full = html.split('id="photo"')[0].rsplit('src="', 1)[1].split('"')[0]   # the main photo's data URL
    assert r.status_code == 200 and html.count(full) == 1
    assert len(r.data) < 6_000_000


def test_shared_result_link_goes_to_upload_form(client):
    """Someone opening a copied /predict link gets the upload form, not 405."""
    r = client.get("/predict")
    assert r.status_code == 302 and r.headers["Location"].endswith("/#try")
