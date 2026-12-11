"""Save the model's real stage outputs for one sample photo, for the landing page's walkthrough.

    python scripts/make_demo.py

Writes static/demo/: the photo, the network's input, the feature-strength map, the RPN objectness map,
12 feature channels and demo.json (proposals, detections, sizes, stage times). Re-run it after
replacing model/model.pth so the landing page keeps showing this model's real outputs.
"""

import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference import RoadDamageDetector  # noqa: E402

SAMPLE = ROOT / "unseen_inputs" / "unseen4_northern_ireland_damaged_road.jpg"
OUT = ROOT / "static" / "demo"


def save(data_url: str, name: str) -> str:
    (OUT / name).write_bytes(base64.b64decode(data_url.split(",", 1)[1]))
    return name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    detector = RoadDamageDetector()
    image = detector.load_image(SAMPLE.read_bytes())
    detector.predict(image)  # warm-up, so the saved stage times are typical
    result = detector.explain(image, 0.5)
    ex = result.pop("explain")

    photo = image.copy()
    photo.thumbnail((960, 960))
    photo.save(OUT / "photo.jpg", quality=86)
    demo = {
        "source": SAMPLE.name,
        "image_size": result["image_size"],
        "threshold": 0.5,
        "detections": result["detections"],
        "stage_ms": ex["stage_ms"],
        "resized": ex["resized"],
        "padded": ex["padded"],
        "feature_maps": ex["feature_maps"],
        "n_proposals": ex["n_proposals"],
        "proposals": ex["proposals"],
        "files": {
            "photo": "photo.jpg",
            "input": save(ex["input_view"], "input.jpg"),
            "heat": save(ex["heatmap"], "heat.jpg"),
            "obj": save(ex["objectness"], "obj.jpg"),
            "channels": [save(url, f"channel{i}.jpg") for i, url in enumerate(ex["channels"])],
        },
    }
    (OUT / "demo.json").write_text(json.dumps(demo, indent=1), encoding="utf-8")
    print(f"Wrote {OUT}: {len(result['detections'])} candidates, {ex['n_proposals']} proposals")


if __name__ == "__main__":
    main()
