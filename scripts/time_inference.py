"""Time one prediction on this laptop's CPU (model forward pass only, and end-to-end).

Also times explain(), the stage-by-stage run the web result page uses (same model, plus the
pictures of each stage).

Usage:  python scripts/time_inference.py [image_path] [runs]
"""

import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference import MODEL_DIR, RoadDamageDetector  # noqa: E402

image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else next((MODEL_DIR / "parity_images").glob("*.jpg"))
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 10

t0 = time.perf_counter()
detector = RoadDamageDetector()
load_s = time.perf_counter() - t0
data = image_path.read_bytes()

detector.predict(detector.load_image(data))  # warm-up, not counted
model_ms, total_ms = [], []
for _ in range(runs):
    t = time.perf_counter()
    result = detector.predict(detector.load_image(data))
    total_ms.append((time.perf_counter() - t) * 1000)
    model_ms.append(result["inference_ms"])

explain_ms = []
for _ in range(runs):
    t = time.perf_counter()
    detector.explain(detector.load_image(data))
    explain_ms.append((time.perf_counter() - t) * 1000)


def cpu_name() -> str:
    if platform.system() == "Windows":
        import subprocess
        return subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                              capture_output=True, text=True).stdout.strip()
    return platform.processor()


summary = {
    "cpu": cpu_name(),
    "torch_threads": torch.get_num_threads(),
    "torch_version": torch.__version__,
    "image": image_path.name,
    "image_size": result["image_size"],
    "model_load_seconds": round(load_s, 2),
    "runs": runs,
    "forward_ms_mean": round(statistics.mean(model_ms), 1),
    "forward_ms_std": round(statistics.stdev(model_ms), 1),
    "end_to_end_ms_mean": round(statistics.mean(total_ms), 1),
    "end_to_end_ms_min": round(min(total_ms), 1),
    "end_to_end_ms_max": round(max(total_ms), 1),
    "web_page_explain_ms_mean": round(statistics.mean(explain_ms), 1),
    "web_page_explain_ms_std": round(statistics.stdev(explain_ms), 1),
}
print(json.dumps(summary, indent=2))
(ROOT / "evidence").mkdir(exist_ok=True)
(ROOT / "evidence" / "timing.json").write_text(json.dumps(summary, indent=2))
