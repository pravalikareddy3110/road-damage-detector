"""Build the Milestone 3 PDF from the evidence files.

Usage:  python report/build_report.py
Reads model/config.json and evidence/*.json, writes report/Milestone3_report.html,
then prints it to report/Milestone3_report.pdf with headless Edge or Chrome.
"""

import base64
import html
import io
import json
import subprocess
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence"
OUT = ROOT / "report"
REPO_URL = "https://github.com/pravalikareddy3110/road-damage-detector"

cfg = json.loads((ROOT / "model" / "config.json").read_text())
parity = json.loads((EV / "parity_results.json").read_text())
timing = json.loads((EV / "timing.json").read_text())
unseen = json.loads((EV / "unseen_results.json").read_text())
invalid = json.loads((EV / "invalid_results.json").read_text())
history = json.loads((EV / "training_history.json").read_text())
tests = (EV / "pytest_output.txt").read_text().strip().splitlines()[-1].strip("= ")


def img(path: Path, width: int = 900, crop_h: int | None = None) -> str:
    im = Image.open(path).convert("RGB")
    if crop_h and im.height > crop_h:
        im = im.crop((0, 0, im.width, crop_h))
    im.thumbnail((width, 4000))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def esc(x) -> str:
    return html.escape(str(x))


best = max(history, key=lambda h: h["val_map50"])
parity_rows = "".join(
    f"<tr><td>{esc(r['image'])}</td><td>{r['rank']}</td><td>{esc(r['class'])}</td><td>{r['notebook']}</td>"
    f"<td>{r['app']}</td><td>{r['|diff|']}</td><td class='{'ok' if r['match@3dp'] == 'OK' else 'bad'}'>{r['match@3dp']}</td></tr>"
    for r in parity if r["rank"] <= 3
)
parity_pass = all(r["match@3dp"] == "OK" for r in parity)
max_diff = max(float(r["|diff|"]) for r in parity)

sources = {
    "unseen1_bengaluru_potholes.jpg": "Bengaluru, India (CC0)",
    "unseen2_montreal_pothole.jpg": "Montréal, Canada (public domain)",
    "unseen3_croatia_cracked_road.jpg": "Mužilovčica, Croatia (CC BY-SA 4.0)",
    "unseen4_northern_ireland_damaged_road.jpg": "Co. Tyrone, N. Ireland (CC BY-SA 2.0)",
}
unseen_cells = "".join(
    f"<figure><img src='{img(EV / 'unseen' / u['file'], 420)}'><figcaption><b>{esc(sources.get(u['file'], u['file']))}</b><br>"
    + (", ".join(f"{esc(l.split(' - ')[1])} {s:.2f}" for l, s in u["shown"][:3]) + (" …" if u["n_shown"] > 3 else "")
       if u["shown"] else f"No box ≥ {cfg['display_score_threshold']:.2f} (top: {esc(u['top'][0].split(' - ')[1])} {u['top'][1]:.2f})" if u["top"] else "No detections")
    + f"</figcaption></figure>"
    for u in unseen
)
ums = [u["inference_ms"] / 1000 for u in unseen]
ut = f"in the app the four unseen photos took {min(ums):.1f}–{max(ums):.1f} s each"
invalid_rows = "".join(
    f"<tr><td>{esc(i['case'])}</td><td>{i['status']}</td><td>“{esc(i['message'])}”</td><td>{'yes' if i['server_still_up'] else 'NO'}</td></tr>"
    for i in invalid
)
ap = cfg.get("val_ap_per_class", {})
ap_text = ", ".join(f"{k.split(' - ')[0]} {v:.3f}" for k, v in ap.items())

DIAGRAM = """
<svg viewBox="0 0 760 200" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial" font-size="12">
 <defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#444"/></marker></defs>
 <g fill="#fff" stroke="#2b4a7a" stroke-width="1.5">
  <rect x="5" y="30" width="150" height="120" rx="8"/><rect x="200" y="30" width="170" height="120" rx="8"/>
  <rect x="415" y="30" width="170" height="120" rx="8"/><rect x="630" y="30" width="125" height="120" rx="8"/>
 </g>
 <g font-weight="700" text-anchor="middle" fill="#1d2430">
  <text x="80" y="52">Browser</text><text x="285" y="52">Flask routes</text><text x="500" y="52">Inference module</text><text x="692" y="52">Model files</text>
 </g>
 <g text-anchor="middle" fill="#555" font-size="11">
  <text x="80" y="72">templates/*.html</text><text x="80" y="92">landing + upload (GET /)</text><text x="80" y="108">result: boxes, scores,</text><text x="80" y="122">6 stage layers, 3D view,</text><text x="80" y="136">live threshold slider</text>
  <text x="285" y="72">app.py</text><text x="285" y="92">GET / · POST /predict</text><text x="285" y="108">POST /api/predict (JSON)</text><text x="285" y="122">checks file + threshold</text><text x="285" y="136">400 + message · /samples</text>
  <text x="500" y="72">inference.py</text><text x="500" y="92">load_image: decode, EXIF, RGB</text><text x="500" y="108">predict: to_tensor → model</text><text x="500" y="122">explain: same, stage by stage</text><text x="500" y="136">model loaded once at start</text>
  <text x="692" y="72">model/</text><text x="692" y="92">model.pth (weights)</text><text x="692" y="108">config.json (labels,</text><text x="692" y="122">thresholds, versions)</text>
 </g>
 <g stroke="#444" stroke-width="1.5" marker-end="url(#a)"><line x1="157" y1="90" x2="197" y2="90"/><line x1="372" y1="90" x2="412" y2="90"/><line x1="587" y1="90" x2="627" y2="90"/></g>
 <text x="177" y="82" font-size="10" text-anchor="middle" fill="#444">HTTP</text>
 <text x="380" y="180" text-anchor="middle" fill="#555" font-size="11">Request: image upload → validated → tensor → Faster R-CNN on CPU → boxes, labels, scores → rendered HTML</text>
</svg>"""

EXPORT_CODE = """cpu_model = copy.deepcopy(model).to("cpu").eval()          # best checkpoint (highest val mAP@50)
torch.save(cpu_model.state_dict(), f"{OUT_DIR}/model.pth")  # weights only, no pickled code
config = {"architecture": "fasterrcnn_mobilenet_v3_large_fpn", "num_classes": 5,
          "class_names": {"1": "D00 - Longitudinal Crack", ...}, "rdd_codes": CLASS_MAP,
          "preprocessing": "PIL .convert('RGB') -> to_tensor; resize/normalise inside model",
          "model_transform": {...}, "box_score_thresh": 0.05, "detections_per_img": 100,
          "display_score_threshold": 0.5, "torch_version": torch.__version__,
          "torchvision_version": torchvision.__version__, "val_map50": ..., "czech_map50": ...}
json.dump(config, open(f"{OUT_DIR}/config.json", "w"), indent=2)
# parity: 3 validation images through the CPU model -> parity_notebook.json + parity_images/"""

page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Milestone 3 – Road Damage Detector</title>
<style>
@page {{ size: A4; margin: 15mm 15mm 14mm 15mm; }}
body {{ font-family: 'Segoe UI', Arial, sans-serif; font-size: 10pt; color: #1d2430; line-height: 1.38; margin: 0; }}
h1 {{ font-size: 17pt; margin: 0 0 2px; }} .sub {{ color: #555; margin: 0 0 10px; font-size: 9.5pt; }}
h2 {{ font-size: 12.5pt; margin: 14px 0 5px; border-bottom: 1.5px solid #2b4a7a; padding-bottom: 2px; color: #2b4a7a; }}
h3 {{ font-size: 10.5pt; margin: 9px 0 3px; }}
p {{ margin: 4px 0; }} ul {{ margin: 3px 0; padding-left: 18px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.8pt; margin: 4px 0; }}
th, td {{ border: 1px solid #cfd5de; padding: 3px 6px; text-align: left; vertical-align: top; }}
th {{ background: #eef2f7; }} td.ok {{ color: #067647; font-weight: 700; }} td.bad {{ color: #b42318; font-weight: 700; }}
pre {{ background: #f5f7fa; border: 1px solid #dde1e7; padding: 6px 8px; font-size: 7.8pt; white-space: pre-wrap; margin: 4px 0; }}
code {{ font-family: Consolas, monospace; font-size: 8.6pt; }}
.shots img {{ border: 1px solid #cfd5de; }} .shots figure {{ text-align: center; }}
.unseen {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }}
figure {{ margin: 0; }} figure img {{ width: 100%; height: 140px; object-fit: cover; border: 1px solid #cfd5de; }} .shots {{ display: flex; gap: 10px; align-items: flex-start; }} .shots figure {{ flex: 1; }} .shots figure img {{ height: auto; }} figcaption {{ font-size: 8pt; color: #333; }}
.cap {{ font-size: 8.5pt; color: #555; margin-top: 2px; }}
.pb {{ break-before: page; }} .keep {{ break-inside: avoid; }}
</style></head><body>
<h1>Milestone 3: The application and its testing</h1>
<p class="sub">Road damage detection on RDD2022 · Faster R-CNN MobileNetV3-Large-FPN · Pravalika Reddy Kotla · GitHub: <a href="{REPO_URL}">{REPO_URL}</a></p>

<h2>1. The export</h2>
<p>The Milestone 2 weights only lived in Colab's temporary <code>/content</code> folder and were lost when the runtime was recycled. The model was therefore retrained in the revised Milestone 2 notebook, <code>colab/Milestone2_revised.ipynb</code>, which also fixes the Milestone 2 feedback.
It uses the same recipe (COCO-pretrained, SGD, 5 epochs at lr 0.005 then 5 at lr 0.001) on a new <b>70/15/15 India train/validation/test split</b> ({cfg['split_sizes']['train']:,} / {cfg['split_sizes']['val']:,} / {cfg['split_sizes']['test']:,} images, seed 42). The split is made by near-duplicate group (perceptual hash), so near-identical photos never sit on both sides.
Two configurations were compared on validation, without and with horizontal-flip augmentation. The app uses the better one (<b>{esc(cfg['configuration'])}</b>, best epoch {best['epoch']}).
The notebook saves a checkpoint to Google Drive after every epoch and keeps the epoch with the best validation mAP@50.
Validation results: mAP@50 <b>{cfg['val_map50']:.3f}</b> (the simple baseline rule scores {cfg['baseline_val_map50']:.3f}), mAP@50:95 {cfg['val_map']:.3f}; per class AP {esc(ap_text)}. Czech cross-country set: mAP@50 {cfg['czech_map50']:.3f}.
The India test split is <b>not</b> used here. It is kept for the final report.</p>
<table><tr><th>Artefact leaving Colab</th><th>What it is and why the app needs it</th></tr>
<tr><td><code>model.pth</code> (≈{(ROOT / 'model' / 'model.pth').stat().st_size / 1e6:.0f} MB)</td><td><code>state_dict</code> of the best checkpoint. It holds only the weights, no pickled code, and is loaded with <code>weights_only=True</code>.</td></tr>
<tr><td><code>config.json</code></td><td>Architecture name, number of classes, class labels (RDD code → name), preprocessing, the model's internal resize/normalise settings, score threshold (0.05), detections per image (100), the display threshold used by the app ({cfg['display_score_threshold']}), torch/torchvision versions ({cfg['torch_version']} / {cfg['torchvision_version']}) and the validation metrics shown on the page.</td></tr>
<tr><td><code>parity_notebook.json</code>, <code>parity_images/</code></td><td>Three validation images and the notebook's top-5 detections for each, computed on CPU. These are the reference for the parity check.</td></tr>
<tr><td><code>training_history.json</code>, <code>training_curves.png</code>, <code>experiments.csv</code>, <code>split.json</code></td><td>Per-epoch loss and validation mAP, the configuration table, and the file names in each split, so the split can be reproduced exactly.</td></tr></table>
<pre>{esc(EXPORT_CODE)}</pre>
<p>The app rebuilds the network without downloading anything (<code>inference.build_model</code>: MobileNetV3 backbone with frozen batch-norm, 3-level FPN, the same anchors) and loads <code>model.pth</code> with <code>strict=True</code>. That fails loudly if a single layer differs.
<code>scripts/check_architecture.py</code> confirms that this rebuild gives bit-identical outputs to torchvision's own builder.</p>

<h2>2. The design</h2>
{DIAGRAM}
<p>The routes in <b>app.py</b> deal only with HTTP: they read the upload and the threshold, reject bad input with a message and HTTP 400 (or 413 if the file is too large), and render a template.
All PyTorch code lives in <b>inference.py</b>. <code>RoadDamageDetector</code> is created once when the server starts, so the 75 MB model is not reloaded on every request.
Its <code>load_image</code> decodes and verifies the file, applies EXIF rotation (phone photos) and converts to RGB. <code>predict</code> applies the same <code>to_tensor</code> as in training and returns every detection with its class and score.
<code>explain</code>, used by the result page, runs the same model one stage at a time (resize and normalise, backbone, region proposals, detection head, post-processing), exactly as torchvision's own forward pass does, and keeps what each stage produced. A test checks that it returns exactly the same detections as <code>predict</code>; on this laptop it takes {timing['web_page_explain_ms_mean'] / 1000:.2f} s per photo, against {timing['end_to_end_ms_mean'] / 1000:.2f} s for <code>predict</code>.
The <b>model/</b> folder holds only data files. Swapping in a retrained model means replacing two files, with no code change. The <code>/api/predict</code> route returns the same prediction as JSON and is used by the test scripts.</p>

<h2>3. The interface</h2>
<div class="shots">
 <figure><img src="{img(EV / 'screenshot_home.png', 1000)}"><figcaption>Landing page: a road drawn in CSS 3D with moving lane markings and detections rising off the surface.</figcaption></figure>
 <figure><img src="{img(EV / 'screenshot_upload.png', 1000)}"><figcaption>Upload: checks type and size before sending, threshold slider, and four credited sample photos that run with one click.</figcaption></figure>
</div>
<div class="shots">
 <figure><img src="{img(EV / 'screenshot_pipeline.png', 1000)}"><figcaption>Result, "What happened to your photo": the six real layers stacked in 3D; here step 4, the RPN objectness map with the top 150 of 1,000 proposals.</figcaption></figure>
 <figure><img src="{img(EV / 'screenshot_3d.png', 1000)}"><figcaption>Result, 3D view: every detection shown stands up from the photo, taller when more confident; it orbits and follows the slider.</figcaption></figure>
</div>
<p>Both pages are long, dark and animated. The <b>landing page</b> explains the system with the model's real outputs for a sample photo (saved by <code>scripts/make_demo.py</code>), describes the four damage types with their validation AP, and holds the upload form.
The <b>result page</b> opens with the <b>prediction</b> (damage found or not, how many regions, a gauge of the top confidence, and the time each stage took). It then walks through what happened to <i>this</i> photo: the photo, the normalised and padded tensor the network received, a map of how strongly the backbone's features respond (labelled as such: it is not a damage map), the RPN's objectness map with its proposals, the scored candidates, and the final boxes. The layers stack in CSS 3D and change as the user scrolls; they can be dragged or spread apart. A <b>3D view</b> follows, then the boxes on the photo and the list with each region's <b>confidence</b> as a percentage and a bar.
A <b>confidence-threshold slider</b> (5–95%, default {cfg['display_score_threshold']:.0%}) decides which detections are drawn. It can be set before uploading, and on the result page moving it re-filters the boxes, the list, the verdict and the per-class counts at once, without running the model again (every candidate is already in the page with its score). The server also checks the value, so a bad one gives a message, not a crash.
Buttons for each damage type hide or show that type; clicking a box or a row (or pressing Enter on a row) highlights it on both sides; <i>Reset</i> returns to the default; and <i>Download image</i> saves the photo with the boxes currently shown, at full resolution.
The upload form checks type and size in the browser before sending (the server checks again), and <i>Detect damage</i> stays disabled until a valid photo is chosen.
If no detection passes, the page says so and still reports the strongest candidate, so the user can see how close it came.
Every page ends with an <b>honest statement</b>: this is a prototype to help a person prioritise which photos to look at, not a safety or maintenance tool. It was trained only on Indian roads, has validation mAP@50 of {cfg['val_map50']:.2f}, misses transverse cracks, and does much worse on other countries' roads.</p>

<h2>4. Testing evidence</h2>
<h3>4.1 Parity check: notebook vs application ({'PASSED' if parity_pass else 'FAILED'})</h3>
<p>The same three validation images went through the model in Colab (on CPU) and through the running Flask app (<code>scripts/parity_check.py</code>, via <code>/api/predict</code>).
For a detector the “probabilities” are the per-box class scores. The table shows the top three boxes per image (the script compares the top five). Every score agrees to three decimal places, and the largest difference across all {len(parity)} compared scores is {max_diff:.1e}.</p>
<table><tr><th>Image</th><th>Rank</th><th>Class</th><th>Notebook score</th><th>App score</th><th>|diff|</th><th>Match @3 dp</th></tr>{parity_rows}</table>

<div class="keep"><h3>4.2 Unseen inputs (not from RDD2022)</h3><p>Four Creative Commons road photos from Wikimedia Commons, from four countries (sources in <code>unseen_inputs/SOURCES.md</code>). Boxes shown are those with confidence ≥ {cfg['display_score_threshold']}.</p>
<div class="unseen">{unseen_cells}</div>
<p class="cap" id="unseen-comment">UNSEEN_COMMENT</p></div>

<div class="keep"><h3>4.3 Invalid inputs handled with a message, not a crash</h3>
<table><tr><th>Input</th><th>HTTP status</th><th>Message shown to the user</th><th>Server still up</th></tr>{invalid_rows}</table>
<p>The wrong-type, empty, corrupt, no-file and bad-threshold cases are also automated in <code>tests/test_app.py</code>, along with valid JPG/PNG uploads and the slider (pytest: <i>{esc(tests)}</i>). The HTML page shows the same message in a red box above the upload form.</p></div>

<div class="keep"><h3>4.4 Time for one prediction on my laptop's CPU</h3>
<table><tr><th>CPU</th><th>Threads</th><th>Image</th><th>Model forward pass</th><th>End-to-end (decode + predict)</th><th>Model load (once)</th></tr>
<tr><td>{esc(timing['cpu'])}</td><td>{timing['torch_threads']}</td><td>{timing['image_size'][0]}×{timing['image_size'][1]}</td>
<td><b>{timing['forward_ms_mean'] / 1000:.2f} s</b> ± {timing['forward_ms_std'] / 1000:.2f} (mean of {timing['runs']}, after 1 warm-up)</td>
<td>{timing['end_to_end_ms_mean'] / 1000:.2f} s (min {timing['end_to_end_ms_min'] / 1000:.2f}, max {timing['end_to_end_ms_max'] / 1000:.2f})</td><td>{timing['model_load_seconds']:.1f} s</td></tr></table>
<p>PyTorch {esc(timing['torch_version'])}, measured with <code>scripts/time_inference.py</code>. About one second per photo is fine for a tool where someone uploads one photo at a time, but far too slow for live dash-cam video. The model upsamples every image to 800 px on its shorter side, which dominates the cost, so larger photos take longer: {ut} (the laptop's speed also varies between runs).</p></div>

<div class="keep"><h2>5. How to run it</h2>
<h3>5.1 On a laptop (Windows, PowerShell)</h3>
<pre>git lfs install
git clone {REPO_URL}.git
cd road-damage-detector
python -m venv .venv
.venv\\Scripts\\Activate.ps1                     # if blocked: Set-ExecutionPolicy -Scope Process Bypass
                                               # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python app.py                                  # then open http://127.0.0.1:5000

# testing, in a second terminal with the app running
python scripts/parity_check.py
python scripts/time_inference.py
python -m pytest -v</pre></div>
<div class="keep"><h3>5.2 In GitHub Codespaces (nothing to install)</h3>
<p>The repository includes a dev container (<code>.devcontainer/devcontainer.json</code>). It uses a Python 3.12 image with Git LFS, pulls <code>model.pth</code>,
installs the CPU-only requirements, and starts the app, which listens on 0.0.0.0 so the forwarded port can reach it.</p>
<ol style="margin:3px 0; padding-left:18px">
<li>On the GitHub page, click <b>Open in GitHub Codespaces</b> in the README (or <b>Code → Codespaces → Create codespace on main</b>).</li>
<li>Wait for the first setup (about 3–5 minutes: PyTorch install and model download). If asked, click <b>Trust Folder &amp; Continue</b>.</li>
<li>The app starts by itself in the terminal (<code>python app.py</code>). When port 5000 appears, click <b>Open in Browser</b>, or use the globe icon in the <b>Ports</b> tab.</li>
<li>Upload a JPG or PNG road photo. Run the tests in a second terminal with <code>python -m pytest -v</code>.</li>
</ol>
<p>CODESPACE_CHECK</p></div>
</body></html>"""

comment_file = EV / "unseen_comment.txt"
cs = EV / "codespace_check.txt"
page = page.replace("CODESPACE_CHECK", esc(cs.read_text().strip()) if cs.exists() else "")
page = page.replace("UNSEEN_COMMENT", esc(comment_file.read_text().strip()) if comment_file.exists() else "")
OUT.mkdir(exist_ok=True)
html_path = OUT / "Milestone3_report.html"
html_path.write_text(page, encoding="utf-8")

for browser in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Google\Chrome\Application\chrome.exe"]:
    if Path(browser).exists():
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={OUT / 'Milestone3_report.pdf'}", html_path.as_uri()], check=True, timeout=120)
        break
print("wrote", OUT / "Milestone3_report.pdf")
