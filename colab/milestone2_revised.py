# %% [markdown]
# # Road damage detection on RDD2022: Milestone 2 (revised) and model export
# **Task:** detect four kinds of road damage (D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole) in road photos.
# **Data:** RDD2022, India subset (7,706 labelled images); Czech subset kept as a cross-country check.
#
# This revision fixes the gaps in the first Milestone 2 notebook:
# - a 70/15/15 **train/validation/test** split, made **by near-duplicate group** so that near-identical photos cannot sit on both sides;
# - preprocessing and augmentation, each with a reason;
# - a real **baseline** (a simple rule), not just a shorter training run;
# - a training loop with **per-epoch validation, best-checkpoint saving and curves**;
# - **two fine-tuning configurations** in a table;
# - the **test set stays untouched**: it is defined and counted here, and only evaluated in the final report.
#
# The last section exports the best configuration for the Flask app (Milestone 3).
# Run on a **T4 GPU** runtime. Checkpoints go to Google Drive, so a disconnect loses at most one epoch: just run all again.

# %%
from google.colab import drive
drive.mount("/content/drive")

import os
OUT_DIR = "/content/drive/MyDrive/road_damage_m2_revised"
os.makedirs(OUT_DIR, exist_ok=True)
print("Saving to", OUT_DIR)

# %%
!pip install -q torchmetrics pycocotools imagehash

# %% [markdown]
# ## 1. Data loading and exploration

# %%
# Official RDD2022 release from figshare. The 13 GB zip stays in /content and is deleted after extraction.
import zipfile, shutil, requests

ROOT = "/content/RDD2022"; DATA = f"{ROOT}/Data"; ZIP = f"{ROOT}/RDD2022.zip"
os.makedirs(ROOT, exist_ok=True)
if not os.path.isdir(f"{DATA}/India/India/train"):
    if not (os.path.exists(ZIP) and zipfile.is_zipfile(ZIP)):
        print("Downloading RDD2022 (13 GB)...")
        with requests.get("https://api.figshare.com/v2/file/download/38030910", stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(ZIP, "wb") as f:
                for chunk in r.iter_content(8 * 1024 * 1024):
                    f.write(chunk)
    with zipfile.ZipFile(ZIP) as z:
        for c in ["India", "Czech"]:
            z.extract(f"RDD2022/{c}.zip", DATA)
    for c in ["India", "Czech"]:
        with zipfile.ZipFile(f"{DATA}/RDD2022/{c}.zip") as z:
            z.extractall(f"{DATA}/{c}")
    os.remove(ZIP)
print("Data ready:", sorted(os.listdir(DATA)))

# %%
import glob, json, random, time, copy, shutil
import xml.etree.ElementTree as ET
from collections import Counter
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.patches as patches
import torch, torchvision
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import to_tensor

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
CLASS_MAP = {"D00": 1, "D10": 2, "D20": 3, "D40": 4}
CLASS_NAMES = {1: "D00 - Longitudinal Crack", 2: "D10 - Transverse Crack", 3: "D20 - Alligator Crack", 4: "D40 - Pothole"}
NUM_CLASSES = 5   # 4 damage classes + background

def parse(xml_path):
    """Return (width, height, [(label_code, xmin, ymin, xmax, ymax), ...]) with every object kept."""
    root = ET.parse(xml_path).getroot()
    w, h = int(root.findtext("size/width")), int(root.findtext("size/height"))
    objs = []
    for o in root.findall("object"):
        bb = o.find("bndbox")
        objs.append((o.findtext("name"), *(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))))
    return w, h, objs

def create_records(country):
    img_dir = f"{DATA}/{country}/{country}/train/images"
    xml_dir = f"{DATA}/{country}/{country}/train/annotations"
    images = {os.path.basename(p): p for p in glob.glob(f"{img_dir}/**/*.jpg", recursive=True)}
    recs = []
    for x in sorted(glob.glob(f"{xml_dir}/**/*.xml", recursive=True)):
        name = os.path.basename(ET.parse(x).getroot().findtext("filename") or "")
        if name in images:
            w, h, objs = parse(x)
            recs.append({"image": images[name], "xml": x, "name": name, "w": w, "h": h, "objs": objs})
    return recs

india, czech = create_records("India"), create_records("Czech")
print(f"India: {len(india)} labelled images | Czech: {len(czech)} labelled images")
print("RDD2022's own India 'test' folder has no annotations, so it cannot be used for evaluation.")

# %%
# Sample images with their boxes
colours = {"D00": "#ff9f1c", "D10": "#2ec4b6", "D20": "#e71d36", "D40": "#7b2cbf"}
with_damage = [r for r in india if any(o[0] in CLASS_MAP for o in r["objs"])]
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
for ax, rec in zip(axes.flat, random.Random(1).sample(with_damage, 8)):
    ax.imshow(Image.open(rec["image"]))
    for code, x1, y1, x2, y2 in rec["objs"]:
        if code in CLASS_MAP:
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=2, ec=colours[code]))
            ax.text(x1, y1 - 4, code, color="white", fontsize=8, backgroundcolor=colours[code])
    ax.set_title(rec["name"], fontsize=9); ax.axis("off")
plt.suptitle("RDD2022 India: sample images with ground-truth boxes"); plt.tight_layout(); plt.show()

# %%
# Class distribution and quality checks
all_codes = Counter(o[0] for r in india for o in r["objs"])
used = {c: all_codes[c] for c in CLASS_MAP}
other = {c: n for c, n in all_codes.items() if c not in CLASS_MAP}
empty = sum(1 for r in india if not any(o[0] in CLASS_MAP for o in r["objs"]))
bad_boxes = sum(1 for r in india for o in r["objs"] if o[0] in CLASS_MAP and (o[3] <= o[1] or o[4] <= o[2]))
sizes = Counter((r["w"], r["h"]) for r in india)
areas = np.array([(o[3] - o[1]) * (o[4] - o[2]) / (r["w"] * r["h"]) for r in india for o in r["objs"] if o[0] in CLASS_MAP])

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].bar([CLASS_NAMES[CLASS_MAP[c]] for c in used], used.values(), color=[colours[c] for c in used])
ax[0].set_title("Objects per class (India)"); ax[0].tick_params(axis="x", rotation=15)
for i, v in enumerate(used.values()): ax[0].text(i, v, str(v), ha="center", va="bottom")
ax[1].hist(areas * 100, bins=50, color="#2563eb"); ax[1].set_title("Box area as % of image"); ax[1].set_xlabel("% of image area")
plt.tight_layout(); plt.show()

print("Quality problems found:")
print(f"  - {empty} of {len(india)} images ({empty / len(india):.0%}) contain none of the 4 classes (negatives).")
print(f"  - Severe class imbalance: D10 has only {used['D10']} objects vs {used['D40']} D40.")
print(f"  - Labels outside the 4 classes are ignored: {other}")
print(f"  - {bad_boxes} boxes with zero or negative width/height are dropped.")
print(f"  - Image sizes: {dict(sizes)}")
print(f"  - Median box covers {np.median(areas) * 100:.1f}% of the image; {np.mean(areas < 0.005):.0%} cover under 0.5% (very small, hard to detect).")
print("  - In Milestone 2 a few training batches gave a NaN loss; the training loop skips any non-finite loss.")

# %% [markdown]
# ## 2. Preprocessing and augmentation
#
# | Step | Where | Reason |
# |---|---|---|
# | Decode with PIL and `.convert("RGB")` | dataset | Some JPEGs are greyscale or CMYK; the model expects 3 channels. |
# | `to_tensor` (scale to 0–1) | dataset | The torchvision detector expects float tensors in [0, 1]. |
# | XML `xmin`/`ymin` − 1 | dataset | Pascal VOC coordinates are 1-based; the model uses 0-based pixels. |
# | Drop boxes with zero width/height and labels outside D00/D10/D20/D40 | dataset | Degenerate boxes give NaN losses; other codes are out of scope. |
# | Resize so the short side is 800 px (max 1333) | inside the model | Same scale as the COCO pre-training, so the pretrained features fit. |
# | Normalise with ImageNet mean/std | inside the model | Fixed constants from pre-training. **Nothing is fitted on our data**, so no statistics can leak from validation or test. |
# | **Augmentation: random horizontal flip, p = 0.5 (training only, config B)** | training dataset | Road damage looks the same mirrored, and it doubles the variety of crack orientations and positions. It is never applied to validation or test images. |
#
# No vertical flip or rotation: photos are taken from a car, so the horizon and the perspective always point the same way.

# %%
class RoadDamageDataset(Dataset):
    def __init__(self, records, train_flip=False):
        self.records, self.train_flip = records, train_flip
    def __len__(self):
        return len(self.records)
    def __getitem__(self, i):
        rec = self.records[i]
        image = to_tensor(Image.open(rec["image"]).convert("RGB"))
        boxes, labels = [], []
        for code, x1, y1, x2, y2 in rec["objs"]:
            if code in CLASS_MAP and x2 > x1 and y2 > y1:
                boxes.append([x1 - 1, y1 - 1, x2, y2]); labels.append(CLASS_MAP[code])
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor(labels, dtype=torch.int64)
        if self.train_flip and random.random() < 0.5:
            W = image.shape[-1]
            image = image.flip(-1)
            boxes = torch.stack([W - boxes[:, 2], boxes[:, 1], W - boxes[:, 0], boxes[:, 3]], dim=1)  # x1' = W - x2, x2' = W - x1
        return image, {"boxes": boxes, "labels": labels, "image_id": torch.tensor([i]),
                       "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
                       "iscrowd": torch.zeros((len(labels),), dtype=torch.int64)}

# Show that the flip moves the boxes correctly
demo = RoadDamageDataset([with_damage[0]])
orig_img, orig_t = demo[0]
demo.train_flip = True; random.seed(0)
while True:
    flip_img, flip_t = demo[0]
    if not torch.equal(flip_img, orig_img):
        break
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for a, (img, t, title) in zip(ax, [(orig_img, orig_t, "original"), (flip_img, flip_t, "horizontal flip (boxes follow)")]):
    a.imshow(img.permute(1, 2, 0))
    for x1, y1, x2, y2 in t["boxes"].tolist():
        a.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=2, ec="yellow"))
    a.set_title(title); a.axis("off")
plt.show()
random.seed(SEED)

# %% [markdown]
# ## 3. The split, and why it is correct for this data
#
# RDD2022 photos were taken from moving vehicles, so the same stretch of road can appear in several consecutive photos.
# A plain random split would put near-copies of a training photo into validation or test and inflate every score.
# So the split is made **by group**:
# 1. every image gets a 64-bit perceptual hash (pHash);
# 2. images whose hashes differ by at most `MAX_HAMMING` bits are joined into the same group (union-find);
# 3. whole groups are assigned to train / validation / test (70 / 15 / 15 %, seed 42).
#
# There are no time stamps or GPS tags, so there is no chronological or location grouping to use instead.
# The Czech images (another country) stay a separate cross-country check.
# No scaling statistics are fitted, so there is nothing to fit on the training split only.

# %%
import imagehash
t0 = time.time()
hashes = np.array([int(str(imagehash.phash(Image.open(r["image"]))), 16) for r in india], dtype=np.uint64)
print(f"Hashed {len(hashes)} images in {time.time() - t0:.0f} s")

def popcount64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)

MAX_HAMMING = 6
parent = list(range(len(hashes)))
def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]; a = parent[a]
    return a
pairs = 0
for i in range(len(hashes) - 1):
    d = popcount64(hashes[i + 1:] ^ hashes[i])
    for j in np.nonzero(d <= MAX_HAMMING)[0] + i + 1:
        pairs += 1
        ra, rb = find(i), find(int(j))
        if ra != rb:
            parent[rb] = ra
groups = np.array([find(i) for i in range(len(hashes))])
gsize = Counter(groups)
print(f"Near-duplicate pairs (pHash distance <= {MAX_HAMMING}): {pairs}")
print(f"Groups: {len(gsize)} | images in a group of 2+: {sum(n for n in gsize.values() if n > 1)} | largest group: {max(gsize.values())}")

# %%
# Assign whole groups to the splits
rng = np.random.default_rng(SEED)
group_ids = np.array(sorted(gsize)); rng.shuffle(group_ids)
target = {"train": 0.70, "val": 0.15, "test": 0.15}
split_of_group, counts = {}, Counter()
for g in group_ids:   # fill val and test up to their share first, the rest goes to train
    for s in ("val", "test", "train"):
        if s == "train" or counts[s] + gsize[g] <= target[s] * len(india):
            split_of_group[g] = s; counts[s] += gsize[g]; break
split = np.array([split_of_group[g] for g in groups])
idx = {s: np.nonzero(split == s)[0].tolist() for s in ("train", "val", "test")}

# Leakage check: no near-duplicate pair crosses splits
cross = 0
for i in range(len(hashes) - 1):
    d = popcount64(hashes[i + 1:] ^ hashes[i])
    cross += int(np.sum((d <= MAX_HAMMING) & (split[i + 1:] != split[i])))
print("Near-duplicate pairs that cross splits:", cross)

rows = []
for s in ("train", "val", "test"):
    recs = [india[i] for i in idx[s]]
    c = Counter(o[0] for r in recs for o in r["objs"] if o[0] in CLASS_MAP)
    rows.append({"split": s, "images": len(recs), "share": f"{len(recs) / len(india):.1%}",
                 "with damage": sum(1 for r in recs if any(o[0] in CLASS_MAP for o in r["objs"])), **{k: c[k] for k in CLASS_MAP}})
split_table = pd.DataFrame(rows).set_index("split"); display(split_table)
json.dump({s: [india[i]["name"] for i in idx[s]] for s in idx}, open(f"{OUT_DIR}/split.json", "w"))
print("Split saved to split.json. The test images are not loaded again in this notebook.")

# %%
train_recs = [india[i] for i in idx["train"]]
val_recs = [india[i] for i in idx["val"]]
test_recs = [india[i] for i in idx["test"]]   # untouched until the final evaluation
collate = lambda b: tuple(zip(*b))
val_loader = DataLoader(RoadDamageDataset(val_recs), batch_size=2, shuffle=False, collate_fn=collate, num_workers=2)
print(f"train {len(train_recs)} | val {len(val_recs)} | test {len(test_recs)} (untouched) | Czech {len(czech)}")

# %% [markdown]
# ## 4. Baseline: the simplest rule the model must beat
#
# **Rule:** for every image, predict one box per class at that class's *average* training box position,
# with a score equal to that class's share of training objects. It uses no image content at all,
# so it shows how much of the score comes from "damage is usually in the lower middle of the frame" alone.

# %%
from torchmetrics.detection.mean_ap import MeanAveragePrecision

def per_class(v):
    """Per-class AP as {'AP D00': ..}; classes absent from the ground truth are left out."""
    cls, ap = v["classes"].reshape(-1).tolist(), v["map_per_class"].reshape(-1).tolist()
    return {f"AP {CLASS_NAMES[int(c)][:3]}": a for c, a in zip(cls, ap) if a >= 0}

def norm_boxes(recs):
    out = {c: [] for c in CLASS_MAP}
    for r in recs:
        for code, x1, y1, x2, y2 in r["objs"]:
            if code in CLASS_MAP and x2 > x1 and y2 > y1:
                out[code].append([x1 / r["w"], y1 / r["h"], x2 / r["w"], y2 / r["h"]])
    return {c: np.array(v) for c, v in out.items()}

nb = norm_boxes(train_recs)
total = sum(len(v) for v in nb.values())
prior = {c: (nb[c].mean(0), len(nb[c]) / total) for c in CLASS_MAP}

metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)
for r in val_recs:
    scale = np.array([r["w"], r["h"], r["w"], r["h"]])
    pred = {"boxes": torch.tensor(np.array([prior[c][0] * scale for c in CLASS_MAP]), dtype=torch.float32),
            "scores": torch.tensor([prior[c][1] for c in CLASS_MAP], dtype=torch.float32),
            "labels": torch.tensor([CLASS_MAP[c] for c in CLASS_MAP])}
    gt = [(CLASS_MAP[o[0]], [o[1] - 1, o[2] - 1, o[3], o[4]]) for o in r["objs"] if o[0] in CLASS_MAP and o[3] > o[1] and o[4] > o[2]]
    metric.update([pred], [{"boxes": torch.tensor([g[1] for g in gt], dtype=torch.float32).reshape(-1, 4),
                            "labels": torch.tensor([g[0] for g in gt], dtype=torch.int64)}])
base = metric.compute()
baseline = {"val_map": base["map"].item(), "val_map50": base["map_50"].item(),
            **per_class(base)}
print(json.dumps({k: round(v, 4) for k, v in baseline.items()}, indent=1))

# %% [markdown]
# ## 5. The model
#
# **Faster R-CNN with a MobileNetV3-Large FPN backbone** (`torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn`).
# - *Backbone:* MobileNetV3-Large, a light CNN built for phones, so the app can run on a laptop CPU.
# - *FPN:* combines feature maps at several scales, which helps with both thin cracks and large potholes.
# - *Region proposal network:* proposes candidate boxes; the *RoI head* classifies each one and refines its box.
# - *Pretrained weights:* the whole detector is pretrained on **COCO** (everyday objects). It already knows edges, textures and "objectness".
#   Only the final box classifier is replaced, with a new 5-way layer (4 damage classes + background), trained from scratch.
#   The first backbone layers stay frozen (torchvision default: 3 trainable layers), which reduces overfitting on 5,000 images.

# %%
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda", "Switch the runtime to a T4 GPU (Runtime > Change runtime type)."

def build_model():
    m = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, NUM_CLASSES)
    return m.to(device)

m = build_model()
print(f"Parameters: {sum(p.numel() for p in m.parameters()):,}, trainable: {sum(p.numel() for p in m.parameters() if p.requires_grad):,}")
del m

# %% [markdown]
# ## 6. Training loop: validation every epoch, best checkpoint, curves

# %%
@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)
    for images, targets in loader:
        preds = model([im.to(device) for im in images])
        metric.update([{k: p[k].cpu() for k in ("boxes", "scores", "labels")} for p in preds],
                      [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets])
    return metric.compute()

def train_config(name, flip, schedule):
    """Train one configuration. Validates after every epoch, keeps the best epoch (val mAP@50) in Drive, and resumes after a disconnect."""
    cdir = f"{OUT_DIR}/{name}"; os.makedirs(cdir, exist_ok=True)
    torch.manual_seed(SEED); random.seed(SEED)
    model = build_model()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=schedule[0], momentum=0.9, weight_decay=0.0005)
    loader = DataLoader(RoadDamageDataset(train_recs, train_flip=flip), batch_size=2, shuffle=True, collate_fn=collate,
                        num_workers=2, generator=torch.Generator().manual_seed(SEED))
    hist, best, start = [], -1.0, 0
    if os.path.exists(f"{cdir}/last.pth"):
        ck = torch.load(f"{cdir}/last.pth", map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); hist, best, start = ck["hist"], ck["best"], ck["epoch"]
        print(f"[{name}] resuming after epoch {start}")
    for ep in range(start, len(schedule)):
        for g in opt.param_groups: g["lr"] = schedule[ep]
        model.train(); t0 = time.time(); tot = n = skipped = 0
        for images, targets in loader:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = sum(model(images, targets).values())
            if not torch.isfinite(loss):
                skipped += 1; continue
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); n += 1
        v = evaluate(model, val_loader)
        row = {"epoch": ep + 1, "lr": schedule[ep], "train_loss": round(tot / max(n, 1), 4), "val_map": round(v["map"].item(), 4),
               "val_map50": round(v["map_50"].item(), 4), "skipped_batches": skipped, "minutes": round((time.time() - t0) / 60, 1)}
        hist.append(row); print(f"[{name}]", row)
        if row["val_map50"] > best:
            best = row["val_map50"]; torch.save(model.state_dict(), f"{cdir}/best.pth"); print(f"[{name}]   new best -> best.pth")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "hist": hist, "best": best}, f"{cdir}/last.pth")
    json.dump(hist, open(f"{cdir}/history.json", "w"), indent=1)
    return hist

SCHEDULE = [0.005] * 5 + [0.001] * 5   # Milestone 2 recipe: 5 epochs at lr 0.005, then 5 fine-tuning epochs at lr 0.001
CONFIGS = {"A_no_aug": dict(flip=False, schedule=SCHEDULE),
           "B_hflip": dict(flip=True, schedule=SCHEDULE)}

# %%
histories = {}
histories["A_no_aug"] = train_config("A_no_aug", **CONFIGS["A_no_aug"])

# %%
histories["B_hflip"] = train_config("B_hflip", **CONFIGS["B_hflip"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for name, h in histories.items():
    e = [r["epoch"] for r in h]
    ax[0].plot(e, [r["train_loss"] for r in h], marker="o", label=name)
    ax[1].plot(e, [r["val_map50"] for r in h], marker="o", label=name)
ax[0].set_title("Training loss"); ax[1].set_title("Validation mAP@50")
for a in ax:
    a.axvline(5.5, ls="--", c="grey"); a.set_xlabel("Epoch"); a.legend(); a.grid(alpha=.3)
ax[1].axhline(baseline["val_map50"], ls=":", c="red", label="baseline rule"); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/training_curves.png", dpi=150); plt.show()

# %% [markdown]
# ## 7. Fine-tuning experiments

# %%
results = {}
for name in CONFIGS:
    model = build_model(); model.load_state_dict(torch.load(f"{OUT_DIR}/{name}/best.pth", map_location=device))
    v = evaluate(model, val_loader)
    h = histories[name]; best_ep = max(h, key=lambda r: r["val_map50"])["epoch"]
    results[name] = {"augmentation": "horizontal flip" if CONFIGS[name]["flip"] else "none",
                     "schedule": "5 ep @ 0.005 + 5 ep @ 0.001", "best epoch": best_ep,
                     "val mAP@50": v["map_50"].item(), "val mAP@50:95": v["map"].item(),
                     **per_class(v),
                     "minutes": round(sum(r["minutes"] for r in h), 0)}
results["baseline rule"] = {"augmentation": "-", "schedule": "no training", "best epoch": "-",
                            "val mAP@50": baseline["val_map50"], "val mAP@50:95": baseline["val_map"],
                            **{k: v for k, v in baseline.items() if k.startswith("AP")}, "minutes": 0}
table = pd.DataFrame(results).T
display(table.style.format(precision=3))
table.to_csv(f"{OUT_DIR}/experiments.csv")
BEST = max(CONFIGS, key=lambda n: results[n]["val mAP@50"])
print("Selected on validation mAP@50:", BEST)

# %% [markdown]
# ## 8. Preliminary validation results
# Validation only. **The test split has not been evaluated**; it is kept for the final report.

# %%
model = build_model(); model.load_state_dict(torch.load(f"{OUT_DIR}/{BEST}/best.pth", map_location=device)); model.eval()
print(f"{BEST}: val mAP@50 {results[BEST]['val mAP@50']:.3f}, mAP@50:95 {results[BEST]['val mAP@50:95']:.3f}")
print("Per class AP:", {k: round(v, 3) for k, v in results[BEST].items() if k.startswith("AP")})

shown = [r for r in val_recs if any(o[0] in CLASS_MAP for o in r["objs"])][:4]
fig, axes = plt.subplots(1, 4, figsize=(20, 5.5))
with torch.inference_mode():
    for ax, rec in zip(axes, shown):
        img = Image.open(rec["image"]).convert("RGB")
        p = model([to_tensor(img).to(device)])[0]
        ax.imshow(img)
        for code, x1, y1, x2, y2 in rec["objs"]:
            if code in CLASS_MAP:
                ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=2, ec="lime"))
        for b, l, s in zip(p["boxes"].cpu(), p["labels"].cpu(), p["scores"].cpu()):
            if s >= 0.5:
                x1, y1, x2, y2 = b.tolist()
                ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=2, ec="red"))
                ax.text(x1, y2 + 12, f"{CLASS_NAMES[int(l)][:3]} {s:.2f}", color="red", fontsize=9)
        ax.set_title(rec["name"]); ax.axis("off")
plt.suptitle("Validation: ground truth (green) vs predictions >= 0.5 (red)"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 9. Export for the Flask app (Milestone 3)
# Writes `model.pth`, `config.json` and the parity reference (3 validation images run on CPU) to `export/`.
# The Czech cross-country score is computed here because the app shows it. The India test split is still not used.

# %%
vbest = evaluate(model, val_loader)
cz = evaluate(model, DataLoader(RoadDamageDataset(czech), batch_size=2, shuffle=False, collate_fn=collate, num_workers=2))
EXP = f"{OUT_DIR}/export"; os.makedirs(f"{EXP}/parity_images", exist_ok=True)
cpu_model = copy.deepcopy(model).to("cpu").eval()
torch.save(cpu_model.state_dict(), f"{EXP}/model.pth")
config = {
    "architecture": "fasterrcnn_mobilenet_v3_large_fpn",
    "pretrained_on": "COCO (torchvision FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)",
    "configuration": BEST, "num_classes": NUM_CLASSES,
    "class_names": {str(k): v for k, v in CLASS_NAMES.items()}, "rdd_codes": CLASS_MAP,
    "preprocessing": "PIL .convert('RGB') -> torchvision to_tensor (0-1); resize/normalise inside model",
    "model_transform": {"min_size": list(cpu_model.transform.min_size), "max_size": cpu_model.transform.max_size,
                        "image_mean": cpu_model.transform.image_mean, "image_std": cpu_model.transform.image_std},
    "box_score_thresh": cpu_model.roi_heads.score_thresh, "box_nms_thresh": cpu_model.roi_heads.nms_thresh,
    "detections_per_img": cpu_model.roi_heads.detections_per_img, "display_score_threshold": 0.5,
    "trained_on": f"RDD2022 India, grouped 70/15/15 split (seed {SEED}, pHash distance <= {MAX_HAMMING})",
    "split_sizes": {s: len(idx[s]) for s in idx},
    "torch_version": torch.__version__, "torchvision_version": torchvision.__version__,
    "val_map": round(results[BEST]["val mAP@50:95"], 4), "val_map50": round(results[BEST]["val mAP@50"], 4),
    "val_ap_per_class": {CLASS_NAMES[CLASS_MAP[k[3:]]]: round(a, 4) for k, a in per_class(vbest).items()},
    "czech_map": round(cz["map"].item(), 4), "czech_map50": round(cz["map_50"].item(), 4),
    "baseline_val_map50": round(baseline["val_map50"], 4),
}
json.dump(config, open(f"{EXP}/config.json", "w"), indent=2)
json.dump(histories[BEST], open(f"{EXP}/training_history.json", "w"), indent=1)
shutil.copy(f"{OUT_DIR}/training_curves.png", EXP); shutil.copy(f"{OUT_DIR}/experiments.csv", EXP); shutil.copy(f"{OUT_DIR}/split.json", EXP)

parity = {}
with torch.inference_mode():
    for rec in [r for r in val_recs if any(o[0] in CLASS_MAP for o in r["objs"])][:3]:
        shutil.copy(rec["image"], f"{EXP}/parity_images")
        out = cpu_model([to_tensor(Image.open(rec["image"]).convert("RGB"))])[0]
        parity[rec["name"]] = [{"label": CLASS_NAMES[int(l)], "score": round(float(s), 6), "box": [round(float(v), 2) for v in b]}
                               for b, l, s in list(zip(out["boxes"], out["labels"], out["scores"]))[:5]]
json.dump(parity, open(f"{EXP}/parity_notebook.json", "w"), indent=2)
print(json.dumps({k: config[k] for k in ("configuration", "val_map50", "val_map", "czech_map50", "baseline_val_map50", "split_sizes")}, indent=1))
print("Exported:", sorted(os.listdir(EXP)))
for name, dets in parity.items():
    print(name, [(d["label"][:3], round(d["score"], 3)) for d in dets])
