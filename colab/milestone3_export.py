# %% [markdown]
# # Milestone 3: Retrain, export and parity check
# Self-contained Colab notebook (GPU runtime). It rebuilds the Milestone 2 model with the same recipe
# (Faster R-CNN MobileNetV3-Large-FPN, COCO weights, SGD lr 0.005 for 5 epochs then lr 0.001 for 5 epochs),
# adds the per-epoch validation and best-checkpoint saving, and then writes every artefact the
# Flask app needs to Google Drive in `MyDrive/road_damage_m3/`.

# %%
# 1. Mount Drive: all checkpoints and exported artefacts are written here so a disconnect loses nothing.
from google.colab import drive
drive.mount("/content/drive")

import os
OUT_DIR = "/content/drive/MyDrive/road_damage_m3"
os.makedirs(OUT_DIR, exist_ok=True)
print("Artefacts will be saved to", OUT_DIR)

# %%
!pip install -q torchmetrics pycocotools

# %%
# 2. Get the data (same official figshare source as Milestone 2). The 13 GB zip stays in /content, not Drive.
import os, zipfile, shutil, requests

ROOT = "/content/RDD2022"
DATA = f"{ROOT}/Data"
ZIP = f"{ROOT}/RDD2022_released_through_CRDDC2022.zip"
os.makedirs(ROOT, exist_ok=True)

if not os.path.isdir(f"{DATA}/India/India/train"):
    if not (os.path.exists(ZIP) and zipfile.is_zipfile(ZIP)):
        print("Downloading RDD2022 (13 GB, about 10 minutes)...")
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
    os.remove(ZIP)  # free 13 GB once extracted
print("Data ready:", os.listdir(DATA))

# %%
# 3. Records, dataset and split: same code as Milestone 2.
# Records are sorted by file name so the seed-42 split is reproducible on any machine.
import glob, json, random, time, copy
import xml.etree.ElementTree as ET
import numpy as np
import torch, torchvision
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision.transforms.functional import to_tensor

CLASS_MAP = {"D00": 1, "D10": 2, "D20": 3, "D40": 4}
CLASS_NAMES = {1: "D00 - Longitudinal Crack", 2: "D10 - Transverse Crack",
               3: "D20 - Alligator Crack", 4: "D40 - Pothole"}
NUM_CLASSES = 5

def create_records(country):
    img_dir = f"{DATA}/{country}/{country}/train/images"
    xml_dir = f"{DATA}/{country}/{country}/train/annotations"
    images = {os.path.basename(p): p for p in glob.glob(f"{img_dir}/**/*.jpg", recursive=True)}
    records = []
    for x in sorted(glob.glob(f"{xml_dir}/**/*.xml", recursive=True)):
        name = os.path.basename(ET.parse(x).getroot().findtext("filename") or "")
        if name in images:
            records.append({"image": images[name], "xml": x})
    return records

class RoadDamageDataset(Dataset):
    def __init__(self, records):
        self.records = records
    def __len__(self):
        return len(self.records)
    def __getitem__(self, index):
        rec = self.records[index]
        image = to_tensor(Image.open(rec["image"]).convert("RGB"))
        boxes, labels = [], []
        for obj in ET.parse(rec["xml"]).getroot().findall("object"):
            name = obj.findtext("name")
            if name not in CLASS_MAP:
                continue
            bb = obj.find("bndbox")
            xmin, ymin = float(bb.findtext("xmin")) - 1, float(bb.findtext("ymin")) - 1
            xmax, ymax = float(bb.findtext("xmax")), float(bb.findtext("ymax"))
            if xmax <= xmin or ymax <= ymin:
                continue
            boxes.append([xmin, ymin, xmax, ymax]); labels.append(CLASS_MAP[name])
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor(labels, dtype=torch.int64)
        return image, {"boxes": boxes, "labels": labels, "image_id": torch.tensor([index]),
                       "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
                       "iscrowd": torch.zeros((len(labels),), dtype=torch.int64)}

india_records, czech_records = create_records("India"), create_records("Czech")
india_dataset, czech_dataset = RoadDamageDataset(india_records), RoadDamageDataset(czech_records)
n_train = int(0.8 * len(india_dataset))
india_train, india_val = random_split(india_dataset, [n_train, len(india_dataset) - n_train],
                                      generator=torch.Generator().manual_seed(42))

collate_fn = lambda batch: tuple(zip(*batch))
train_loader = DataLoader(india_train, batch_size=2, shuffle=True, collate_fn=collate_fn, num_workers=2)
val_loader = DataLoader(india_val, batch_size=2, shuffle=False, collate_fn=collate_fn, num_workers=2)
czech_loader = DataLoader(czech_dataset, batch_size=2, shuffle=False, collate_fn=collate_fn, num_workers=2)
print(f"train {len(india_train)} | val {len(india_val)} | Czech {len(czech_dataset)}")

# %%
# 4. Model, training and evaluation functions (as Milestone 2) plus per-epoch validation.
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchmetrics.detection.mean_ap import MeanAveragePrecision

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42); random.seed(42); np.random.seed(42)

model = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)
model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, NUM_CLASSES)
model.to(device)
optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                            lr=0.005, momentum=0.9, weight_decay=0.0005)

def train_one_epoch(model, optimizer, loader):
    model.train(); total, n = 0.0, 0
    for i, (images, targets) in enumerate(loader):
        images = [im.to(device) for im in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss = sum(model(images, targets).values())
        if not torch.isfinite(loss):
            continue
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        total += loss.item(); n += 1
        if (i + 1) % 1000 == 0:
            print(f"  batch {i + 1}/{len(loader)} loss {loss.item():.4f}")
    return total / max(n, 1)

@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)
    for images, targets in loader:
        preds = model([im.to(device) for im in images])
        metric.update([{k: p[k].cpu() for k in ("boxes", "scores", "labels")} for p in preds],
                      [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets])
    return metric.compute()

# %%
# 5. Train: 5 epochs at lr 0.005, then 5 at lr 0.001. Checkpoint to Drive every epoch (resumable),
#    and keep the epoch with the best validation mAP@50 as best.pth.
SCHEDULE = [0.005] * 5 + [0.001] * 5
CKPT, BEST = f"{OUT_DIR}/last_checkpoint.pth", f"{OUT_DIR}/best.pth"
history, best_map50, start = [], -1.0, 0

if os.path.exists(CKPT):
    ck = torch.load(CKPT, map_location=device)
    model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
    history, best_map50, start = ck["history"], ck["best_map50"], ck["epoch"]
    print(f"Resuming after epoch {start} (best val mAP@50 so far {best_map50:.4f})")

for epoch in range(start, len(SCHEDULE)):
    for g in optimizer.param_groups:
        g["lr"] = SCHEDULE[epoch]
    t0 = time.time()
    train_loss = train_one_epoch(model, optimizer, train_loader)
    val = evaluate(model, val_loader)
    row = {"epoch": epoch + 1, "lr": SCHEDULE[epoch], "train_loss": round(train_loss, 4),
           "val_map": round(val["map"].item(), 4), "val_map50": round(val["map_50"].item(), 4),
           "minutes": round((time.time() - t0) / 60, 1)}
    history.append(row); print(row)
    if row["val_map50"] > best_map50:
        best_map50 = row["val_map50"]
        torch.save(model.state_dict(), BEST); print("  new best, saved best.pth")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch + 1,
                "history": history, "best_map50": best_map50}, CKPT)

json.dump(history, open(f"{OUT_DIR}/training_history.json", "w"), indent=2)

# %%
# 6. Training curves.
import matplotlib.pyplot as plt
ep = [h["epoch"] for h in history]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ep, [h["train_loss"] for h in history], marker="o"); ax[0].set_title("Training loss"); ax[0].set_xlabel("Epoch")
ax[1].plot(ep, [h["val_map50"] for h in history], marker="o", label="mAP@50")
ax[1].plot(ep, [h["val_map"] for h in history], marker="o", label="mAP@50:95")
ax[1].set_title("Validation (India)"); ax[1].set_xlabel("Epoch"); ax[1].legend()
for a in ax: a.axvline(5.5, ls="--", c="grey"); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/training_curves.png", dpi=150); plt.show()

# %%
# 7. Final metrics of the best checkpoint (validation + Czech cross-country). Test set still untouched.
model.load_state_dict(torch.load(BEST, map_location=device))
val = evaluate(model, val_loader)
cz = evaluate(model, czech_loader)
metrics = {
    "val_map": val["map"].item(), "val_map50": val["map_50"].item(), "val_map75": val["map_75"].item(),
    "val_ap_per_class": {CLASS_NAMES[int(c)]: round(a, 4) for c, a in zip(val["classes"].tolist(), val["map_per_class"].tolist())},
    "czech_map": cz["map"].item(), "czech_map50": cz["map_50"].item(),
}
print(json.dumps(metrics, indent=2))

# %%
# 8. EXPORT: the artefacts that leave Colab.
#    model.pth   - state_dict of the best checkpoint (weights only, no pickled code)
#    config.json - architecture, class labels, thresholds, preprocessing, versions and metrics
cpu_model = copy.deepcopy(model).to("cpu").eval()
torch.save(cpu_model.state_dict(), f"{OUT_DIR}/model.pth")

config = {
    "architecture": "fasterrcnn_mobilenet_v3_large_fpn",
    "pretrained_on": "COCO (torchvision FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)",
    "num_classes": NUM_CLASSES,
    "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
    "rdd_codes": CLASS_MAP,
    "preprocessing": "PIL .convert('RGB') -> torchvision to_tensor (0-1); resize/normalise inside model",
    "model_transform": {"min_size": list(cpu_model.transform.min_size), "max_size": cpu_model.transform.max_size,
                        "image_mean": cpu_model.transform.image_mean, "image_std": cpu_model.transform.image_std},
    "box_score_thresh": cpu_model.roi_heads.score_thresh,
    "box_nms_thresh": cpu_model.roi_heads.nms_thresh,
    "detections_per_img": cpu_model.roi_heads.detections_per_img,
    "display_score_threshold": 0.5,
    "trained_on": "RDD2022 India train split (80%, seed 42)",
    "torch_version": torch.__version__, "torchvision_version": torchvision.__version__,
    **{k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)},
    "val_ap_per_class": metrics["val_ap_per_class"],
}
json.dump(config, open(f"{OUT_DIR}/config.json", "w"), indent=2)
print("Exported:", sorted(os.listdir(OUT_DIR)))
print("model.pth size: %.1f MB" % (os.path.getsize(f"{OUT_DIR}/model.pth") / 1e6))

# %%
# 9. PARITY: run 3 validation images through the CPU model and save the outputs.
#    The Flask app must reproduce these numbers to 3 decimal places (scripts/parity_check.py).
PARITY_DIR = f"{OUT_DIR}/parity_images"
os.makedirs(PARITY_DIR, exist_ok=True)
picked = []
for idx in india_val.indices:
    if len(picked) == 3:
        break
    _, t = india_dataset[idx]
    if len(t["boxes"]) > 0:
        picked.append(india_records[idx]["image"])

parity = {}
with torch.inference_mode():
    for path in picked:
        shutil.copy(path, PARITY_DIR)
        out = cpu_model([to_tensor(Image.open(path).convert("RGB"))])[0]
        parity[os.path.basename(path)] = [
            {"label": CLASS_NAMES[int(l)], "score": round(float(s), 6), "box": [round(float(v), 2) for v in b]}
            for b, l, s in list(zip(out["boxes"], out["labels"], out["scores"]))[:5]
        ]
json.dump(parity, open(f"{OUT_DIR}/parity_notebook.json", "w"), indent=2)
for name, dets in parity.items():
    print(name, [(d["label"][:3], round(d["score"], 3)) for d in dets])
