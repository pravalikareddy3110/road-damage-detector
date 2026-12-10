"""Sanity check: inference.build_model() is the same network as the Colab model.

Builds the model exactly as the notebook does (COCO-pretrained, new 5-class head),
copies its weights into the app's offline rebuild, and confirms that both give
identical outputs on a real road photo. Needs internet once, for the COCO weights.
"""

import sys
from pathlib import Path

import torch
from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights, fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import build_model  # noqa: E402

torch.manual_seed(0)
colab = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)
colab.roi_heads.box_predictor = FastRCNNPredictor(colab.roi_heads.box_predictor.cls_score.in_features, 5)
colab.eval()

app = build_model(5, 0.05, 100)
app.load_state_dict(colab.state_dict(), strict=True)  # fails loudly if any key or shape differs
app.eval()

from PIL import Image
from torchvision.transforms.functional import to_tensor
image = to_tensor(Image.open(next((Path(__file__).resolve().parents[1] / "unseen_inputs").glob("*.jpg"))).convert("RGB"))
with torch.inference_mode():
    a, b = colab([image])[0], app([image])[0]
print("keys match: True")
print("detections:", len(a["scores"]), len(b["scores"]))
print("max |score diff|:", (a["scores"] - b["scores"]).abs().max().item() if len(a["scores"]) else 0.0)
assert torch.equal(a["labels"], b["labels"]) and torch.allclose(a["scores"], b["scores"]) and torch.allclose(a["boxes"], b["boxes"])
print("ARCHITECTURE CHECK PASSED")
