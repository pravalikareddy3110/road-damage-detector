"""Inference module: loads the exported Faster R-CNN once and runs predictions.

Everything model-specific lives here, so the Flask app (app.py) never touches
PyTorch directly. The preprocessing is identical to the training notebook:
PIL image -> RGB -> to_tensor (values 0-1). Resizing and normalisation are done
inside the model by its GeneralizedRCNNTransform, exactly as in Colab.
"""

import io
import json
import os
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
from torchvision.models import mobilenet_v3_large
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import _mobilenet_extractor
from torchvision.ops import misc as misc_nn_ops
from torchvision.transforms.functional import to_tensor

MODEL_DIR = Path(os.environ.get("RDD_MODEL_DIR", Path(__file__).parent / "model"))

BOX_COLOURS = {1: "#ff9f1c", 2: "#2ec4b6", 3: "#e71d36", 4: "#7b2cbf"}


class InvalidImageError(ValueError):
    """Raised when an upload cannot be read as an image."""


def build_model(num_classes: int, box_score_thresh: float, detections_per_img: int) -> FasterRCNN:
    """Rebuild fasterrcnn_mobilenet_v3_large_fpn without downloading any weights.

    Mirrors torchvision's own builder for the pretrained model used in Colab:
    FrozenBatchNorm2d in the backbone, 3 FPN levels, the same anchors and an
    RPN score threshold of 0.05. All weights then come from model.pth.
    """
    backbone = mobilenet_v3_large(weights=None, norm_layer=misc_nn_ops.FrozenBatchNorm2d)
    backbone = _mobilenet_extractor(backbone, True, 3)
    anchor_sizes = ((32, 64, 128, 256, 512),) * 3
    aspect_ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes)
    return FasterRCNN(
        backbone,
        num_classes=num_classes,
        rpn_anchor_generator=AnchorGenerator(anchor_sizes, aspect_ratios),
        rpn_score_thresh=0.05,
        box_score_thresh=box_score_thresh,
        box_detections_per_img=detections_per_img,
    )


class RoadDamageDetector:
    def __init__(self, model_dir: Path = MODEL_DIR):
        model_dir = Path(model_dir)
        self.config = json.loads((model_dir / "config.json").read_text())
        self.class_names = {int(k): v for k, v in self.config["class_names"].items()}
        self.display_threshold = float(self.config["display_score_threshold"])

        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.device = torch.device("cpu")
        self.model = build_model(
            self.config["num_classes"],
            self.config["box_score_thresh"],
            self.config["detections_per_img"],
        )
        weights = model_dir / "model.pth"
        if weights.stat().st_size < 1_000_000 and weights.read_bytes().startswith(b"version https://git-lfs"):
            raise RuntimeError(
                "model/model.pth is a Git LFS pointer, not the real weights. Run 'git lfs install' and "
                "'git lfs pull', or download model.pth from the repository's Releases page into model/."
            )
        state_dict = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

    @staticmethod
    def load_image(data: bytes) -> Image.Image:
        """Turn uploaded bytes into an RGB PIL image, or raise InvalidImageError."""
        if not data:
            raise InvalidImageError("The uploaded file is empty.")
        try:
            Image.open(io.BytesIO(data)).verify()  # catches truncated / fake files
            image = Image.open(io.BytesIO(data))
            image = ImageOps.exif_transpose(image)  # phone photos store rotation in EXIF
            return image.convert("RGB")
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise InvalidImageError("The file is not a readable JPG or PNG image.") from exc

    @torch.inference_mode()
    def predict(self, image: Image.Image, threshold: float | None = None) -> dict:
        """Run the detector. Returns every detection (score >= box_score_thresh).

        `threshold` (0-1) decides which detections count as "shown"; it defaults to
        the display_score_threshold in config.json (0.5).
        """
        threshold = self.display_threshold if threshold is None else float(threshold)
        start = time.perf_counter()
        output = self.model([to_tensor(image)])[0]
        elapsed_ms = (time.perf_counter() - start) * 1000

        detections = [
            {
                "label_id": int(label),
                "label": self.class_names[int(label)],
                "score": float(score),
                "box": [round(float(v), 1) for v in box],
            }
            for box, label, score in zip(output["boxes"], output["labels"], output["scores"])
        ]
        shown = [d for d in detections if d["score"] >= threshold]
        return {
            "threshold": threshold,
            "detections": detections,
            "shown": shown,
            "damage_found": bool(shown),
            "top_score": detections[0]["score"] if detections else 0.0,
            "inference_ms": round(elapsed_ms, 1),
            "image_size": list(image.size),
        }

    def draw(self, image: Image.Image, detections: list) -> Image.Image:
        """Draw the displayed boxes with their class and confidence."""
        canvas = image.copy()
        draw = ImageDraw.Draw(canvas)
        width = max(2, image.width // 250)
        font = ImageFont.load_default(size=max(12, image.width // 45))
        for d in detections:
            colour = BOX_COLOURS.get(d["label_id"], "red")
            x1, y1, x2, y2 = d["box"]
            draw.rectangle([x1, y1, x2, y2], outline=colour, width=width)
            text = f'{d["label"].split(" - ")[0]} {d["score"]:.2f}'
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
            tx, ty = x1, max(0, y1 - (bottom - top) - 6)
            draw.rectangle([tx, ty, tx + right + 6, ty + bottom + 4], fill=colour)
            draw.text((tx + 3, ty + 1), text, fill="white", font=font)
        return canvas
