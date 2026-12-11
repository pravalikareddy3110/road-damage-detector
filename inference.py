"""Inference module: loads the exported Faster R-CNN once and runs predictions.

Everything model-specific lives here, so the Flask app (app.py) never touches
PyTorch directly. The preprocessing is identical to the training notebook:
PIL image -> RGB -> to_tensor (values 0-1). Resizing and normalisation are done
inside the model by its GeneralizedRCNNTransform, exactly as in Colab.
"""

import base64
import io
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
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
        return self._result(output, threshold, elapsed_ms, image)

    def _result(self, output: dict, threshold: float, elapsed_ms: float, image: Image.Image) -> dict:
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

    @torch.inference_mode()
    def explain(self, image: Image.Image, threshold: float | None = None, n_proposals: int = 150) -> dict:
        """Run the same model as predict(), one stage at a time, and keep what each stage produced.

        The stages are exactly the ones torchvision's GeneralizedRCNN.forward runs, in the same
        order, so the detections are identical to predict() (tested in tests/test_app.py). Used by
        the web page to show what happens to a photo; the JSON API and the parity check use predict().
        """
        threshold = self.display_threshold if threshold is None else float(threshold)
        m = self.model
        marks = [time.perf_counter()]
        images, _ = m.transform([to_tensor(image)])                # resize + normalise + pad
        marks.append(time.perf_counter())
        features = m.backbone(images.tensors)                      # MobileNetV3 + FPN feature maps
        marks.append(time.perf_counter())
        proposals, _ = m.rpn(images, features)                     # region proposal network
        marks.append(time.perf_counter())
        dets, _ = m.roi_heads(features, proposals, images.image_sizes)  # classify + refine boxes, NMS
        marks.append(time.perf_counter())
        output = m.transform.postprocess(dets, images.image_sizes, [(image.height, image.width)])[0]
        marks.append(time.perf_counter())

        result = self._result(output, threshold, (marks[-1] - marks[0]) * 1000, image)
        stage_ms = [round((b - a) * 1000, 1) for a, b in zip(marks, marks[1:])]

        rh, rw = images.image_sizes[0]                              # resized size, before padding
        ph, pw = images.tensors.shape[-2:]                          # padded size the backbone sees
        sx, sy = image.width / rw, image.height / rh                # back to original pixels
        props = proposals[0]
        drawn = [[round(float(x1) * sx, 1), round(float(y1) * sy, 1), round(float(x2) * sx, 1), round(float(y2) * sy, 1)]
                 for x1, y1, x2, y2 in props[:n_proposals]]
        fmap = features["0"][0]
        # The RPN's own "is there an object here?" score per place (best of its 15 anchor shapes).
        objectness = m.rpn.head(list(features.values()))[0][0][0].sigmoid().amax(dim=0)
        result["explain"] = {
            "stage_ms": dict(zip(["prepare", "backbone", "proposals", "classify", "finish"], stage_ms)),
            "resized": [rw, rh],
            "padded": [int(pw), int(ph)],
            "feature_maps": {k: list(v.shape[1:]) for k, v in features.items()},
            "n_proposals": int(props.shape[0]),
            "proposals": drawn,
            "input_view": _jpeg_url(_tensor_view(images.tensors[0])),
            "heatmap": _jpeg_url(_heatmap(fmap.norm(dim=0), (rh / ph, rw / pw), image.size)),
            "objectness": _jpeg_url(_heatmap(objectness, (rh / ph, rw / pw), image.size, stretch=False)),
            "channels": [_jpeg_url(t, 80) for t in _channel_tiles(fmap, (rh / ph, rw / pw))],
        }
        return result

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


# ---------------------------------------------------------------- pictures of the model's stages

def _colormap():
    """256-colour palette from near-black through purple and orange to pale yellow."""
    stops = [(0, (8, 8, 20)), (0.3, (88, 24, 120)), (0.55, (200, 50, 90)), (0.78, (250, 140, 40)), (1, (252, 245, 170))]
    lut = []
    for i in range(256):
        t = i / 255
        for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
            if t <= t1:
                f = (t - t0) / (t1 - t0)
                lut.extend(round(a + (b - a) * f) for a, b in zip(c0, c1))
                break
    return lut


_LUT = _colormap()


def _fit(size, max_w=720):
    w, h = size
    return (w, h) if w <= max_w else (max_w, max(1, round(h * max_w / w)))


def _to_l_image(t: torch.Tensor) -> Image.Image:
    """2-D tensor with values 0-1 -> greyscale PIL image."""
    return Image.fromarray((t.clamp(0, 1) * 255).round().byte().numpy(), mode="L")


def _tensor_view(x: torch.Tensor) -> Image.Image:
    """The normalised, padded input tensor as the network receives it, stretched to 0-255 for display."""
    lo, hi = torch.quantile(x.flatten()[::97], torch.tensor([0.01, 0.99]))
    x = ((x - lo) / (hi - lo)).clamp(0, 1)
    img = Image.fromarray((x * 255).round().byte().permute(1, 2, 0).contiguous().numpy(), mode="RGB")
    return img.resize(_fit(img.size), Image.BILINEAR)


def _crop(fmap: torch.Tensor, frac) -> torch.Tensor:
    """Keep the part of a feature map that covers the real image (not the padding)."""
    h, w = fmap.shape[-2:]
    return fmap[..., : max(1, math.ceil(h * frac[0])), : max(1, math.ceil(w * frac[1]))]


def _normalise(a: torch.Tensor) -> torch.Tensor:
    lo, hi = a.min(), torch.quantile(a.flatten(), 0.99)
    return ((a - lo) / (hi - lo + 1e-6)).clamp(0, 1)


def _heatmap(values: torch.Tensor, frac, size, stretch: bool = True) -> Image.Image:
    """A 2-D map (feature strength, or RPN objectness 0-1) cropped to the image and smoothly enlarged.

    The feature-strength map shows where the backbone responds most strongly, not where damage is.
    """
    a = _crop(values, frac)
    a = _normalise(a) if stretch else (a / max(float(a.max()), 1e-6)).clamp(0, 1)
    w, h = _fit(size)
    a = F.interpolate(a[None, None], size=(h, w), mode="bicubic", align_corners=False)[0, 0]
    img = _to_l_image(a).convert("P")
    img.putpalette(_LUT)
    return img.convert("RGB")


def _channel_tiles(fmap: torch.Tensor, frac, n: int = 12) -> list:
    """The n individual feature channels that vary most across the image, as small coloured tiles."""
    f = _crop(fmap, frac)
    idx = f.flatten(1).std(dim=1).topk(n).indices
    tiles = []
    for i in idx:
        a = _normalise(f[i])
        a = F.interpolate(a[None, None], scale_factor=4, mode="bilinear", align_corners=False)[0, 0]
        img = _to_l_image(a).convert("P")
        img.putpalette(_LUT)
        tiles.append(img.convert("RGB"))
    return tiles


def _jpeg_url(img: Image.Image, quality: int = 85) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _png_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
