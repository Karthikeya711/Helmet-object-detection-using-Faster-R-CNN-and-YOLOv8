"""The only module that talks to the models.

Both detectors take a BGR frame and return the same structure:
    [{"box": [x1, y1, x2, y2], "score": float, "label": "helmet" | "bare"}, ...]
"""
import sys
import threading
import time

import cv2
import numpy as np
import torch

from . import config

if str(config.RCNN_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(config.RCNN_CODE_DIR))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# One inference at a time: keeps GPU memory bounded and timings honest.
_gpu_lock = threading.Lock()


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def _drop_duplicates(detections):
    """Keep the higher-scoring box when two boxes cover the same head."""
    kept = []
    for det in sorted(detections, key=lambda d: d["score"], reverse=True):
        if all(iou(det["box"], k["box"]) < config.DUPLICATE_IOU for k in kept):
            kept.append(det)
    return kept


class _Detector:
    key = ""
    name = ""

    def __init__(self):
        self._model = None
        self._load_lock = threading.Lock()

    def load(self):
        with self._load_lock:
            if self._model is None:
                self._model = self._build()
                # The first call on a GPU is slow; do it now so timings are realistic.
                self.detect(np.zeros((480, 640, 3), np.uint8))

    def detect(self, bgr):
        """Return (detections, inference time in milliseconds)."""
        if self._model is None:
            self.load()
        with _gpu_lock:
            start = time.perf_counter()
            raw = self._infer(bgr)
            elapsed = (time.perf_counter() - start) * 1000
        return _drop_duplicates(raw), elapsed


class RcnnDetector(_Detector):
    key = "rcnn"
    name = "Faster R-CNN"

    def _build(self):
        from rcnn_model import get_rcnn_model

        model = get_rcnn_model(num_classes=3, pretrained=False)
        state = torch.load(config.RCNN_WEIGHTS, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.roi_heads.score_thresh = config.SCORE_FLOOR
        model.roi_heads.detections_per_img = config.MAX_DETECTIONS
        return model.to(DEVICE).eval()

    def _infer(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).to(DEVICE).permute(2, 0, 1).float() / 255
        with torch.inference_mode():
            out = self._model([tensor])[0]
        return [
            {"box": [round(v, 1) for v in box], "score": round(score, 3),
             "label": "helmet" if label == 1 else "bare"}
            for box, score, label in zip(
                out["boxes"].tolist(), out["scores"].tolist(), out["labels"].tolist())
        ]


class YoloDetector(_Detector):
    key = "yolo"
    name = "YOLOv8n"

    def _build(self):
        from ultralytics import YOLO

        return YOLO(str(config.YOLO_WEIGHTS))

    def _infer(self, bgr):
        result = self._model.predict(
            bgr, conf=config.SCORE_FLOOR, iou=0.7, imgsz=640,
            max_det=config.MAX_DETECTIONS, device=0 if DEVICE == "cuda" else "cpu",
            verbose=False)[0]
        return [
            {"box": [round(v, 1) for v in row[:4]], "score": round(row[4], 3),
             "label": "helmet" if int(row[5]) == 0 else "bare"}
            for row in result.boxes.data.tolist()
        ]


DETECTORS = {d.key: d for d in (RcnnDetector(), YoloDetector())}


def load_all():
    for detector in DETECTORS.values():
        detector.load()
