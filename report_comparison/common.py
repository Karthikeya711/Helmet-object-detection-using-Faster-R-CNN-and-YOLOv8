"""Shared loading and inference helpers. Both models receive the same decoded BGR frame."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".matplotlib"))
sys.path.insert(0, str(ROOT / "rcnn_codes"))
import xml.etree.ElementTree as ET
import cv2, numpy as np
VOC = ROOT / "Dataset" / "rcnn_dataset"
NAMES = {1: "hat", 2: "person"}

def ids(split): return (VOC / "ImageSets/Main" / f"{split}.txt").read_text().split()

def image_path(i):
    for e in (".jpg", ".jpeg", ".png", ".bmp", ".JPG"):
        p = VOC / "JPEGImages" / (i + e)
        if p.is_file(): return p
    raise FileNotFoundError(i)

def load(i):  # EXIF ignored so pixels line up with the annotations
    return cv2.imread(str(image_path(i)), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)

def truth(i, w, h):
    out = []
    for o in ET.parse(VOC / "Annotations" / f"{i}.xml").getroot().findall("object"):
        n = o.findtext("name")
        if n not in ("hat", "person"): continue
        b = o.find("bndbox")
        x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = (max(0, min(v, w)) for v in (x1, x2)); y1, y2 = (max(0, min(v, h)) for v in (y1, y2))
        if x2 - x1 >= 1 and y2 - y1 >= 1: out.append([x1, y1, x2, y2, 1 if n == "hat" else 2])
    return np.array(out, float).reshape(-1, 5)

class RCNN:
    def __init__(self, device="cuda", score=0.05, max_det=100):
        import torch
        from rcnn_model import get_rcnn_model
        self.t, self.device = torch, device
        self.m = get_rcnn_model(num_classes=3, pretrained=False)
        self.m.load_state_dict(torch.load(ROOT / "outputs/rcnn/best_model.pth", map_location="cpu", weights_only=True))
        self.m.to(device).eval()
        self.m.roi_heads.score_thresh = score; self.m.roi_heads.detections_per_img = max_det
    def __call__(self, bgr, conf=0.0):
        t = self.t
        with t.inference_mode():
            x = t.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).to(self.device).permute(2, 0, 1).float() / 255
            p = self.m([x])[0]
            r = t.cat([p["boxes"], p["scores"][:, None], p["labels"][:, None].float()], 1).cpu().numpy()
        return r[r[:, 4] >= conf]

class YOLOv8:
    def __init__(self, device="cuda", score=0.001, max_det=300):
        from ultralytics import YOLO
        self.m = YOLO(str(ROOT / "outputs/yolo/train_run/weights/best.pt"))
        self.kw = dict(conf=score, iou=0.7, max_det=max_det, imgsz=640, verbose=False, device=0 if device == "cuda" else "cpu")
    def __call__(self, bgr, conf=0.0):
        r = self.m.predict(bgr, **self.kw)[0].boxes.data.cpu().numpy().copy()
        r[:, 5] += 1
        return r[r[:, 4] >= conf]
