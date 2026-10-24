# Helmet Object Detection: Faster R-CNN vs. YOLOv8

An end-to-end computer vision benchmark evaluating two-stage (**Faster R-CNN ResNet-50 FPN**) and one-stage (**YOLOv8 Nano**) architectures on a real-world helmet detection dataset.

---

## 📊 Benchmark Results (Holdout Test Set: 1,517 Images / 24,435 Instances)

| Metric | Faster R-CNN (ResNet-50) | YOLOv8 Nano (`yolov8n`) | Difference |
| :--- | :---: | :---: | :---: |
| **mAP@50 (Overall)** | **91.79%** | 91.29% | +0.50% (Faster R-CNN) |
| **mAP (0.50:0.95) (Overall)** | **58.66%** | 58.11% | +0.55% (Faster R-CNN) |
| **mAP@75 (Strict)** | **62.15%** | 60.37% | +1.78% (Faster R-CNN) |
| **Hat AP (50:95)** | **70.26%** | 69.60% | +0.66% (Faster R-CNN) |
| **Person AP (50:95)** | **47.06%** | 46.62% | +0.44% (Faster R-CNN) |
| **Parameters** | 41.35 Million | **3.13 Million** | YOLO is **13.2x smaller** |
| **Model File Size** | 165.8 MB | **6.5 MB** | YOLO is **25.5x more compact** |
| **Inference Latency** | ~40 ms (~25 FPS) | **~8.2 ms (~120 FPS)** | YOLO is **4.5x faster** |

For comprehensive research details, architectural analysis, and loss curves, refer to [`HELMET_DETECTION_DEEP_ANALYSIS_REPORT.pdf`](HELMET_DETECTION_DEEP_ANALYSIS_REPORT.pdf) and [`MODEL_COMPARISON.md`](MODEL_COMPARISON.md).

---

## 📁 Repository Structure

```
├── rcnn_codes/
│   ├── rcnn_dataset.py           # VOC loader with dynamic in-memory augmentations (flip, brightness, blur)
│   ├── rcnn_model.py             # Faster R-CNN ResNet-50 FPN definition & head adaptation
│   ├── rcnn_train.py             # Training loop with AMP FP16 and checkpointing
│   ├── rcnn_evaluate.py          # Full test-set mAP benchmark via torchmetrics
│   ├── rcnn_test_single_image.py # Test detection on an image & draw bounding boxes
│   └── rcnn_test_webcam.py       # Real-time webcam detector
│
├── yolo_codes/
│   ├── yolo_convert_dataset.py   # VOC XML to YOLO normalized .txt format converter
│   ├── yolo_train.py             # YOLOv8 training script with resume and worker support
│   ├── yolo_evaluate.py          # Test-set mAP benchmark via Ultralytics
│   ├── yolo_test_single_image.py # Single image detection tester
│   └── yolo_test_webcam.py       # Real-time webcam detector
│
├── outputs/
│   ├── rcnn/                     # Loss curves, CSV history, checkpoint states
│   └── yolo/train_run/           # Metrics, PR curves, confusion matrices, and best.pt
│
├── HELMET_DETECTION_DEEP_ANALYSIS_REPORT.pdf # Complete multi-page research report
├── MODEL_COMPARISON.md           # Metric & performance breakdown
└── requirements.txt              # Dependency specifications
```

---

## 🚀 Quickstart

### 1. Installation
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Running Inference with Pretrained Weights

#### With Faster R-CNN:
```bash
python rcnn_codes/rcnn_test_single_image.py --image path/to/sample.jpg
```

#### With YOLOv8:
```bash
python yolo_codes/yolo_test_single_image.py --image path/to/sample.jpg
```
