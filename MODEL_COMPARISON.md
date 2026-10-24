# Helmet Detection: Faster R-CNN vs. YOLOv8 Model Comparison

## 1. Overview
This benchmark evaluates two distinct object detection architectures trained and fine-tuned on the same helmet detection dataset:
- **Faster R-CNN**: Two-stage detector with a ResNet-50-FPN backbone (41.3M parameters).
- **YOLOv8 Nano**: One-stage anchor-free detector (3.13M parameters).

Both models were evaluated on the exact same unseen **test set of 1,517 images containing 24,435 annotated instances**.

---

## 2. Evaluation Metrics Comparison (Test Set)

| Metric | Faster R-CNN (ResNet-50 FPN) | YOLOv8 Nano (`yolov8n.pt`) | Difference |
| :--- | :---: | :---: | :---: |
| **mAP@50 (Overall)** | **91.79%** (0.9179) | 91.29% (0.9129) | Faster R-CNN (+0.50%) |
| **mAP (0.50:0.95) (Overall)** | **58.66%** (0.5866) | 58.11% (0.5811) | Faster R-CNN (+0.55%) |
| **mAP@75 (Strict Overlap)** | **62.15%** (0.6215) | 60.37% (0.6037) | Faster R-CNN (+1.78%) |
| **Hat AP (0.50:0.95)** | **70.26%** (0.7026) | 69.60% (0.6960) | Faster R-CNN (+0.66%) |
| **Person AP (0.50:0.95)** | **47.06%** (0.4706) | 46.62% (0.4662) | Faster R-CNN (+0.44%) |

---

## 3. Operational & Computational Efficiency

| Property | Faster R-CNN | YOLOv8 Nano | Comparison |
| :--- | :---: | :---: | :--- |
| **Architecture Type** | Two-stage (RPN + RoI Align) | One-stage (Anchor-free Head) | Faster R-CNN decouples region proposal |
| **Parameter Count** | 41,357,406 (~41.4M) | 3,132,950 (~3.13M) | Faster R-CNN is **13.2x larger** |
| **Model Weights File Size** | 165.8 MB | 6.5 MB | YOLO is **25.5x smaller** |
| **Training Epochs** | 5 epochs | 15 epochs | - |
| **Training Duration (RTX 5050)** | ~12 hours | ~25 minutes | YOLO trained **~28x faster** |
| **Inference Latency per Frame** | ~35 - 45 ms | **~8.2 ms** | YOLO is **~4.5x faster** |
| **Inference Throughput (FPS)** | ~22 - 28 FPS | **~120 FPS** | YOLO enables high-framerate real-time processing |

---

## 4. Final Best Weights Locations

- **Faster R-CNN Best Model:**
  `outputs/rcnn/best_model.pth` (165.8 MB)
  - Selected by: Lowest validation loss across epochs.
  - Contains: PyTorch state dictionary for ResNet-50-FPN and the 3-class predictor head.

- **YOLOv8 Best Model:**
  `outputs/yolo/train_run/weights/best.pt` (6.5 MB)
  - Selected by: Highest validation fitness / mAP across all 15 epochs.
  - Contains: Full fused PyTorch model, weights, and class mappings ready for Ultralytics deployment.

---

## 5. Summary & Engineering Trade-Offs
- **Accuracy**: Faster R-CNN achieves higher precision (+0.50% mAP@50 and +1.78% mAP@75) because its two-stage Region Proposal Network (RPN) extracts and aligns features for individual candidate boxes, providing cleaner boundary localization.
- **Efficiency**: YOLOv8 Nano delivers 91.29% mAP@50 (within 0.5% of Faster R-CNN) while utilizing 13x fewer parameters, a 25x smaller disk footprint, and 120 FPS real-time throughput.
- **Deployment Recommendation**:
  - Use **Faster R-CNN** for offline audits, high-resolution still inspections, and applications where marginal localization precision is the top priority.
  - Use **YOLOv8** for real-time edge devices, CCTV video streams, drones, and latency-sensitive deployments.

