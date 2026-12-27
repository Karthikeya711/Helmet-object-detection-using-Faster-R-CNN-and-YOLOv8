"""Paths, thresholds and limits. Change settings here, not in the logic."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RCNN_CODE_DIR = PROJECT_ROOT / "rcnn_codes"
RCNN_WEIGHTS = PROJECT_ROOT / "outputs" / "rcnn" / "best_model.pth"
YOLO_WEIGHTS = PROJECT_ROOT / "outputs" / "yolo" / "train_run" / "weights" / "best.pt"
FRONTEND_DIR = PROJECT_ROOT / "webapp" / "frontend"

# Confidence each model needs before a detection is counted.
THRESHOLDS = {"rcnn": 0.60, "yolo": 0.25}
# Bare heads scoring between this floor and the threshold are shown as "uncertain".
UNCERTAIN_FLOOR = {"rcnn": 0.30, "yolo": 0.15}
SCORE_FLOOR = 0.15          # lowest score the models return at all
MAX_DETECTIONS = 300        # crowded scenes exceed the usual limit of 100
DUPLICATE_IOU = 0.6         # one head must not be counted as both classes

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_VIDEO_BYTES = 500 * 1024 * 1024
MAX_DISPLAY_SIDE = 1600     # longest side of the image sent back to the browser
VIDEO_DISPLAY_WIDTH = 960
JPEG_QUALITY = 80
COMPARE_MAX_SECONDS = 60    # video comparison keeps its frames in memory
