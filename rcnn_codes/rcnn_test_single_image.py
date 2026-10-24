import sys
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from torchvision.transforms import functional as F

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from rcnn_dataset import ID_TO_CLASS
from rcnn_model import get_rcnn_model

CLASS_COLORS = {
    1: (0, 220, 0),     # Hat / Helmet: Bright Green
    2: (255, 120, 0),   # Person: Blue/Cyan
}


def load_rcnn_detector(model_path, device):
    model = get_rcnn_model(num_classes=3, pretrained=False)
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_single_image(model, cv_image, device, conf_thresh=0.5):
    rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
    img_tensor = F.to_tensor(rgb).unsqueeze(0).to(device)

    preds = model(img_tensor)[0]
    boxes = preds["boxes"].cpu().numpy()
    scores = preds["scores"].cpu().numpy()
    labels = preds["labels"].cpu().numpy()

    keep = scores >= conf_thresh
    return boxes[keep], scores[keep], labels[keep]


def draw_bounding_boxes(cv_image, boxes, scores, labels):
    annotated = cv_image.copy()
    for box, score, label in zip(boxes, scores, labels):
        x1, y1, x2, y2 = map(int, box)
        label_id = int(label)
        class_name = ID_TO_CLASS.get(label_id, f"ID-{label_id}")
        color = CLASS_COLORS.get(label_id, (0, 255, 255))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        caption = f"{class_name}: {score:.2f}"
        (tw, th), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(annotated, (x1, y1 - th - baseline - 4), (x1 + tw + 6, y1), color, -1)
        cv2.putText(annotated, caption, (x1 + 3, y1 - baseline - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    return annotated


def main():
    parser = argparse.ArgumentParser(description="Faster R-CNN: Test Single Image Detection")
    parser.add_argument("--image", type=str, default=None, help="Path to input image (defaults to a sample image)")
    parser.add_argument("--model-path", type=str, default=str(PROJECT_ROOT / "outputs" / "rcnn" / "best_model.pth"), help="Model weights")
    parser.add_argument("--conf-thresh", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "rcnn" / "test_results"), help="Save directory")
    args = parser.parse_args()

    model_path = Path(args.model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}. Train the model first!")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Faster R-CNN on {device}...")
    model = load_rcnn_detector(model_path, device)

    # If no image specified, use the first test image from dataset
    if args.image:
        img_path = Path(args.image)
    else:
        sample_img = PROJECT_ROOT / "Dataset" / "rcnn_dataset" / "JPEGImages" / "000000.jpg"
        if not sample_img.is_file():
            sample_img = next((PROJECT_ROOT / "Dataset" / "rcnn_dataset" / "JPEGImages").glob("*.jpg"))
        img_path = sample_img

    print(f"Testing on image: {img_path}")
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image at {img_path}")

    boxes, scores, labels = predict_single_image(model, img, device, args.conf_thresh)
    annotated = draw_bounding_boxes(img, boxes, scores, labels)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"result_{img_path.name}"
    cv2.imwrite(str(out_path), annotated)

    print(f"Detections found: {len(boxes)}")
    for b, s, l in zip(boxes, scores, labels):
        print(f"  - {ID_TO_CLASS.get(int(l), l)} ({s:.2f}) at [{int(b[0])}, {int(b[1])}, {int(b[2])}, {int(b[3])]}")
    print(f"Annotated result saved to: {out_path.resolve()}")


if __name__ == "__main__":
    main()

