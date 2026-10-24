import sys
import argparse
from pathlib import Path
import cv2
import torch

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from rcnn_test_single_image import load_rcnn_detector, predict_single_image, draw_bounding_boxes


def main():
    parser = argparse.ArgumentParser(description="Faster R-CNN: Real-Time Webcam Detection")
    parser.add_argument("--webcam", type=int, default=0, help="Webcam device index")
    parser.add_argument("--model-path", type=str, default=str(PROJECT_ROOT / "outputs" / "rcnn" / "best_model.pth"), help="Model weights")
    parser.add_argument("--conf-thresh", type=float, default=0.5, help="Confidence threshold")
    args = parser.parse_args()

    model_path = Path(args.model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}. Train the model first!")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Faster R-CNN on {device}...")
    model = load_rcnn_detector(model_path, device)

    cap = cv2.VideoCapture(args.webcam)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.webcam}")

    print(f"Webcam active. Press 'q' to exit window.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        boxes, scores, labels = predict_single_image(model, frame, device, args.conf_thresh)
        annotated = draw_bounding_boxes(frame, boxes, scores, labels)

        cv2.imshow("Faster R-CNN - Helmet Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

