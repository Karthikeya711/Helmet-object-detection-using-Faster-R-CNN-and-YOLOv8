import sys
import argparse
from pathlib import Path
from ultralytics import YOLO

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent


def main():
    parser = argparse.ArgumentParser(description="YOLO: Real-Time Webcam Detection")
    parser.add_argument("--webcam", type=int, default=0, help="Webcam device index")
    parser.add_argument("--weights", type=str, default=str(PROJECT_ROOT / "outputs" / "yolo" / "train_run" / "weights" / "best.pt"), help="Trained weights")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.is_file():
        print(f"Error: YOLO weights not found at {weights_path}. Train the model first!")
        return

    model = YOLO(str(weights_path))
    print(f"Starting real-time YOLO detection on webcam {args.webcam}. Press 'q' to stop.")

    model.predict(source=args.webcam, show=True, conf=args.conf)


if __name__ == "__main__":
    main()

