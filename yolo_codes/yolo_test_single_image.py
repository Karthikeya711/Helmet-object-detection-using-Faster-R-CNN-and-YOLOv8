import sys
import argparse
from pathlib import Path
from ultralytics import YOLO
import cv2

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent


def main():
    parser = argparse.ArgumentParser(description="YOLO: Test Single Image Detection")
    parser.add_argument("--image", type=str, default=None, help="Input image path (defaults to a sample image)")
    parser.add_argument("--weights", type=str, default=str(PROJECT_ROOT / "outputs" / "yolo" / "train_run" / "weights" / "best.pt"), help="Trained weights")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "yolo" / "test_results"), help="Save directory")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.is_file():
        print(f"Error: YOLO weights not found at {weights_path}. Train the model first!")
        return

    model = YOLO(str(weights_path))

    if args.image:
        img_path = Path(args.image)
    else:
        sample_img = PROJECT_ROOT / "Dataset" / "rcnn_dataset" / "JPEGImages" / "000000.jpg"
        if not sample_img.is_file():
            sample_img = next((PROJECT_ROOT / "Dataset" / "rcnn_dataset" / "JPEGImages").glob("*.jpg"))
        img_path = sample_img

    print(f"Running YOLO detection on: {img_path}")
    results = model.predict(source=str(img_path), conf=args.conf)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"yolo_result_{img_path.name}"

    for r in results:
        # Plot rendered image with bounding boxes
        annotated = r.plot()
        cv2.imwrite(str(out_file), annotated)

    print(f"Annotated result saved to: {out_file.resolve()}")


if __name__ == "__main__":
    main()

