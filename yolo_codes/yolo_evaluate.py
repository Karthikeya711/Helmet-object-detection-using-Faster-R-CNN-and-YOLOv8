import sys
import argparse
from pathlib import Path
from ultralytics import YOLO

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO on Test Split")
    parser.add_argument("--weights", type=str, default=str(PROJECT_ROOT / "outputs" / "yolo" / "train_run" / "weights" / "best.pt"), help="Trained YOLO weights")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.is_file():
        print(f"Error: YOLO weights not found at {weights_path}. Train the model first!")
        return

    data_yaml = PROJECT_ROOT / "Dataset" / "yolo_dataset" / "data.yaml"
    if not data_yaml.is_file():
        print(f"Error: YOLO data config not found at: {data_yaml}")
        return

    model = YOLO(str(weights_path))
    print(f"Evaluating YOLO on test set using {weights_path}...")

    metrics = model.val(
        data=str(data_yaml),
        split="test",
        batch=args.batch_size,
        imgsz=args.imgsz,
    )

    print("\n" + "=" * 45)
    print("           YOLO EVALUATION RESULTS            ")
    print("=" * 45)
    print(f"mAP@50-95 : {metrics.box.map:.4f}")
    print(f"mAP@50    : {metrics.box.map50:.4f}")
    print(f"mAP@75    : {metrics.box.map75:.4f}")
    print("=" * 45)


if __name__ == "__main__":
    main()

