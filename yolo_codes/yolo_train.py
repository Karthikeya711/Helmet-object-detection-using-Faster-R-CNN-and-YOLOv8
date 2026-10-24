import sys
import argparse
from pathlib import Path
from ultralytics import YOLO
import torch

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent


def main():
    parser = argparse.ArgumentParser(description="Train YOLO on Helmet Dataset")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Pretrained YOLO model (e.g. yolov8n.pt, yolov8s.pt)")
    parser.add_argument("--epochs", type=int, default=15, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--project", type=str, default=str(PROJECT_ROOT / "outputs" / "yolo"), help="Save project directory")
    parser.add_argument("--name", type=str, default="train_run", help="Run name")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader workers (default 2 for Windows stability)")
    parser.add_argument("--resume", action="store_true", help="Resume training from last.pt")
    args = parser.parse_args()

    data_yaml = PROJECT_ROOT / "Dataset" / "yolo_dataset" / "data.yaml"
    if not data_yaml.is_file():
        print(f"Error: YOLO data config not found at: {data_yaml}")
        print("Please run 'python yolo_codes/yolo_convert_dataset.py' first to build the YOLO dataset.")
        return

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    last_weights = Path(args.project) / args.name / "weights" / "last.pt"
    if args.resume and last_weights.is_file():
        print(f"Resuming YOLO training from: {last_weights}")
        model = YOLO(str(last_weights))
        results = model.train(resume=True, workers=args.workers)
    else:
        print(f"Loading YOLO model: {args.model}...")
        model = YOLO(args.model)

        print("Starting YOLO Training...")
        results = model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            batch=args.batch_size,
            imgsz=args.imgsz,
            device=device,
            workers=args.workers,
            project=args.project,
            name=args.name,
            seed=42,
        )

    print("\nYOLO Training Complete!")
    print(f"Checkpoints and metrics saved under: {Path(args.project) / args.name}")


if __name__ == "__main__":
    main()

