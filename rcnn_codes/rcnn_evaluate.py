import sys
import argparse
from pathlib import Path
import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from rcnn_dataset import get_rcnn_dataloader, ID_TO_CLASS
from rcnn_model import get_rcnn_model


@torch.no_grad()
def evaluate_rcnn(model, test_loader, device):
    metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True)
    model.eval()

    total_batches = len(test_loader)
    print("Evaluating Faster R-CNN on the test dataset...")

    for i, (images, targets) in enumerate(test_loader, start=1):
        images = [img.to(device) for img in images]
        
        # Use AMP (FP16) during evaluation to drastically reduce VRAM usage
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16 if device.type == "cuda" else torch.float32):
            predictions = model(images)

        preds_formatted = []
        for p in predictions:
            preds_formatted.append({
                "boxes": p["boxes"].detach().cpu(),
                "scores": p["scores"].detach().cpu(),
                "labels": p["labels"].detach().cpu(),
            })

        targets_formatted = []
        for t in targets:
            targets_formatted.append({
                "boxes": t["boxes"],
                "labels": t["labels"],
            })

        metric.update(preds_formatted, targets_formatted)

        # Clear unused tensors from VRAM
        del images, predictions
        if device.type == "cuda" and i % 20 == 0:
            torch.cuda.empty_cache()

        if i % 50 == 0 or i == total_batches:
            print(f"Evaluated [{i}/{total_batches}] batches...", flush=True)

    results = metric.compute()
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate Faster R-CNN on Test Split")
    parser.add_argument("--model-path", type=str, default=str(PROJECT_ROOT / "outputs" / "rcnn" / "best_model.pth"), help="Trained weights")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size (default 2 to prevent CUDA OOM)")
    parser.add_argument("--num-workers", type=int, default=2, help="Worker count")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model_path = Path(args.model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Train the model first!")

    model = get_rcnn_model(num_classes=3, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.to(device)

    test_loader = get_rcnn_dataloader(split="test", batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    print(f"Loaded {len(test_loader.dataset)} test images.")

    results = evaluate_rcnn(model, test_loader, device)

    print("\n" + "=" * 45)
    print("      FASTER R-CNN EVALUATION RESULTS        ")
    print("=" * 45)
    print(f"mAP (IoU 0.50:0.95) : {results['map'].item():.4f}")
    print(f"mAP@50              : {results['map_50'].item():.4f}")
    print(f"mAP@75              : {results['map_75'].item():.4f}")

    if "map_per_class" in results and results["map_per_class"].numel() > 0:
        print("\nPer-Class AP (IoU 0.50:0.95):")
        classes = results.get("classes", torch.tensor([1, 2]))
        for idx, cls_id in enumerate(classes.tolist()):
            cls_name = ID_TO_CLASS.get(cls_id, f"Class {cls_id}")
            ap_val = results["map_per_class"][idx].item()
            print(f"  - {cls_name:10s}: {ap_val:.4f}")
    print("=" * 45)


if __name__ == "__main__":
    main()

