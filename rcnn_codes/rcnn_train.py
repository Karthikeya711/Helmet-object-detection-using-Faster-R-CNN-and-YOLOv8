import sys
import os
import argparse
import time
import csv
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "outputs" / ".matplotlib"))

import matplotlib.pyplot as plt
import torch
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from rcnn_dataset import get_rcnn_dataloader
from rcnn_model import get_rcnn_model


def move_batch(images, targets, device):
    images = [img.to(device, non_blocking=True) for img in images]
    targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
    return images, targets


def train_one_epoch(model, optimizer, data_loader, device, scaler, epoch, total_epochs, log_interval=50):
    model.train()
    running_loss = 0.0
    start_time = time.time()
    total_steps = len(data_loader)

    for step, (images, targets) in enumerate(data_loader, start=1):
        valid_indices = [i for i, t in enumerate(targets) if len(t["boxes"]) > 0]
        if len(valid_indices) == 0:
            continue
        if len(valid_indices) < len(images):
            images = [images[i] for i in valid_indices]
            targets = [targets[i] for i in valid_indices]

        images, targets = move_batch(images, targets, device)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                loss_dict = model(images, targets)
                losses = sum(loss_dict.values())

            scaler.scale(losses).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss_dict = model(images, targets)
            losses = sum(loss_dict.values())
            losses.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

        loss_val = losses.item()
        running_loss += loss_val

        if step % log_interval == 0 or step == total_steps:
            elapsed = time.time() - start_time
            rate = step / elapsed if elapsed > 0 else 0
            eta_sec = (total_steps - step) / rate if rate > 0 else 0
            print(
                f"Epoch [{epoch}/{total_epochs}] | Step [{step}/{total_steps}] | "
                f"Loss: {loss_val:.4f} | ETA: {eta_sec:.0f}s",
                flush=True,
            )

    return running_loss / max(1, total_steps)


@torch.no_grad()
def evaluate_loss(model, data_loader, device):
    model.train()
    bn_modules = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    previous_bn_modes = [m.training for m in bn_modules]
    for m in bn_modules:
        m.eval()

    val_loss_sum = 0.0
    total_steps = len(data_loader)

    for images, targets in data_loader:
        valid_indices = [i for i, t in enumerate(targets) if len(t["boxes"]) > 0]
        if len(valid_indices) == 0:
            continue
        if len(valid_indices) < len(images):
            images = [images[i] for i in valid_indices]
            targets = [targets[i] for i in valid_indices]

        images, targets = move_batch(images, targets, device)

        with torch.amp.autocast(device_type="cuda", dtype=torch.float16 if device.type == "cuda" else torch.float32):
            loss_dict = model(images, targets)
            losses = sum(loss_dict.values())

        val_loss_sum += losses.item()

    for m, was_training in zip(bn_modules, previous_bn_modes):
        m.train(was_training)

    return val_loss_sum / max(1, total_steps)


def plot_training_curves(history, output_path):
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]

    plt.figure(figsize=(9, 5))
    plt.plot(epochs, train_loss, "o-", label="Train Loss", color="royalblue")
    plt.plot(epochs, val_loss, "s-", label="Val Loss", color="darkorange")
    plt.title("Faster R-CNN Training & Validation Loss", fontsize=14)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train Faster R-CNN on Helmet Dataset")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs to train")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.005, help="Initial learning rate")
    parser.add_argument("--num-workers", type=int, default=2, help="Worker count")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "rcnn"), help="Output directory")
    parser.add_argument("--resume", action="store_true", help="Resume from latest_checkpoint.pth")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    train_loader = get_rcnn_dataloader(split="train", batch_size=args.batch_size, num_workers=args.num_workers)
    val_loader = get_rcnn_dataloader(split="val", batch_size=args.batch_size, num_workers=args.num_workers)
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    model = get_rcnn_model(num_classes=3)
    model.to(device)

    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=args.lr, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    use_amp = (not args.no_amp) and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    if use_amp:
        print("Automatic Mixed Precision (AMP) enabled for fast GPU training.")

    start_epoch = 1
    best_val_loss = float("inf")
    history = []

    latest_ckpt = output_dir / "latest_checkpoint.pth"
    if args.resume and latest_ckpt.exists():
        print(f"Resuming from: {latest_ckpt}")
        ckpt = torch.load(latest_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        history = ckpt.get("history", [])
        best_val_loss = min([h["val_loss"] for h in history], default=float("inf"))
        print(f"Resumed from epoch {start_epoch}. Best previous val loss: {best_val_loss:.4f}")

    print("\nStarting Faster R-CNN Training...\n" + "=" * 50)
    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\n--- Epoch {epoch}/{args.epochs} --- (LR: {optimizer.param_groups[0]['lr']:.6f})")
        epoch_start = time.time()

        train_loss = train_one_epoch(
            model=model,
            optimizer=optimizer,
            data_loader=train_loader,
            device=device,
            scaler=scaler,
            epoch=epoch,
            total_epochs=args.epochs,
            log_interval=50,
        )

        val_loss = evaluate_loss(model=model, data_loader=val_loader, device=device)
        scheduler.step()

        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch} complete in {epoch_time/60:.1f}m | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(record)

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "history": history,
        }
        if scaler:
            ckpt_payload["scaler_state_dict"] = scaler.state_dict()
        torch.save(ckpt_payload, latest_ckpt)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), output_dir / "best_model.pth")
            print(f">>> Saved new best model checkpoint: {output_dir / 'best_model.pth'}")

        if history:
            with open(output_dir / "training_history.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
                writer.writeheader()
                writer.writerows(history)
        plot_training_curves(history, output_dir / "training_curves.png")

    print("\n" + "=" * 50)
    print("Training Complete!")
    print(f"Best Validation Loss: {best_val_loss:.4f}")
    print(f"Model saved to: {output_dir / 'best_model.pth'}")


if __name__ == "__main__":
    main()

