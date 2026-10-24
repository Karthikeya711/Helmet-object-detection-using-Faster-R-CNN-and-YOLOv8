import sys
from pathlib import Path
import xml.etree.ElementTree as ET
import random
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLASS_TO_ID = {"hat": 1, "person": 2}
ID_TO_CLASS = {0: "background", 1: "hat", 2: "person"}


class HelmetRCNNDataset(Dataset):
    def __init__(self, data_dir=None, split="train", augment=False):
        if data_dir is None:
            self.root = PROJECT_ROOT / "Dataset" / "rcnn_dataset"
        else:
            self.root = Path(data_dir)

        self.image_dir = self.root / "JPEGImages"
        self.annotation_dir = self.root / "Annotations"
        self.split_dir = self.root / "ImageSets" / "Main"
        self.augment = augment

        split_file = self.split_dir / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")

        self.image_ids = [line.strip() for line in split_file.read_text().splitlines() if line.strip()]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        xml_path = self.annotation_dir / f"{image_id}.xml"

        if not xml_path.exists():
            raise FileNotFoundError(f"Annotation file not found: {xml_path}")

        tree = ET.parse(xml_path)
        root = tree.getroot()

        filename = root.findtext("filename")
        candidates = []
        if filename:
            candidates.append(self.image_dir / Path(filename).name)
        for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
            candidates.append(self.image_dir / f"{image_id}{ext}")

        image_path = next((p for p in candidates if p.is_file()), None)
        if image_path is None:
            raise FileNotFoundError(f"Image not found for ID: {image_id}")

        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        boxes = []
        labels = []

        for obj in root.findall("object"):
            name = obj.findtext("name")
            if name not in CLASS_TO_ID:
                continue  # skips dog or any non-target label

            box = obj.find("bndbox")
            if box is None:
                continue

            try:
                xmin = float(box.findtext("xmin"))
                ymin = float(box.findtext("ymin"))
                xmax = float(box.findtext("xmax"))
                ymax = float(box.findtext("ymax"))
            except (ValueError, TypeError):
                continue

            # Clamp coordinates to image boundaries
            xmin = max(0.0, min(xmin, width))
            xmax = max(0.0, min(xmax, width))
            ymin = max(0.0, min(ymin, height))
            ymax = max(0.0, min(ymax, height))

            # Discard invalid/degenerate boxes
            if xmax - xmin < 1.0 or ymax - ymin < 1.0:
                continue

            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(CLASS_TO_ID[name])

        # --- Dynamic Data Augmentations (Training Only) ---
        if self.augment:
            # 1. Random Horizontal Flip (50% probability)
            if random.random() > 0.5:
                image = F.hflip(image)
                flipped_boxes = []
                for b in boxes:
                    flipped_boxes.append([width - b[2], b[1], width - b[0], b[3]])
                boxes = flipped_boxes

            # 2. Random Brightness adjustment (30% probability)
            if random.random() < 0.3:
                factor = random.uniform(0.7, 1.3)
                image = F.adjust_brightness(image, factor)

            # 3. Random Gaussian Blur (20% probability)
            if random.random() < 0.2:
                sigma = random.uniform(0.5, 1.5)
                image = F.gaussian_blur(image, kernel_size=[5, 5], sigma=[sigma, sigma])

            # 4. Random Contrast adjustment (20% probability)
            if random.random() < 0.2:
                factor = random.uniform(0.8, 1.2)
                image = F.adjust_contrast(image, factor)

        image_tensor = F.to_tensor(image)

        if len(boxes) == 0:
            target_boxes = torch.zeros((0, 4), dtype=torch.float32)
            target_labels = torch.zeros((0,), dtype=torch.int64)
            area = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            target_boxes = torch.tensor(boxes, dtype=torch.float32)
            target_labels = torch.tensor(labels, dtype=torch.int64)
            area = (target_boxes[:, 2] - target_boxes[:, 0]) * (target_boxes[:, 3] - target_boxes[:, 1])
            iscrowd = torch.zeros((len(boxes),), dtype=torch.int64)

        target = {
            "boxes": target_boxes,
            "labels": target_labels,
            "image_id": torch.tensor([idx]),
            "area": area,
            "iscrowd": iscrowd,
        }

        return image_tensor, target


def rcnn_collate_fn(batch):
    return tuple(zip(*batch))


def get_rcnn_dataloader(data_dir=None, split="train", batch_size=4, shuffle=None, num_workers=2):
    is_train = split == "train"
    if shuffle is None:
        shuffle = is_train

    dataset = HelmetRCNNDataset(data_dir=data_dir, split=split, augment=is_train)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=rcnn_collate_fn,
        pin_memory=True,
    )
    return loader

