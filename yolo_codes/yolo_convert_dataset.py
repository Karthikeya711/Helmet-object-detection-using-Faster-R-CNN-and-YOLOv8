import sys
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET
import yaml

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

CLASS_TO_YOLO = {"hat": 0, "person": 1}


def convert_rcnn_to_yolo():
    voc_path = PROJECT_ROOT / "Dataset" / "rcnn_dataset"
    yolo_path = PROJECT_ROOT / "Dataset" / "yolo_dataset"

    img_dir = voc_path / "JPEGImages"
    ann_dir = voc_path / "Annotations"
    split_dir = voc_path / "ImageSets" / "Main"

    if not voc_path.exists():
        raise FileNotFoundError(f"RCNN dataset not found at {voc_path}")

    print(f"Converting RCNN VOC dataset to YOLO format at:\n  {yolo_path}\n")

    for split in ["train", "val", "test"]:
        dst_img_dir = yolo_path / "images" / split
        dst_lbl_dir = yolo_path / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        split_file = split_dir / f"{split}.txt"
        if not split_file.exists():
            continue

        image_ids = [line.strip() for line in split_file.read_text().splitlines() if line.strip()]
        print(f"Processing '{split}' split ({len(image_ids)} images)...")

        for img_id in image_ids:
            xml_file = ann_dir / f"{img_id}.xml"
            if not xml_file.exists():
                continue

            tree = ET.parse(xml_file)
            root = tree.getroot()

            # Locate image file
            src_img = None
            filename = root.findtext("filename")
            if filename and (img_dir / Path(filename).name).is_file():
                src_img = img_dir / Path(filename).name
            else:
                for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
                    cand = img_dir / f"{img_id}{ext}"
                    if cand.is_file():
                        src_img = cand
                        break

            if src_img is None:
                continue

            # Read width & height
            size = root.find("size")
            if size is not None and size.findtext("width") and size.findtext("height"):
                width = float(size.findtext("width"))
                height = float(size.findtext("height"))
            else:
                from PIL import Image
                with Image.open(src_img) as im:
                    width, height = im.size

            if width <= 0 or height <= 0:
                continue

            dst_img = dst_img_dir / src_img.name
            dst_txt = dst_lbl_dir / f"{src_img.stem}.txt"

            # Parse bounding boxes
            yolo_lines = []
            for obj in root.findall("object"):
                name = obj.findtext("name")
                if name not in CLASS_TO_YOLO:
                    continue  # strictly skip dog or non-targets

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

                xmin = max(0.0, min(xmin, width))
                xmax = max(0.0, min(xmax, width))
                ymin = max(0.0, min(ymin, height))
                ymax = max(0.0, min(ymax, height))

                box_w = xmax - xmin
                box_h = ymax - ymin
                if box_w <= 1 or box_h <= 1:
                    continue

                x_center = (xmin + box_w / 2.0) / width
                y_center = (ymin + box_h / 2.0) / height
                norm_w = box_w / width
                norm_h = box_h / height
                cls_id = CLASS_TO_YOLO[name]

                yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

            with open(dst_txt, "w") as f:
                f.write("\n".join(yolo_lines) + "\n")

            if not dst_img.exists():
                shutil.copy2(src_img, dst_img)

    # Generate data.yaml with forward slashes for cross-platform compatibility
    data_yaml_content = {
        "path": str(yolo_path.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "hat", 1: "person"}
    }
    with open(yolo_path / "data.yaml", "w") as f:
        yaml.safe_dump(data_yaml_content, f, sort_keys=False)

    print(f"\nYOLO dataset conversion complete!")
    print(f"Dataset location: {yolo_path.resolve()}")
    print(f"Config file: {yolo_path / 'data.yaml'}")


if __name__ == "__main__":
    convert_rcnn_to_yolo()

