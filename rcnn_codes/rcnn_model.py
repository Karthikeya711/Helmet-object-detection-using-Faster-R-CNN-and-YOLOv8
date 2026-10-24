from pathlib import Path
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth"


def get_rcnn_model(num_classes=3, weights_path=None, pretrained=True):
    """
    Constructs Faster R-CNN with ResNet-50-FPN backbone and replaces the classification head.
    
    num_classes: 3 (0=background, 1=hat, 2=person)
    weights_path: path to the local COCO pretrained checkpoint
    pretrained: whether to initialize weights from COCO
    """
    if weights_path is None:
        weights_path = DEFAULT_WEIGHTS_PATH
    else:
        weights_path = Path(weights_path)

    model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)

    if pretrained and weights_path.is_file():
        print(f"Loading pretrained COCO weights from {weights_path}...")
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        print("Pretrained weights loaded successfully.")
    elif pretrained:
        print(f"Warning: Pretrained weights '{weights_path}' not found. Initializing randomly.")

    # Swap output predictor head for our 3 target classes
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


if __name__ == "__main__":
    m = get_rcnn_model()
    print("Faster R-CNN initialized with 3 classes.")

