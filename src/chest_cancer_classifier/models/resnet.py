
import torch.nn as nn

from torchvision.models import (
    resnet50,
    ResNet50_Weights
)

from chest_cancer_classifier.constants.labels import CLASS_NAMES


def build_resnet50(
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool = True,
    dropout: float = 0.4
):

    weights = (
        ResNet50_Weights.DEFAULT
        if pretrained else None
    )

    model = resnet50(weights=weights)

    in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes)
    )

    return model
