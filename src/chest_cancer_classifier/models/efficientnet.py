
import torch.nn as nn

from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)

from chest_cancer_classifier.constants.labels import CLASS_NAMES


def build_efficientnet_b0(
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool = True,
    dropout: float = 0.4
):

    weights = (
        EfficientNet_B0_Weights.DEFAULT
        if pretrained else None
    )

    model = efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features

    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes)
    )

    return model
