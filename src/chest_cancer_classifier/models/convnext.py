
import torch.nn as nn

from torchvision.models import (
    convnext_tiny,
    ConvNeXt_Tiny_Weights
)

from chest_cancer_classifier.constants.labels import CLASS_NAMES


def build_convnext_tiny(
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool = True,
    dropout: float = 0.4
):

    weights = (
        ConvNeXt_Tiny_Weights.DEFAULT
        if pretrained else None
    )

    model = convnext_tiny(weights=weights)

    in_features = model.classifier[2].in_features

    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes)
    )

    return model