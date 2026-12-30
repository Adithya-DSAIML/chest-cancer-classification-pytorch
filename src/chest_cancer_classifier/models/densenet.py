
import torch.nn as nn

from torchvision.models import (
    densenet121,
    DenseNet121_Weights
)

from chest_cancer_classifier.constants.labels import CLASS_NAMES


def build_densenet121(
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool = True,
    dropout: float = 0.4
):

    weights = (
        DenseNet121_Weights.DEFAULT
        if pretrained else None
    )

    model = densenet121(weights=weights)

    in_features = model.classifier.in_features

    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes)
    )

    return model
