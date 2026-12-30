
import torch.nn as nn

from torchvision.models import (
    swin_v2_t,
    Swin_V2_T_Weights
)

from chest_cancer_classifier.constants.labels import CLASS_NAMES


def build_swin_v2_t(
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool = True,
    dropout: float = 0.4
):

    weights = (
        Swin_V2_T_Weights.DEFAULT
        if pretrained else None
    )

    model = swin_v2_t(weights=weights)

    in_features = model.head.in_features

    model.head = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes)
    )

    return model
