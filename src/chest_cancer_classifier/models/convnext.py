from torch import nn
from torchvision.models import (convnext_tiny, ConvNeXt_Tiny_Weights)

from chest_cancer_classifier.constants.labels import CLASS_NAMES

def build_convnext_tiny(num_classes: int = len(CLASS_NAMES), dropout: int = 0.4, pretrained:bool = True, freeze_backbone:bool = True):
    """
    Build a ConvNeXt-Tiny classifier.

    Args:
        num_classes: Number of output classes.
        dropout: Dropout probability.
        pretrained: Whether to initialize using ImageNet weights.
        freeze_backbone: Whether to freeze most backbone parameters.

    Returns:
        A torchvision ConvNeXt-Tiny model with a modified classifier.
    """

    weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None

    model = convnext_tiny(weights=weights)

    in_features = model.classifier[2].in_features

    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features=in_features,out_features=num_classes)
        )

    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False


        for parameter in model.features[-2:].parameters():
            parameter.requires_grad = True

        for parameter in model.classifier[0].parameters():
            parameter.requires_grad = True

        for parameter in model.classifier[2].parameters():
            parameter.requires_grad = True

    return model
