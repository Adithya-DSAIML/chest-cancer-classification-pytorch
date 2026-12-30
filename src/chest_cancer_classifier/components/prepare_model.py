
import torch.nn as nn

from chest_cancer_classifier import logger

from chest_cancer_classifier.constants.labels import CLASS_NAMES

from chest_cancer_classifier.models.cnn import build_custom_cnn
from chest_cancer_classifier.models.resnet import build_resnet50
from chest_cancer_classifier.models.densenet import build_densenet121
from chest_cancer_classifier.models.efficientnet import build_efficientnet_b0
from chest_cancer_classifier.models.convnext import build_convnext_tiny
from chest_cancer_classifier.models.swin import build_swin_v2_t

from chest_cancer_classifier.models.registry import (
    MODEL_BUILDERS,
    normalize_model_name
)


def configure_trainable_layers(
    model: nn.Module,
    model_name: str
) -> nn.Module:
    """
    Freeze the complete backbone and selectively
    unfreeze architecture-specific layers.

    The classification head remains trainable.
    """

    # Freeze all parameters first.
    for parameter in model.parameters():
        parameter.requires_grad = False

    if model_name == "cnn":

        raise ValueError(
            "Custom CNN does not support backbone freezing."
        )

    elif model_name == "resnet50":

        for parameter in model.layer4.parameters():
            parameter.requires_grad = True

        head = model.fc

    elif model_name == "densenet121":

        for parameter in model.features.denseblock4.parameters():
            parameter.requires_grad = True

        for parameter in model.features.norm5.parameters():
            parameter.requires_grad = True

        head = model.classifier

    elif model_name == "efficientnet_b0":

        for parameter in model.features[-2:].parameters():
            parameter.requires_grad = True

        head = model.classifier

    elif model_name == "convnext_tiny":

        for parameter in model.features[-2:].parameters():
            parameter.requires_grad = True

        for parameter in model.classifier[0].parameters():
            parameter.requires_grad = True

        head = model.classifier[2]

    elif model_name == "swin_v2_t":

        for parameter in model.features[-2:].parameters():
            parameter.requires_grad = True

        for parameter in model.norm.parameters():
            parameter.requires_grad = True

        head = model.head

    else:

        raise ValueError(
            f"Unsupported model architecture: {model_name}"
        )

    # Keep classification head trainable.
    for parameter in head.parameters():
        parameter.requires_grad = True

    return model


def get_parameter_counts(model: nn.Module) -> dict:
    """
    Calculate total and trainable model parameters.
    """

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "frozen_parameters": (
            total_parameters - trainable_parameters
        )
    }


def prepare_model(
    model_name: str,
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool | None = None,
    freeze_backbone: bool | None = None,
    dropout: float | None = None,
    device=None
):
    """
    Prepare a selected classification model.

    Args:
        model_name: Architecture identifier.
        num_classes: Number of output classes.
        pretrained: Use pretrained ImageNet weights.
        freeze_backbone: Apply selective fine-tuning.
        dropout: Classification head dropout.
        device: Optional PyTorch device.

    Returns:
        Prepared PyTorch model.
    """

    model_name = normalize_model_name(model_name)

    if model_name not in MODEL_BUILDERS:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available models: {list(MODEL_BUILDERS.keys())}"
        )

    is_custom_cnn = model_name == "cnn"

    # Default configurations.
    if pretrained is None:
        pretrained = not is_custom_cnn

    if freeze_backbone is None:
        freeze_backbone = not is_custom_cnn

    if dropout is None:
        dropout = 0.3 if is_custom_cnn else 0.4

    if is_custom_cnn and pretrained:
        raise ValueError(
            "Custom CNN does not use pretrained weights."
        )

    if is_custom_cnn and freeze_backbone:
        raise ValueError(
            "Custom CNN has no pretrained backbone to freeze."
        )

    logger.info("Preparing model: %s", model_name)

    # Build the selected architecture.
    if is_custom_cnn:

        model = build_custom_cnn(
            num_classes=num_classes,
            dropout=dropout
        )

    else:

        model = MODEL_BUILDERS[model_name](
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout
        )

    # Apply fine-tuning strategy.
    if freeze_backbone:

        model = configure_trainable_layers(
            model=model,
            model_name=model_name
        )

    # Move model to the requested device.
    if device is not None:
        model = model.to(device)

    # Calculate parameter counts.
    parameter_counts = get_parameter_counts(model)

    logger.info(
        "Total parameters: %s",
        f"{parameter_counts['total_parameters']:,}"
    )

    logger.info(
        "Trainable parameters: %s",
        f"{parameter_counts['trainable_parameters']:,}"
    )

    logger.info(
        "Frozen parameters: %s",
        f"{parameter_counts['frozen_parameters']:,}"
    )

    logger.info(
        "Model preparation completed: %s",
        model_name
    )

    return model