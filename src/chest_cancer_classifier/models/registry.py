from chest_cancer_classifier.models.cnn import build_custom_cnn
from chest_cancer_classifier.models.resnet import build_resnet50
from chest_cancer_classifier.models.densenet import build_densenet121
from chest_cancer_classifier.models.efficientnet import build_efficientnet_b0
from chest_cancer_classifier.models.convnext import build_convnext_tiny
from chest_cancer_classifier.models.swin import build_swin_v2_t


# --------------------------------------------------
# Model builders
# --------------------------------------------------

MODEL_BUILDERS = {
    "cnn": build_custom_cnn,
    "resnet50": build_resnet50,
    "densenet121": build_densenet121,
    "efficientnet_b0": build_efficientnet_b0,
    "convnext_tiny": build_convnext_tiny,
    "swin_v2_t": build_swin_v2_t,
}


# --------------------------------------------------
# Model aliases
# --------------------------------------------------

MODEL_ALIASES = {
    "custom_cnn": "cnn",
    "chest_ct_cnn": "cnn",

    "efficientnet": "efficientnet_b0",
    "convnext": "convnext_tiny",
    "swin": "swin_v2_t",
}


# --------------------------------------------------
# Classification head prefixes
# --------------------------------------------------

HEAD_PREFIXES = {
    "resnet50": "fc.",
    "densenet121": "classifier.",
    "efficientnet_b0": "classifier.",
    "convnext_tiny": "classifier.",
    "swin_v2_t": "head.",
}


# --------------------------------------------------
# Model name normalization
# --------------------------------------------------

def normalize_model_name(model_name: str) -> str:

    model_name = (
        model_name
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    return MODEL_ALIASES.get(
        model_name,
        model_name
    )