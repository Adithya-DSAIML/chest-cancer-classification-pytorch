from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]

ARTIFACTS_DIR = ROOT_DIR / "artifacts"

MODELS_DIR = ARTIFACTS_DIR / "models"

CONVNEXT_CHECKPOINT = (
    MODELS_DIR / "chest_ct_convnext_tiny_best.pth"
)