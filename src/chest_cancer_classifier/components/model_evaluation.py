
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from contextlib import nullcontext

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from chest_cancer_classifier import logger
from chest_cancer_classifier.constants.labels import CLASS_NAMES


def load_model_checkpoint(
    model,
    checkpoint_path: Path,
    device: torch.device,
    strict: bool = True
) -> dict:
    """
    Load a trained model checkpoint.

    Supports the checkpoint structure created by fit_model().
    """

    checkpoint_path = Path(checkpoint_path)
    device = torch.device(device)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "Invalid checkpoint format."
        )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain model_state_dict."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=strict
    )

    model = model.to(device)
    model.eval()

    logger.info(
        "Checkpoint loaded successfully: %s",
        checkpoint_path
    )

    return checkpoint


def predict_model(
    model,
    loader,
    device,
    use_amp=None
):
    """
    Generate predictions and class probabilities.

    Returns:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        y_prob: Predicted class probabilities.
    """

    device = torch.device(device)

    if use_amp is None:
        use_amp = device.type == "cuda"

    if use_amp and device.type != "cuda":
        raise ValueError(
            "AMP evaluation is supported only on CUDA."
        )

    model = model.to(device)
    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(
                device,
                non_blocking=True
            )

            amp_context = (
                torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                )
                if use_amp
                else nullcontext()
            )

            with amp_context:
                outputs = model(images)

            # Use float32 for probability calculation.
            probabilities = torch.softmax(
                outputs.float(),
                dim=1
            )

            predictions = outputs.argmax(dim=1)

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    if not all_labels:
        raise RuntimeError(
            "No predictions were generated."
        )

    y_true = np.asarray(
        all_labels,
        dtype=np.int64
    )

    y_pred = np.asarray(
        all_predictions,
        dtype=np.int64
    )

    y_prob = np.asarray(
        all_probabilities,
        dtype=np.float32
    )

    return y_true, y_pred, y_prob


def evaluate_model(
    model,
    loader,
    device,
    model_name: str = "Model",
    use_amp=None,
    class_names=None
):
    """
    Evaluate an individual model.

    Calculates:
        Accuracy
        Macro precision
        Macro recall
        Macro F1
        Weighted F1
        Classification report
        Confusion matrix
    """

    if class_names is None:
        class_names = CLASS_NAMES

    num_classes = len(class_names)

    labels = np.arange(num_classes)

    y_true, y_pred, y_prob = predict_model(
        model=model,
        loader=loader,
        device=device,
        use_amp=use_amp
    )

    # -------------------------
    # Classification metrics
    # -------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    macro_precision = precision_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0
    )

    # -------------------------
    # Classification report
    # -------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        digits=4,
        zero_division=0,
        output_dict=True
    )

    # -------------------------
    # Confusion matrix
    # -------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    metrics = {
        "model": model_name,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    }

    logger.info(
        "%s evaluation completed | Accuracy: %.4f | Macro F1: %.4f",
        model_name,
        accuracy,
        macro_f1
    )

    return {
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "confusion_matrix": cm,
        "classification_report": report
    }


def evaluate_models(
    models: dict,
    device,
    use_amp=None,
    class_names=None
):
    """
    Evaluate multiple trained models.

    Expected structure:

        models = {
            "ConvNeXt-Tiny": (
                model,
                test_loader,
                checkpoint_path
            )
        }

    Returns:
        results_df: Model comparison DataFrame.
        predictions: Individual model evaluation outputs.
    """

    results = []
    predictions = {}

    for model_name, (
        model,
        test_loader,
        checkpoint_path
    ) in models.items():

        logger.info(
            "Evaluating model: %s",
            model_name
        )

        # Load best validation-loss checkpoint.
        checkpoint = load_model_checkpoint(
            model=model,
            checkpoint_path=checkpoint_path,
            device=device
        )

        # Evaluate on held-out test data.
        evaluation = evaluate_model(
            model=model,
            loader=test_loader,
            device=device,
            model_name=model_name,
            use_amp=use_amp,
            class_names=class_names
        )

        # Store evaluation results.
        predictions[model_name] = evaluation

        results.append(
            evaluation["metrics"]
        )

        print(f"\n{model_name}")
        print("-" * 65)

        print(
            f"Checkpoint epoch: {checkpoint['epoch']}"
        )

        print(
            f"Validation loss: "
            f"{checkpoint['best_val_loss']:.4f}"
        )

        print(
            classification_report(
                evaluation["y_true"],
                evaluation["y_pred"],
                labels=np.arange(
                    len(class_names or CLASS_NAMES)
                ),
                target_names=class_names or CLASS_NAMES,
                digits=4,
                zero_division=0
            )
        )

    results_df = pd.DataFrame(results)

    if not results_df.empty:
        results_df = (
            results_df
            .sort_values(
                "macro_f1",
                ascending=False
            )
            .reset_index(drop=True)
        )

    return results_df, predictions
