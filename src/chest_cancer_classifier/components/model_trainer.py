
from contextlib import nullcontext
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from chest_cancer_classifier import logger
from chest_cancer_classifier.constants.labels import (
    CLASS_NAMES,
    CLASS_TO_IDX
)

from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from chest_cancer_classifier.models.registry import (
    HEAD_PREFIXES,
    normalize_model_name
)


def build_optimizer(
    model,
    model_name: str,
    learning_rate: float = 3e-4,
    backbone_lr: float = 1e-5,
    head_lr: float = 1e-4,
    weight_decay: float = 1e-4,
):
    """
    Create AdamW with architecture-aware parameter groups.

    Custom CNN:
        One learning rate for the entire model.

    Pretrained architectures:
        Separate learning rates for backbone and head.
    """

    model_name = normalize_model_name(model_name)

    trainable_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise ValueError("The model has no trainable parameters.")

    if model_name == "cnn":

        return AdamW(
            [parameter for _, parameter in trainable_parameters],
            lr=learning_rate,
            weight_decay=weight_decay
        )

    head_prefix = HEAD_PREFIXES.get(model_name)

    if head_prefix is None:
        raise ValueError(
            f"Unknown architecture: {model_name}"
        )

    backbone_parameters = [
        parameter
        for name, parameter in trainable_parameters
        if not name.startswith(head_prefix)
    ]

    head_parameters = [
        parameter
        for name, parameter in trainable_parameters
        if name.startswith(head_prefix)
    ]

    parameter_groups = []

    if backbone_parameters:
        parameter_groups.append({
            "params": backbone_parameters,
            "lr": backbone_lr,
            "name": "backbone"
        })

    if head_parameters:
        parameter_groups.append({
            "params": head_parameters,
            "lr": head_lr,
            "name": "head"
        })

    optimizer = AdamW(
        parameter_groups,
        weight_decay=weight_decay
    )

    return optimizer


def build_scheduler(
    optimizer,
    epochs: int,
    eta_min: float = 0.0
):
    """Create CosineAnnealingLR scheduler."""

    return CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=eta_min
    )


def build_criterion(
    class_weights=None,
    device=None
):
    """Create weighted CrossEntropyLoss."""

    if class_weights is not None and device is not None:
        class_weights = class_weights.to(device)

    return nn.CrossEntropyLoss(
        weight=class_weights
    )


def run_epoch(
    model,
    loader,
    criterion,
    device="cpu",
    optimizer=None,
    scaler=None,
    use_amp=False,
    num_classes=len(CLASS_NAMES),
    freeze_batchnorm=False,
    max_grad_norm=1.0
):
    """
    Execute one training or validation epoch.

    optimizer=None means evaluation mode.
    optimizer supplied means training mode.
    """

    device = torch.device(device)

    is_training = optimizer is not None

    if not isinstance(criterion, nn.CrossEntropyLoss):
        raise TypeError(
            "criterion must be nn.CrossEntropyLoss."
        )

    if criterion.reduction != "mean":
        raise ValueError(
            "criterion must use reduction='mean'."
        )

    if use_amp and device.type != "cuda":
        raise ValueError(
            "AMP is enabled only for CUDA in this trainer."
        )

    if use_amp and is_training and scaler is None:
        raise ValueError(
            "GradScaler is required when AMP is enabled."
        )

    # Set model mode.
    if is_training:

        model.train()

        # Freeze BatchNorm running statistics when required.
        if freeze_batchnorm:

            for module in model.modules():

                if isinstance(module, nn.BatchNorm2d):
                    module.eval()

    else:
        model.eval()

    running_loss = 0.0
    total_samples = 0
    total_loss_weight = 0.0

    all_labels = []
    all_predictions = []

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        valid_mask = (
            labels != criterion.ignore_index
        )

        if not valid_mask.any().item():
            continue

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        amp_context = (
            torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            )
            if use_amp
            else nullcontext()
        )

        with torch.set_grad_enabled(is_training):

            with amp_context:
                outputs = model(images)
                loss = criterion(outputs, labels)

            if is_training:

                if use_amp:

                    scaler.scale(loss).backward()

                    scaler.unscale_(optimizer)

                else:
                    loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=max_grad_norm
                )

                if use_amp:

                    scaler.step(optimizer)
                    scaler.update()

                else:
                    optimizer.step()

        # Aggregate weighted loss correctly across batches.
        batch_loss_weight = (
            criterion.weight[labels[valid_mask]].sum().item()
            if criterion.weight is not None
            else valid_mask.sum().item()
        )

        if batch_loss_weight <= 0:
            raise ValueError(
                "Batch loss weight must be positive."
            )

        running_loss += (
            loss.detach().item() * batch_loss_weight
        )

        total_loss_weight += batch_loss_weight

        total_samples += valid_mask.sum().item()

        predictions = outputs.argmax(dim=1)

        all_labels.extend(
            labels[valid_mask].detach().cpu().numpy()
        )

        all_predictions.extend(
            predictions[valid_mask].detach().cpu().numpy()
        )

    if total_samples == 0 or total_loss_weight == 0:
        raise RuntimeError(
            "DataLoader produced no valid samples."
        )

    epoch_loss = running_loss / total_loss_weight

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        labels=np.arange(num_classes),
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        labels=np.arange(num_classes),
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=np.arange(num_classes),
        average="macro",
        zero_division=0
    )

    return {
        "loss": epoch_loss,
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": macro_f1
    }


def fit_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    device,
    num_classes=len(CLASS_NAMES),
    class_mapping=None,
    epochs=50,
    patience=12,
    min_delta=1e-4,
    checkpoint_path="chest_ct_model_best.pth",
    freeze_batchnorm=False,
    use_amp=None,
    max_grad_norm=1.0,
    model_name=None
):
    """
    Train a model with validation, early stopping
    and independent best-loss and best-F1 checkpoints.

    Returns:
        history_df: Training history DataFrame.
        best_epoch: Epoch with best validation loss.
        best_val_loss: Best validation loss.
    """

    device = torch.device(device)

    model = model.to(device)
    criterion = criterion.to(device)

    if class_mapping is None:
        class_mapping = CLASS_TO_IDX.copy()

    if epochs <= 0:
        raise ValueError("epochs must be positive.")

    if patience <= 0:
        raise ValueError("patience must be positive.")

    if min_delta < 0:
        raise ValueError("min_delta cannot be negative.")

    if use_amp is None:
        use_amp = device.type == "cuda"

    if use_amp and device.type != "cuda":
        raise ValueError("AMP is supported only on CUDA.")

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    checkpoint_path = Path(checkpoint_path)

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    f1_checkpoint_path = checkpoint_path.with_name(
        f"{checkpoint_path.stem}_macro_f1"
        f"{checkpoint_path.suffix}"
    )

    # Training history.
    history = {
        "train_loss": [],
        "val_loss": [],

        "train_accuracy": [],
        "val_accuracy": [],

        "train_macro_precision": [],
        "val_macro_precision": [],

        "train_macro_recall": [],
        "val_macro_recall": [],

        "train_macro_f1": [],
        "val_macro_f1": [],

        "learning_rate": [],
        "head_learning_rate": []
    }

    # Best validation-loss tracking.
    best_val_loss = float("inf")
    best_epoch = 0

    epochs_without_improvement = 0

    best_model_state = None

    # Best macro-F1 tracking.
    best_val_f1 = -float("inf")
    best_f1_epoch = 0

    # Model identification for checkpoint metadata.
    checkpoint_model_name = (
        model_name
        if model_name is not None
        else model.__class__.__name__
    )

    logger.info("Starting model training.")
    logger.info("Model: %s", checkpoint_model_name)
    logger.info("Device: %s", device)
    logger.info("AMP enabled: %s", use_amp)
    logger.info("BatchNorm frozen: %s", freeze_batchnorm)

    print("-" * 100)

    for epoch in range(1, epochs + 1):

        # Capture learning rates before scheduler update.
        current_lrs = {
            group.get("name", f"group_{idx}"): group["lr"]
            for idx, group in enumerate(optimizer.param_groups)
        }

        # Support both named parameter groups and ordinary groups.
        backbone_lr = current_lrs.get(
            "backbone",
            optimizer.param_groups[0]["lr"]
        )

        head_lr = current_lrs.get("head")

        if head_lr is None and len(optimizer.param_groups) > 1:
            head_lr = optimizer.param_groups[1]["lr"]

        # -------------------------
        # Training
        # -------------------------

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
            num_classes=num_classes,
            freeze_batchnorm=freeze_batchnorm,
            max_grad_norm=max_grad_norm
        )

        # -------------------------
        # Validation
        # -------------------------

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            num_classes=num_classes
        )

        # -------------------------
        # Record history
        # -------------------------

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])

        history["train_accuracy"].append(
            train_metrics["accuracy"]
        )

        history["val_accuracy"].append(
            val_metrics["accuracy"]
        )

        history["train_macro_precision"].append(
            train_metrics["macro_precision"]
        )

        history["val_macro_precision"].append(
            val_metrics["macro_precision"]
        )

        history["train_macro_recall"].append(
            train_metrics["macro_recall"]
        )

        history["val_macro_recall"].append(
            val_metrics["macro_recall"]
        )

        history["train_macro_f1"].append(
            train_metrics["macro_f1"]
        )

        history["val_macro_f1"].append(
            val_metrics["macro_f1"]
        )

        history["learning_rate"].append(backbone_lr)
        history["head_learning_rate"].append(head_lr)

        # -------------------------
        # Epoch logging
        # -------------------------

        lr_text = f"LR: {backbone_lr:.2e}"

        if head_lr is not None:
            lr_text = (
                f"Backbone LR: {backbone_lr:.2e} | "
                f"Head LR: {head_lr:.2e}"
            )

        print(
            f"Epoch [{epoch:02d}/{epochs}] | "
            f"{lr_text} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Train Acc: {train_metrics['accuracy']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Train F1: {train_metrics['macro_f1']:.4f} | "
            f"Val F1: {val_metrics['macro_f1']:.4f}"
        )

        # -------------------------
        # Best validation-loss checkpoint
        # -------------------------

        if val_metrics["loss"] < best_val_loss - min_delta:

            best_val_loss = val_metrics["loss"]
            best_epoch = epoch

            epochs_without_improvement = 0

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

            checkpoint = {
                "epoch": epoch,
                "model_name": checkpoint_model_name,

                "model_state_dict": best_model_state,

                "optimizer_state_dict": optimizer.state_dict(),

                "scheduler_state_dict": (
                    scheduler.state_dict()
                    if scheduler is not None
                    else None
                ),

                "scaler_state_dict": scaler.state_dict(),

                "best_val_loss": best_val_loss,

                "val_accuracy": val_metrics["accuracy"],

                "val_macro_f1": val_metrics["macro_f1"],

                "class_mapping": class_mapping
            }

            torch.save(
                checkpoint,
                checkpoint_path
            )

            logger.info(
                "Best validation-loss checkpoint saved at epoch %s",
                epoch
            )

            print(
                f"  --> Best validation-loss model saved "
                f"at epoch {epoch}"
            )

        else:

            epochs_without_improvement += 1

        # -------------------------
        # Best validation macro-F1 checkpoint
        # -------------------------

        if val_metrics["macro_f1"] > best_val_f1:

            best_val_f1 = val_metrics["macro_f1"]
            best_f1_epoch = epoch

            f1_checkpoint = {
                "epoch": epoch,
                "model_name": checkpoint_model_name,

                "model_state_dict": copy.deepcopy(
                    model.state_dict()
                ),

                "optimizer_state_dict": optimizer.state_dict(),

                "scheduler_state_dict": (
                    scheduler.state_dict()
                    if scheduler is not None
                    else None
                ),

                "scaler_state_dict": scaler.state_dict(),

                "best_val_f1": best_val_f1,

                "val_loss": val_metrics["loss"],

                "val_accuracy": val_metrics["accuracy"],

                "class_mapping": class_mapping
            }

            torch.save(
                f1_checkpoint,
                f1_checkpoint_path
            )

            logger.info(
                "Best macro-F1 checkpoint saved at epoch %s",
                epoch
            )

            print(
                f"  --> Best macro-F1 model saved "
                f"at epoch {epoch}"
            )

        # -------------------------
        # Scheduler update
        # -------------------------

        if scheduler is not None:
            scheduler.step()

        # -------------------------
        # Early stopping
        # -------------------------

        if epochs_without_improvement >= patience:

            logger.info(
                "Early stopping triggered at epoch %s",
                epoch
            )

            print(
                f"\nEarly stopping triggered at epoch {epoch}."
            )

            break

        print("-" * 100)

    # Restore best validation-loss model.
    if best_model_state is not None:

        model.load_state_dict(best_model_state)

    else:
        raise RuntimeError(
            "Training did not produce a valid checkpoint."
        )

    print("\nTraining completed.")

    print("Best validation-loss epoch:", best_epoch)

    print(
        "Best validation loss:",
        f"{best_val_loss:.4f}"
    )

    print("Best macro-F1 epoch:", best_f1_epoch)

    print(
        "Best validation macro F1:",
        f"{best_val_f1:.4f}"
    )

    print("Best-loss checkpoint:", checkpoint_path)
    print("Best-F1 checkpoint:", f1_checkpoint_path)

    history_df = pd.DataFrame(history)

    return (
        history_df,
        best_epoch,
        best_val_loss
    )
