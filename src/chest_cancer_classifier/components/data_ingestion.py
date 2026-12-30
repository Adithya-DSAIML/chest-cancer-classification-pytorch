from pathlib import Path

import pandas as pd

import opendatasets as od

from chest_cancer_classifier import logger
from chest_cancer_classifier.constants.labels import (
    LABEL_MAP,
    CLASS_TO_IDX,
    IMAGE_EXTENSIONS,
)


def download_dataset(url: str, output_dir: Path) -> None:
    """Download the dataset using opendatasets."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    od.download(
        url,
        data_dir=str(output_dir)
    )

    logger.info("Dataset downloaded successfully.")


def create_dataframe(data_dir: Path) -> pd.DataFrame:
    """
    Discover images and create a DataFrame containing
    image paths, labels and dataset splits.
    """

    data_dir = Path(data_dir)

    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}"
        )

    records = []

    splits = ["train", "valid", "test"]

    for split in splits:

        split_dir = data_dir / split

        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Dataset split not found: {split_dir}"
            )

        for class_dir in sorted(split_dir.iterdir()):

            if not class_dir.is_dir():
                continue

            original_label = class_dir.name

            if original_label not in LABEL_MAP:
                raise ValueError(
                    f"Unknown class directory: {original_label}"
                )

            label = LABEL_MAP[original_label]

            for image_path in sorted(class_dir.rglob("*")):

                if (
                    image_path.is_file()
                    and image_path.suffix.lower() in IMAGE_EXTENSIONS
                ):
                    records.append({
                        "path": str(image_path),
                        "label": label,
                        "split": split
                    })

    data_df = pd.DataFrame(
        records,
        columns=["path", "label", "split"]
    )

    if data_df.empty:
        raise ValueError(
            f"No supported images found in: {data_dir}"
        )

    if data_df["path"].duplicated().any():
        raise ValueError("Duplicate image paths detected.")

    logger.info(
        "Dataset loaded successfully: %s images",
        len(data_df)
    )

    return data_df


def encode_labels(data_df: pd.DataFrame) -> pd.DataFrame:
    """Encode labels using the predefined class mapping."""

    data_df = data_df.copy()

    unknown_labels = (
        set(data_df["label"]) - set(CLASS_TO_IDX)
    )

    if unknown_labels:
        raise ValueError(
            f"Unknown labels encountered: {unknown_labels}"
        )

    data_df["label_num"] = (
        data_df["label"]
        .map(CLASS_TO_IDX)
        .astype("int64")
    )

    return data_df


def split_dataframe(data_df: pd.DataFrame):
    """Return train, validation and test DataFrames."""

    train_df = (
        data_df[data_df["split"] == "train"]
        .drop(columns="split")
        .reset_index(drop=True)
    )

    val_df = (
        data_df[data_df["split"] == "valid"]
        .drop(columns="split")
        .reset_index(drop=True)
    )

    test_df = (
        data_df[data_df["split"] == "test"]
        .drop(columns="split")
        .reset_index(drop=True)
    )

    return train_df, val_df, test_df