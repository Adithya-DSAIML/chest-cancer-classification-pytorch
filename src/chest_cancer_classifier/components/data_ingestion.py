from pathlib import Path
import pandas as pd
from chest_cancer_classifier.constants.labels import (
    LABEL_MAP,
    IMAGE_EXTENSIONS,
    CLASS_TO_IDX
)
from chest_cancer_classifier import logger
import opendatasets as od

# def get_kaggle_dataset(url: str) -> None:
#     od.download(url)

def create_dataframe(data_dir: Path) -> pd.DataFrame:
    """
    Discover images and create a DataFrame containing
    image paths, labels, and dataset splits.

    Expected directory structure:

        Data/
            train/
            valid/
            test/

    Each split contains class-specific directories.
    """
    data_dir = Path(data_dir)

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found")

    records = []

    splits = ['train', 'valid', 'test']

    for split in splits:
        split_dir = data_dir / split

        if not split_dir.is_dir():
            raise FileNotFoundError(f'Dataset split not found: {split_dir}')

        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue

            original_label = class_dir.name

            if original_label not in LABEL_MAP:
                raise ValueError(f"Unknown class directory: {original_label}")

            label = LABEL_MAP[original_label]

            for image_path in sorted(class_dir.rglob("*")):
                if (image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS):
                    records.append({
                        'path' : str(image_path),
                        'label' : label,
                        'split' : split
                    })

    data_df = pd.DataFrame(records, columns=['path','label','split'])

    if data_df.empty:
        raise ValueError(f"No supported images found in: {data_dir}")

    logger.info('Dataset loaded successfully')

    return data_df

def encode_labels(data_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert class labels into numerical representations
    using the predefined class mapping.
    """

    data_df = data_df.copy()

    unknown_labels = set(data_df['label']) - set(CLASS_TO_IDX)

    if unknown_labels:
        raise ValueError(f"Unknown labels encountered: {unknown_labels}")

    data_df['label_num'] = data_df['label'].map(CLASS_TO_IDX).astype('int64')

    logger.info("Class labels encoded successfully")

    return data_df