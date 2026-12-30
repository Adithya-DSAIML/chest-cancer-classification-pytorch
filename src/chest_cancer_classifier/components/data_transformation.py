
import cv2
import torch
import pandas as pd

from pathlib import Path
from typing import Optional

from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2, InterpolationMode

from chest_cancer_classifier import logger
from chest_cancer_classifier.constants.labels import CLASS_NAMES


class ChestCTDataset(Dataset):
    """
    Custom PyTorch Dataset for Chest CT images.

    Images are loaded using OpenCV and converted
    from BGR to RGB before applying transformations.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        transform=None
    ):
        self.paths = dataframe["path"].tolist()

        self.labels = (
            dataframe["label_num"]
            .astype(int)
            .tolist()
        )

        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):

        image_path = self.paths[idx]
        label = self.labels[idx]

        image = cv2.imread(
            image_path,
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise RuntimeError(
                f"Unable to read image: {image_path}"
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        if self.transform is not None:
            image = self.transform(image)

        return (
            image,
            torch.tensor(label, dtype=torch.long)
        )


def calculate_dataset_statistics(
    train_df: pd.DataFrame,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2
):
    """
    Calculate channel-wise mean and standard deviation
    using the training dataset only.
    """

    stats_transform = v2.Compose([
        v2.ToImage(),

        v2.Resize(
            size=None,
            max_size=image_size,
            interpolation=InterpolationMode.BICUBIC,
            antialias=True
        ),

        v2.CenterCrop(
            (image_size, image_size)
        ),

        v2.ToDtype(
            torch.float32,
            scale=True
        )
    ])

    stats_dataset = ChestCTDataset(
        train_df,
        transform=stats_transform
    )

    stats_loader = DataLoader(
        stats_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    channel_sum = torch.zeros(
        3,
        dtype=torch.float64
    )

    channel_sum_sq = torch.zeros(
        3,
        dtype=torch.float64
    )

    total_pixels = 0

    for images, _ in stats_loader:

        images = images.double()

        channel_sum += images.sum(
            dim=(0, 2, 3)
        )

        channel_sum_sq += (
            images ** 2
        ).sum(dim=(0, 2, 3))

        total_pixels += (
            images.shape[0]
            * images.shape[2]
            * images.shape[3]
        )

    mean = channel_sum / total_pixels

    std = torch.sqrt(
        (
            channel_sum_sq / total_pixels
            - mean ** 2
        ).clamp_min(0)
    )

    mean = mean.tolist()
    std = std.tolist()

    logger.info("Dataset statistics calculated.")

    return mean, std


def create_custom_transforms(
    mean,
    std,
    image_size: int = 224
):
    """
    Create transformations for models trained
    using dataset-specific normalization.
    """

    train_transform = v2.Compose([
        v2.ToImage(),

        v2.Resize(
            size=None,
            max_size=image_size,
            interpolation=InterpolationMode.BICUBIC,
            antialias=True
        ),

        v2.CenterCrop(
            (image_size, image_size)
        ),

        v2.RandomAffine(
            degrees=5,
            scale=(0.95, 1.05),
            fill=0,
            translate=(0.02, 0.02),
            interpolation=InterpolationMode.BILINEAR
        ),

        v2.ToDtype(
            torch.float32,
            scale=True
        ),

        v2.Normalize(
            mean=mean,
            std=std
        )
    ])

    eval_transform = v2.Compose([
        v2.ToImage(),

        v2.Resize(
            size=None,
            max_size=image_size,
            interpolation=InterpolationMode.BICUBIC,
            antialias=True
        ),

        v2.CenterCrop(
            (image_size, image_size)
        ),

        v2.ToDtype(
            torch.float32,
            scale=True
        ),

        v2.Normalize(
            mean=mean,
            std=std
        )
    ])

    return train_transform, eval_transform


def create_pretrained_transforms(
    weights,
    augmentation: bool = True
):
    """
    Create transformations using torchvision pretrained
    weights preprocessing configurations.

    Each pretrained architecture can have its own
    resize, crop, interpolation, mean and std.
    """

    weight_transforms = weights.transforms()

    resize_size = weight_transforms.resize_size[0]
    crop_size = weight_transforms.crop_size[0]

    mean = weight_transforms.mean
    std = weight_transforms.std

    interpolation = weight_transforms.interpolation

    train_transform = v2.Compose([
        v2.ToImage(),

        v2.Resize(
            resize_size,
            interpolation=interpolation,
            antialias=True
        ),

        v2.CenterCrop(
            (crop_size, crop_size)
        ),

        *(
            [
                v2.RandomAffine(
                    degrees=5,
                    translate=(0.02, 0.02),
                    scale=(0.95, 1.05),
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0
                )
            ] if augmentation else []
        ),

        v2.ToDtype(
            torch.float32,
            scale=True
        ),

        v2.Normalize(
            mean=mean,
            std=std
        )
    ])

    eval_transform = v2.Compose([
        v2.ToImage(),

        v2.Resize(
            resize_size,
            interpolation=interpolation,
            antialias=True
        ),

        v2.CenterCrop(
            (crop_size, crop_size)
        ),

        v2.ToDtype(
            torch.float32,
            scale=True
        ),

        v2.Normalize(
            mean=mean,
            std=std
        )
    ])

    return train_transform, eval_transform


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_transform,
    eval_transform,
    batch_size: int = 32,
    num_workers: int = 2,
    pin_memory: Optional[bool] = None
):
    """
    Create train, validation and test DataLoaders.
    """

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_dataset = ChestCTDataset(
        train_df,
        transform=train_transform
    )

    val_dataset = ChestCTDataset(
        val_df,
        transform=eval_transform
    )

    test_dataset = ChestCTDataset(
        test_df,
        transform=eval_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    logger.info("DataLoaders created successfully.")

    return (
        train_loader,
        val_loader,
        test_loader
    )


def calculate_class_weights(
    train_df: pd.DataFrame,
    device: torch.device
):
    """
    Calculate normalized inverse-frequency class weights.
    """

    num_classes = len(CLASS_NAMES)

    class_counts = (
        train_df["label_num"]
        .value_counts()
        .reindex(
            range(num_classes),
            fill_value=0
        )
        .sort_index()
    )

    if (class_counts == 0).any():
        raise ValueError(
            "At least one class has no training samples."
        )

    class_weights = (
        class_counts.sum()
        / (class_counts * num_classes)
    )

    class_weights = (
        class_weights / class_weights.mean()
    )

    class_weights = torch.tensor(
        class_weights.values,
        dtype=torch.float32,
        device=device
    )

    logger.info("Class weights calculated.")

    return class_weights