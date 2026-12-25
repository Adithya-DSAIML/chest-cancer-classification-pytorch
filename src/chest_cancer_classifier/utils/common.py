import os
from box.exceptions import BoxValueError
import yaml
import json
import joblib
from pathlib import Path
from typing import Any
import base64

from box import ConfigBox
from box.exceptions import BoxValueError
from pydantic import validate_call

from chest_cancer_classifier import logger


@validate_call
def read_yaml(path_to_yaml: Path) -> ConfigBox:
    try:
        with path_to_yaml.open(encoding='utf-8') as yaml_file:
            content = yaml.safe_load(yaml_file)

        if content is None:
            raise ValueError('YAML file is empty')

        logger.info(f"YAML file: {path_to_yaml} loaded successfully.")
        return ConfigBox(content)

    except BoxValueError as e:
        raise ValueError('Invalid YAML file') from e


@validate_call
def create_directories(path_to_directories: list[Path], verbose: bool = True) -> None:

    for path in path_to_directories:
        path.mkdir(parents=True, exist_ok=True)

        if verbose:
            logger.info(f"Created directory at: {path}")


@validate_call
def save_json(path: Path, data: dict[str, Any]) -> None:
    with path.open(encoding='utf-8') as f:
        json.dump(data, f, indent=4)

    logger.info(f"JSON file saved at: {path}")


@validate_call
def load_json(path: Path) -> ConfigBox:
    with path.open(encoding='utf-8') as f:
        content = json.load(f)
    logger.info(f"JSON file loaded successfully: {path}")
    return ConfigBox(content)

@validate_call
def save_bin(data: Any, path: Path) -> None:
    joblib.dump(value=data, filename=path)
    logger.info(f"Binary file saved at: {path}")

@validate_call
def load_bin(path: Path) -> Any:
    data = joblib.load(path)
    logger.info(f"Binary file loaded from: {path}")
    return data


@validate_call
def get_size(path: Path) -> str:
    size_in_kb = round(path.state().st_size / 1024)
    return f"~ {size_in_kb} KB"

@validate_call
def decode_image(imgstring: str, filename: Path) -> None:
    imgdata = base64.b64decode(imgstring)
    filename.write_bytes(imgdata)

@validate_call
def encode_image_into_base64(cropped_image_path: Path) -> bytes:
    return base64.b64encode(cropped_image_path.read_bytes())



