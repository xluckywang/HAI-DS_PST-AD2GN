"""Image loading and preprocessing for training and testing.

Directory layouts::

    source_dir/<class_name>/*.jpg     # labelled source images
    target_dir/**/*.jpg               # unlabelled target images (labels are ignored)
    val_dir/<class_name>/*.jpg        # labelled validation images
    test_dir/<class_name>/*.jpg       # labelled test images

Images are resized to 224x224 RGB and normalised with ImageNet mean/std.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class MyDataLoader:
    """Load labelled or unlabelled image directories into memory.

    Class directories and image files are sorted so that label indices and
    evaluation order are deterministic.
    """

    def __init__(self, img_size: tuple[int, int] = (224, 224)) -> None:
        self.img_size = tuple(img_size)

    def load_images(self, img_dir: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Load images from ``img_dir/<class_name>/*`` as float32 RGB in [0, 1]."""

        images: list[np.ndarray] = []
        labels: list[str] = []
        class_names = sorted(
            name
            for name in os.listdir(img_dir)
            if os.path.isdir(os.path.join(img_dir, name))
        )
        if not class_names:
            raise FileNotFoundError(f"No class sub-directories found in {img_dir!r}")

        for class_name in class_names:
            class_dir = os.path.join(img_dir, class_name)
            image_names = sorted(
                name
                for name in os.listdir(class_dir)
                if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS
            )
            for img_name in image_names:
                with Image.open(os.path.join(class_dir, img_name)) as img:
                    img = img.convert("RGB").resize(self.img_size)
                    images.append(np.asarray(img, dtype=np.float32) / 255.0)
                labels.append(class_name)

        if not images:
            raise FileNotFoundError(f"No images found in {img_dir!r}")
        return np.asarray(images, dtype=np.float32), np.asarray(labels), class_names

    @staticmethod
    def _to_nchw(x: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(x).float()
        if tensor.ndim == 3:  # (B, H, W) grayscale
            return tensor.unsqueeze(1)
        return tensor.permute(0, 3, 1, 2)

    @staticmethod
    def _apply_imagenet_norm(x: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=x.dtype).view(1, 3, 1, 1)
        return (x - mean) / std

    def load_labeled_dir(
        self,
        data_dir: str,
        class_names: Optional[Sequence[str]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """Load a labelled directory with an explicit class order.

        If ``class_names`` is given (normally read from the training checkpoint
        metadata), labels are mapped to those indices; class directories absent
        from ``data_dir`` are allowed, while unknown classes raise an error.
        """

        images, labels, found_classes = self.load_images(data_dir)
        if class_names is None:
            class_names = found_classes
        class_names = [str(name) for name in class_names]
        class_to_idx = {name: idx for idx, name in enumerate(class_names)}
        unknown = sorted(set(labels) - set(class_to_idx))
        if unknown:
            raise ValueError(
                f"Unknown class labels in {data_dir!r}: {unknown}; expected a subset of {class_names}"
            )
        y = np.asarray([class_to_idx[label] for label in labels], dtype=np.int64)
        x = self._apply_imagenet_norm(self._to_nchw(images))
        return x, torch.from_numpy(y).long(), class_names

    def load_unlabeled_dir(self, data_dir: str) -> torch.Tensor:
        """Load all images under ``data_dir`` recursively without using labels.

        Directory names are ignored, so both flat and class-folder layouts work
        for unlabelled target data.
        """

        if not os.path.isdir(data_dir):
            raise FileNotFoundError(f"Unlabelled image directory not found: {data_dir!r}")

        paths: list[str] = []
        for current, dirs, files in os.walk(data_dir):
            dirs.sort()
            for name in sorted(files):
                if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
                    paths.append(os.path.join(current, name))
        if not paths:
            raise FileNotFoundError(f"No images found in {data_dir!r}")

        images: list[np.ndarray] = []
        for path in paths:
            with Image.open(path) as img:
                img = img.convert("RGB").resize(self.img_size)
                images.append(np.asarray(img, dtype=np.float32) / 255.0)
        return self._apply_imagenet_norm(self._to_nchw(np.asarray(images, dtype=np.float32)))
