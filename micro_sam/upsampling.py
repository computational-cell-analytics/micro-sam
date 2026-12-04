"""Guided upsampling of the image embeddings for the classification features.

An upsampler maps a low resolution (C, h, w) embedding to a (target_h, target_w, C) feature image,
using the image that the embedding covers as guidance. This gives sharper features at object
boundaries than plain interpolation. Use `get_upsampler` to create one.
"""

import os
from typing import Optional, Tuple, Union

import numpy as np

import torch
import torch.nn.functional as F

from . import util
from .pixel_classification import _resize_to_grid

UPSAMPLING_METHODS = {"interpolation": "Interpolation", "anyup": "AnyUp"}
"""The supported upsampling methods and their display names. 'interpolation' uses no upsampler."""

# AnyUp paper checkpoint (raw state_dict), loaded into a default AnyUp() (see anyup/hubconf.py).
ANYUP_URL = "https://github.com/wimmerth/anyup/releases/download/checkpoint/anyup_paper.pth"
# ImageNet statistics AnyUp was trained with, applied to the image after mapping it to [0, 1].
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Cap the number of query rows processed per AnyUp cross-attention chunk, to bound peak memory on
# large (e.g. full, untiled) images. Does not change results, only memory/runtime.
ANYUP_Q_CHUNK_SIZE = 4096


class Upsampler:
    """Base class of the upsamplers.

    Subclasses implement `_normalize` and `_upsample`.

    Args:
        device: The device to run the upsampler on.
    """

    name = None

    def __init__(self, device):
        self.device = torch.device(device)

    def __call__(
        self, embeddings: np.ndarray, image: np.ndarray, target_hw: Tuple[int, int], pad_to_square: bool = False
    ) -> np.ndarray:
        """Upsample an embedding with the image as guidance.

        Args:
            embeddings: The embedding, of shape (C, h, w).
            image: The image region that the embedding covers, of shape (H, W) or (H, W, channels).
            target_hw: The output shape.
            pad_to_square: Whether to zero-pad the image to a square. Use it when the embedding covers
                the square padded image, as the encoders pad it.

        Returns:
            The upsampled features, of shape (target_h, target_w, C).
        """
        # Degenerate regions, such as a 1 px edge strip, are interpolated.
        if min(embeddings.shape[-2:]) < 2 or min(target_hw) < 2 or min(image.shape[:2]) < 2:
            return _resize_to_grid(embeddings, target_hw)

        # The same uint8 RGB that the encoder saw, in [0, 1].
        rgb = torch.from_numpy(np.ascontiguousarray(util._to_image(image)))
        guide = self._normalize(rgb.permute(2, 0, 1).unsqueeze(0).float() / 255.0)
        if pad_to_square:
            h, w = guide.shape[-2:]
            guide = F.pad(guide, (0, max(h - w, 0), 0, max(w - h, 0)))
        features = torch.from_numpy(np.ascontiguousarray(embeddings, dtype="float32")).unsqueeze(0)

        upsampled = self._upsample(features.to(self.device), guide.to(self.device), tuple(target_hw))
        return upsampled[0].permute(1, 2, 0).float().cpu().numpy()

    def _normalize(self, guide: torch.Tensor) -> torch.Tensor:
        """Normalize the (1, 3, H, W) guidance image in [0, 1] for the upsampler."""
        raise NotImplementedError

    def _upsample(self, features: torch.Tensor, guide: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        """Upsample the (1, C, h, w) features with the guide, to (1, C, target_h, target_w)."""
        raise NotImplementedError


class AnyUp(Upsampler):
    """The AnyUp feature upsampler: https://github.com/wimmerth/anyup.

    AnyUp is an optional dependency. The weights are resolved from `checkpoint_path`, then the
    `MICROSAM_ANYUP_CHECKPOINT` environment variable, and finally the released paper checkpoint
    (downloaded to the 'anyup' folder of the micro-sam model cache).

    Args:
        checkpoint_path: Optional path to a local AnyUp state_dict.
        device: The device to run AnyUp on. By default, the best available device.
    """

    name = UPSAMPLING_METHODS["anyup"]

    def __init__(self, checkpoint_path: Optional[Union[str, os.PathLike]] = None, device=None):
        try:
            from anyup.model import AnyUp as AnyUpModel
        except ImportError as e:
            raise ImportError(
                "Upsampling with AnyUp requires the 'anyup' package. It is not available on PyPI or conda-forge. "
                "Install it via 'pip install git+https://github.com/wimmerth/anyup'"
            ) from e

        device = util.get_device(device)
        # AnyUp's adaptive pooling fails on MPS for non-divisible sizes, and it runs faster on the CPU anyway.
        if torch.device(device).type == "mps":
            device = "cpu"
        super().__init__(device)

        checkpoint_path = checkpoint_path or os.environ.get("MICROSAM_ANYUP_CHECKPOINT")
        if checkpoint_path is not None:
            state_dict = torch.load(checkpoint_path, map_location=self.device)
        else:
            model_dir = util.get_model_cache_directory("anyup")
            state_dict = torch.hub.load_state_dict_from_url(ANYUP_URL, model_dir=model_dir, map_location=self.device)
        self.model = AnyUpModel().to(self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def _normalize(self, guide):
        mean = torch.tensor(IMAGENET_MEAN).view(1, -1, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, -1, 1, 1)
        return (guide - mean) / std

    def _upsample(self, features, guide, target_hw):
        # AnyUp normalizes the features internally, so they are passed raw.
        with torch.no_grad():
            return self.model(guide, features, output_size=target_hw, q_chunk_size=ANYUP_Q_CHUNK_SIZE)


def get_upsampler(method: str, device=None) -> Optional[Upsampler]:
    """Get the upsampler for an upsampling method.

    Args:
        method: The upsampling method, a key of `UPSAMPLING_METHODS`.
        device: The device to run the upsampler on. By default, the best available device.

    Returns:
        The upsampler, or None for 'interpolation'.
    """
    if method == "interpolation":
        return None
    if method == "anyup":
        return AnyUp(device=device)
    raise ValueError(f"Invalid upsampling method '{method}'. Choose one of {list(UPSAMPLING_METHODS)}.")
