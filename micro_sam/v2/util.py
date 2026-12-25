import os
import sys
import math
import shutil
import hashlib
import warnings
import itertools
import contextlib
from pathlib import Path
from typing import Any, Union, Literal, Optional, Sequence, Tuple

import pooch
import numpy as np

import torch

import sam2
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.modeling.backbones.image_encoder import ImageEncoder

from micro_sam.v2.models._video_predictor import _build_sam2_video_predictor
from micro_sam.v2.normalization import IMAGE_PREPROCESSING, VIDEO_PREPROCESSING, preprocessing_tag, to_image
from micro_sam.v2.transforms.resize import ResizeLongestSideTransforms
from micro_sam.util import (
    MICRO_SAM_URL,
    get_device, get_model_cache_directory, _open_embeddings,
    _configure_mps_memory, device_type, make_temp_embedding_path, BF16_MIN_CAPABILITY, get_mask_signature,
    TEMPORARY_DATA_SIGNATURE, _aligned_chunk,
)

# 'SAM2Transforms' calls 'torch.jit.script', which torch 2.16 removed.
sam2.sam2_image_predictor.SAM2Transforms = ResizeLongestSideTransforms


Device = Optional[Union[str, torch.device]]
Devices = Optional[Union[str, torch.device, Sequence[Union[str, torch.device]]]]

# Precision preference on cuda: bf16, then fp16, then fp32. See `micro_sam.util.BF16_MIN_CAPABILITY`.
FP16_MIN_CAPABILITY = (7, 0)


def _precision_device(device: Device = None) -> torch.device:
    """The device a precision decision is made for, unvalidated so a missing backend answers fp32."""
    return torch.device(get_device()) if device is None else torch.device(device)


def autocast_dtype(device: Device = None) -> Optional[torch.dtype]:
    """The dtype that the inference of SAM2 and of the segmentation decoder runs in on a device.

    MPS runs fp16: it makes the encoder and the propagation up to 2x faster, and it keeps the decoding
    of 3d volumes inside the unified memory.

    Args:
        device: The device the forward pass runs on. Defaults to the best available one.

    Returns:
        The half precision dtype the device runs natively, or None where inference stays in fp32.
    """
    device = _precision_device(device)
    if device.type == "mps":
        return torch.float16
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    capability = torch.cuda.get_device_capability(device)
    if capability >= BF16_MIN_CAPABILITY:
        return torch.bfloat16
    if capability >= FP16_MIN_CAPABILITY:
        return torch.float16
    return None


def autocast(device: Device = None):
    """The autocast context inference runs in on a device.

    Args:
        device: The device the forward pass runs on. Defaults to the best available one.

    Returns:
        The autocast context, or a null context for fp32.
    """
    device = _precision_device(device)
    dtype = autocast_dtype(device)
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def precision_name(device: Device = None) -> str:
    """The precision name of a device, for the embedding cache signature.

    Args:
        device: The device the forward pass runs on.

    Returns:
        One of 'bf16', 'fp16' or 'fp32'.
    """
    return {torch.bfloat16: "bf16", torch.float16: "fp16", None: "fp32"}[autocast_dtype(device)]


def warn_about_precision(save_path: Union[str, os.PathLike], saved: Optional[str], expected: str) -> None:
    """Warn if saved embeddings have another precision than the current device.

    The saved embeddings stay valid, e.g. to compute them on a GPU and to annotate on a CPU.

    Args:
        save_path: The path to the saved embeddings.
        saved: The precision of the saved embeddings. None if they do not record it.
        expected: The precision of the current device.
    """
    if saved is not None and saved != expected:
        warnings.warn(
            f"The embeddings at '{save_path}' were computed in {saved}, but this device uses {expected}. "
            "They are used as they are. Results can differ slightly from embeddings computed on this device."
        )


def to_float32(value: Any) -> Any:
    """Cast the floating point tensors of a nested structure to fp32.

    Autocast returns half precision, but the embedding cache is fp32 and numpy has no bfloat16.

    Args:
        value: A tensor, or a dict, list or tuple containing tensors.

    Returns:
        The same structure with its floating point tensors in fp32.
    """
    if isinstance(value, torch.Tensor):
        return value.float() if value.is_floating_point() else value
    if isinstance(value, dict):
        return {key: to_float32(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_float32(item) for item in value)
    return value


class _HalfPrecisionImageEncoder(ImageEncoder):
    """A SAM2 image encoder with half precision weights, which takes and returns fp32."""

    def forward(self, sample: torch.Tensor) -> dict:
        dtype = next(self.parameters()).dtype
        with torch.autocast(device_type=sample.device.type, enabled=False):
            return to_float32(super().forward(sample.to(dtype)))


def _use_half_precision_encoder(model: torch.nn.Module) -> None:
    """Convert the image encoder of a SAM2 model on MPS to fp16 weights, which are faster than autocast there.

    The encoder is changed in place, because the segmentation decoder shares it. Use this for inference only.

    Args:
        model: The SAM2 model. It is not changed on other devices.
    """
    encoder = model.image_encoder
    if type(encoder) is ImageEncoder and next(encoder.parameters()).device.type == "mps":
        encoder.to(autocast_dtype("mps"))
        encoder.__class__ = _HalfPrecisionImageEncoder


def encode_image(predictor, image: np.ndarray) -> None:
    """Run the image encoder in the device precision, keeping the cached features in fp32.

    Args:
        predictor: The SAM2 image predictor.
        image: The image to encode.
    """
    with autocast(predictor.device):
        predictor.set_image(image)
    predictor._features = to_float32(predictor._features)


class ImageEmbeddings(dict):
    """Embedding result with explicit lifetime management for its backing store."""

    def __init__(self, embeddings, store=None, temporary_path=None, path=None):
        super().__init__(embeddings)
        self._store = store
        self._temporary_path = temporary_path
        self._path = path
        self._closed = False

    @property
    def closed(self):
        """Whether this embedding resource is closed."""
        return self._closed

    @property
    def temporary_path(self):
        """The owned ephemeral path, or None for memory-backed or persistent embeddings."""
        return self._temporary_path

    @property
    def path(self):
        """The store these embeddings are backed by, or None when they live in memory.

        A path is what makes them readable from another process.
        """
        return self._path

    def close(self):
        """Close the backing store and remove an owned ephemeral path."""
        if self._closed:
            return
        self._closed = True
        try:
            store = getattr(self._store, "file", self._store)
            close = getattr(store, "close", None)
            if close is not None:
                close()
        finally:
            self._store = None
            if self._temporary_path is not None:
                shutil.rmtree(self._temporary_path, ignore_errors=True)
                self._temporary_path = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        self.close()


# NOTE: The model config is expected to be fetched from the module's relative path location.
sys.path.append(str(Path(sam2.__file__).parents[0]))


DEFAULT_BASE_MODEL = "hvit_l"

# Only SAM2.1 is supported.
CFG_PATHS = {
    "hvit_t": "configs/sam2.1/sam2.1_hiera_t.yaml",
    "hvit_s": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "hvit_b": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "hvit_l": "configs/sam2.1/sam2.1_hiera_l.yaml",
}

SUPPORTED_MODELS = list(CFG_PATHS)

# The backbones without a segmentation decoder. Only the classification tools offer them.
CLASSIFICATION_BACKBONES = ("hvit_b",)

URLS = {
    "hvit_t": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
    "hvit_s": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
    "hvit_b": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
    "hvit_l": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
}

HASHES = {
    "hvit_t": "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69",
    "hvit_s": "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38",
    "hvit_b": "a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5",
    "hvit_l": "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318",
}


# Default in-plane tiling for large images. The tool enables tiling when an in-plane axis exceeds
# DEFAULT_TILING_THRESHOLD. The SAM input patch per axis is then DEFAULT_TILE_SHAPE + 2 * DEFAULT_HALO,
# which is kept equal to the threshold (512 + 2 * 128 = 768).
DEFAULT_TILING_THRESHOLD = 768
DEFAULT_TILE_SHAPE = (512, 512)
DEFAULT_HALO = (128, 128)

# Z block and Z halo of the segmentation decoder for volumes. A decoder pass spans the block plus the
# halo on each side, 10 + 2 * 2 = 14 slices, the number of slices of the decoder training.
DECODER_Z_BLOCK = 10
DECODER_Z_HALO = 2


def clamp_z_blocking(n_slices: int, z_block: Optional[int] = None, z_halo: Optional[int] = None) -> Tuple[int, int]:
    """Get the Z block and the Z halo for a volume with `n_slices` slices.

    Args:
        n_slices: The number of slices of the volume.
        z_block: The number of slices per block. Defaults to `DECODER_Z_BLOCK`.
        z_halo: The number of slices on each side of a block. Defaults to `DECODER_Z_HALO`.

    Returns:
        The Z block, at most `n_slices`.
        The Z halo. It is 0 if one block holds the full volume.

    Raises:
        ValueError: If `z_block` is not positive or `z_halo` is negative.
    """
    z_block = DECODER_Z_BLOCK if z_block is None else int(z_block)
    z_halo = DECODER_Z_HALO if z_halo is None else int(z_halo)
    if z_block < 1 or z_halo < 0:
        raise ValueError(f"z_block must be positive and z_halo must not be negative, got {z_block}, {z_halo}.")
    z_block = min(z_block, int(n_slices))
    return z_block, (z_halo if z_block < n_slices else 0)


# Encoder batch size per free-VRAM band in GiB, then per backbone, measured end to end. A device
# uses the largest band it reaches, see BAND_TOLERANCE.
VRAM_BATCH_SIZES = {
    4: {"hvit_t": 2, "hvit_s": 2, "hvit_b": 2, "hvit_l": 1},
    6: {"hvit_t": 2, "hvit_s": 2, "hvit_b": 2, "hvit_l": 2},
    8: {"hvit_t": 4, "hvit_s": 4, "hvit_b": 4, "hvit_l": 4},
    10: {"hvit_t": 4, "hvit_s": 4, "hvit_b": 4, "hvit_l": 4},
    12: {"hvit_t": 4, "hvit_s": 4, "hvit_b": 4, "hvit_l": 4},
    16: {"hvit_t": 8, "hvit_s": 8, "hvit_b": 8, "hvit_l": 8},
    24: {"hvit_t": 8, "hvit_s": 8, "hvit_b": 8, "hvit_l": 8},
    32: {"hvit_t": 16, "hvit_s": 16, "hvit_b": 16, "hvit_l": 16},
    40: {"hvit_t": 16, "hvit_s": 16, "hvit_b": 16, "hvit_l": 16},
    48: {"hvit_t": 16, "hvit_s": 16, "hvit_b": 16, "hvit_l": 16},
    80: {"hvit_t": 32, "hvit_s": 32, "hvit_b": 32, "hvit_l": 32},
}

# The backbone assumed for an unknown model name, the most memory-hungry one in the table.
FALLBACK_BACKBONE = "hvit_l"

# Bands are keyed by nominal card size, but a card never reports all of it as free (CUDA context,
# ECC reserve): an 80 GB A100 has 79.25 GiB. Without this slack every such card falls a band short.
BAND_TOLERANCE = 0.95


def _band_for(free_gib):
    """The largest tabulated VRAM band the device reaches, or None if it reaches none."""
    reached = [band for band in VRAM_BATCH_SIZES if free_gib >= band * BAND_TOLERANCE]
    return max(reached) if reached else None


def _backbone_of(model_type):
    """Map a model name onto its backbone, e.g. 'hvit_t_cells' -> 'hvit_t'."""
    backbone = str(model_type)[:6]
    return backbone if backbone in SUPPORTED_MODELS else FALLBACK_BACKBONE


def parameter_family(model_type):
    """The family whose default parameters a model uses, e.g. 'em_mito' for 'hvit_s_em_mito'.

    A backbone or a cells model, e.g. 'hvit_t' or 'hvit_t_cells', uses the 'cells' defaults.
    """
    return str(model_type)[7:] or "cells"


def default_norm_percentiles(model_type: str) -> Optional[Tuple[float, float]]:
    """The percentiles that the input of a model is normalized between.

    The model uses them for its embeddings and for automatic segmentation. These are the percentiles of the
    parameter searches for the post-processing defaults, see `micro_sam._model_settings.DEFAULT_NORM_PERCENTILES`.

    Args:
        model_type: The model, e.g. 'hvit_t_cells' or 'hvit_s_em_nuclei'.

    Returns:
        The (lower, upper) percentiles. None for a model without a family or a family without an entry,
        e.g. the SAM2 backbone 'hvit_t'. It uses the percentiles of the training (2nd and 98th).
    """
    from .._model_settings import DEFAULT_NORM_PERCENTILES

    return DEFAULT_NORM_PERCENTILES.get(str(model_type)[7:])


def model_norm_percentiles(model) -> Optional[Tuple[float, float]]:
    """The percentiles that the input of a loaded model is normalized between.

    Args:
        model: The SAM2 model, the image predictor or the video predictor, see `get_sam2_model`.

    Returns:
        The (lower, upper) percentiles of the model, see `default_norm_percentiles`. None for the percentiles
        of the training.
    """
    for candidate in (model, getattr(model, "model", None)):
        name = getattr(candidate, "model_name", None) or getattr(candidate, "model_type", None)
        if isinstance(name, str):
            return default_norm_percentiles(name)
    return None


def _free_vram_gib(device):
    """The free VRAM of a CUDA device in GiB, or None for a non-CUDA device."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return torch.cuda.mem_get_info(device)[0] / 1024 ** 3


def _free_memory_gib(device):
    """The free memory of a device in GiB, or None if it cannot be read.

    This is the free VRAM for a CUDA device. The CPU and MPS use the system memory, so for them it is
    the available system memory.
    """
    device = torch.device(device)
    if device.type == "cuda":
        return _free_vram_gib(device)
    try:
        import psutil
        return psutil.virtual_memory().available / 1024 ** 3
    except Exception:
        return None


def recommend_batch_size(model_type, device, n_jobs=None, reserved_gib=0.0):
    """Look up the encoder batch size for a model on a device.

    Args:
        model_type: The model name, e.g. 'hvit_t' or 'hvit_t_cells'. Unknown names are treated as the
            most memory-hungry backbone.
        device: The device the encoder runs on. Non-CUDA devices always get a batch size of one, as
            does a device with less free VRAM than the smallest tabulated band.
        n_jobs: The total number of tiles / slices, to avoid a batch larger than the work.
        reserved_gib: The VRAM in GiB that the encoder must leave free, for example for the
            segmentation decoder that runs in the same pass.

    Returns:
        The batch size to use, at least one.
    """
    free_gib = _free_vram_gib(device)
    if free_gib is None:
        return 1

    band = _band_for(free_gib - reserved_gib)
    if band is None:
        # The smallest entry is calibrated for the smallest band, not below it, so a device that
        # reaches no band stays at one instead of relying on the OOM backoff to recover.
        return 1

    batch_size = VRAM_BATCH_SIZES[band][_backbone_of(model_type)]
    if n_jobs is not None:
        batch_size = min(batch_size, max(1, int(n_jobs)))
    return int(batch_size)


def needs_default_tiling(shape):
    """Whether to enable default in-plane tiling for a given image shape.

    Args:
        shape: The image shape without any channel axis. Either 2d (y, x) or 3d (z, y, x);
            for 3d only the in-plane (y, x) axes are considered, not the leading z axis.

    Returns:
        Whether tiling should be enabled by default.
    """
    if len(shape) == 2:
        return shape[0] > DEFAULT_TILING_THRESHOLD or shape[1] > DEFAULT_TILING_THRESHOLD
    elif len(shape) == 3:
        return shape[1] > DEFAULT_TILING_THRESHOLD or shape[2] > DEFAULT_TILING_THRESHOLD
    return False


def tiling_is_turned_off(value):
    """Whether a tile shape or halo explicitly asks for no tiling, i.e. is all zeros.

    Every micro-sam entry point tiles by default, so an all-zero tile shape (and halo) is how a
    caller says "run this in one piece" - the CLI also spells it `--tile_shape none --overlap none`.

    Args:
        value: A tile shape or halo, which may be None.

    Returns:
        Whether it turns tiling off. False for None, which means 'not set'.
    """
    return value is not None and len(value) > 0 and all(int(entry) == 0 for entry in value)


def _has_suitable_chunks(tile_size: int) -> bool:
    """Check whether a tile size fits in one prediction chunk or allows chunks of at least 64 pixels."""
    return tile_size <= 512 or _aligned_chunk(tile_size, tile_size, 512) >= 64


def suggest_tile_shape(tile_shape: Sequence[int]) -> Tuple[int, ...]:
    """Get the next larger in-plane tile shape in multiples of 8 that `check_tile_shape` accepts.

    Args:
        tile_shape: The tile shape, (y, x) or (z, y, x).

    Returns:
        The tile shape (y, x).
    """
    return tuple(
        next(size for size in itertools.count(8 * math.ceil(entry / 8), 8) if _has_suitable_chunks(size))
        for entry in map(int, tuple(tile_shape)[-2:])
    )


def check_tile_shape(tile_shape) -> None:
    """Check that the decoder predictions can be stored in chunks of a suitable size for a tile shape.

    Parallel workers write the predictions, one tile each. The chunks are thus divisors of the tile shape and
    at most 512 pixels long. Each tile size up to 512 is valid. A larger tile size needs a divisor of at least
    64: the prime number 1021, for example, only allows chunks of one pixel.

    Args:
        tile_shape: The tile shape, (y, x) or (z, y, x). None and all zeros are not checked.

    Raises:
        ValueError: If an in-plane entry only allows small chunks.
    """
    if tile_shape is None or tiling_is_turned_off(tile_shape):
        return
    if not all(_has_suitable_chunks(int(entry)) for entry in tuple(tile_shape)[-2:]):
        raise ValueError(
            f"The tile shape {tuple(tile_shape)} is not supported, because it only allows very small chunks for the "
            f"stored predictions. Use for example {suggest_tile_shape(tile_shape)} in-plane."
        )


def check_block_shape(block_shape, name: str = "block_shape") -> None:
    """Check that the in-plane entries of a block shape for the post-processing are multiples of 8.

    Parallel workers write the intermediate results, one block each. The chunks of these containers are thus
    divisors of the block shape. A multiple of 8 has a divisor of a suitable size.

    Args:
        block_shape: The block shape, (y, x) or (z, y, x). None is not checked.
        name: The name of the parameter for the error message.

    Raises:
        ValueError: If an in-plane entry is not a multiple of 8.
    """
    if block_shape is None:
        return
    if any(int(entry) % 8 != 0 for entry in tuple(block_shape)[-2:]):
        raise ValueError(f"The in-plane entries of '{name}' must be multiples of 8, got {tuple(block_shape)}.")


def resolve_default_tiling(shape, tile_shape, halo, embedding_path=None):
    """Resolve the tiling settings for an entry point from the image shape and the embedding cache.

    This is the single source of truth for the tiling defaults of all entry points: the annotation
    tools (interactive segmentation, tracking, pixel and object classification, and their batch
    variants) and the headless inference front-ends. The annotation tools compute their embeddings
    before the GUI is built, so they have to resolve the same settings the embedding widget would
    show for the image (see `EmbeddingWidget._apply_default_tiling_for_shape`).

    Settings the caller passes always win. Otherwise the tiling of already cached embeddings is
    adopted, so pointing a tool at an existing embedding path reuses it instead of recomputing it
    just because the defaults have changed or another tool used different settings. Embeddings that
    are cached without tiling are the exception: they are recomputed with the default tiling rather
    than kept, since running untiled is what the default guards against.

    Automatic tiling kicks in above the in-plane size cutoff (`DEFAULT_TILING_THRESHOLD`), the same
    way for every entry point. Below it, and whenever the caller turns tiling off with an all-zero
    tile shape, the image is passed to the model in one piece.

    Args:
        shape: The image shape without any channel axis. Either 2d (y, x) or 3d (z / t, y, x).
        tile_shape: The requested in-plane tile shape. If None, the tile shape of the cached
            embeddings is used, else the default tile shape for images exceeding the in-plane size
            cutoff. All zeros turns tiling off. See `check_tile_shape` for the valid sizes.
        halo: The requested in-plane tile overlap. If None, the overlap of the cached embeddings is
            used, or the default overlap, since tiling without an overlap cuts objects at the tile
            borders.
        embedding_path: Optional filepath of the cached embeddings.

    Returns:
        The resolved tile shape, None if the embeddings are computed without tiling.
        The resolved halo, None if the embeddings are computed without tiling.

    Raises:
        ValueError: If tiling is turned off with an all-zero tile shape but a real halo is given,
            or if the requested tile shape is not valid, see `check_tile_shape`.
    """
    from micro_sam.util import read_cached_tiling

    if tiling_is_turned_off(tile_shape):
        if halo is not None and not tiling_is_turned_off(halo):
            raise ValueError(
                f"Tiling is turned off by an all-zero 'tile_shape', so the halo {tuple(halo)} cannot "
                "be used. Set both to zero, or give a real tile shape."
            )
        return None, None
    check_tile_shape(tile_shape)

    cached = read_cached_tiling(embedding_path) if tile_shape is None else None
    if cached is not None and cached[0] is not None:
        tile_shape = cached[0]
        if halo is None:
            halo = cached[1]
    elif tile_shape is None and needs_default_tiling(shape):
        tile_shape = DEFAULT_TILE_SHAPE

    # An all-zero halo is kept as given: with a real tile shape it means 'tile without an overlap'.
    if tile_shape is not None and halo is None:
        halo = DEFAULT_HALO
    return tile_shape, halo


# Predictor and decoder files share the model name. The decoder adds the suffix "_decoder".
FINETUNED_MODELS = [
    # Generalist cell models.
    "hvit_t_cells",
    "hvit_s_cells",
    "hvit_b_cells",
    "hvit_l_cells",
    # Electron microscopy models for mitochondria and nuclei.
    "hvit_s_em_mito",
    "hvit_s_em_nuclei",
]

# The default model for the annotation tools (GUI + CLI + Python API). This is the single source of
# truth for the default. The GUI derives its synthetic 'vit_<size><suffix>' selector string from it.
DEFAULT_MODEL = "hvit_l_cells"

# The Hiera-U decoder prediction for automatic segmentation: foreground probability, the three directed
# distances and the object boundary, in this order. Inference supports only this layout.
DECODER_OUTPUT_CHANNELS = 5

# The cells predictors use the v6 weights.
FINETUNED_URLS = {
    "hvit_t_cells": f"{MICRO_SAM_URL}/micro_sam2/hvit_t_cells.pt",
    "hvit_t_cells_decoder": f"{MICRO_SAM_URL}/micro_sam2/hvit_t_cells_decoder.pt",
    "hvit_s_cells": f"{MICRO_SAM_URL}/micro_sam2/hvit_s_cells.pt",
    "hvit_s_cells_decoder": f"{MICRO_SAM_URL}/micro_sam2/hvit_s_cells_decoder.pt",
    "hvit_b_cells": f"{MICRO_SAM_URL}/micro_sam2/hvit_b_cells.pt",
    "hvit_l_cells": f"{MICRO_SAM_URL}/micro_sam2/hvit_l_cells.pt",
    "hvit_l_cells_decoder": f"{MICRO_SAM_URL}/micro_sam2/hvit_l_cells_decoder.pt",
    "hvit_s_em_mito": f"{MICRO_SAM_URL}/micro_sam2/hvit_s_em_mito.pt",
    "hvit_s_em_mito_decoder": f"{MICRO_SAM_URL}/micro_sam2/hvit_s_em_mito_decoder.pt",
    "hvit_s_em_nuclei": f"{MICRO_SAM_URL}/micro_sam2/hvit_s_em_nuclei.pt",
    "hvit_s_em_nuclei_decoder": f"{MICRO_SAM_URL}/micro_sam2/hvit_s_em_nuclei_decoder.pt",
}

FINETUNED_HASHES = {
    "hvit_t_cells": "xxh128:64f0142a7a1996ab3017f2f47a21926c",
    "hvit_t_cells_decoder": "xxh128:b316de3b00401fbc63559a9ef646555b",
    "hvit_s_cells": "xxh128:bf42e744511ed46c35e21935a5b03e49",
    "hvit_s_cells_decoder": "xxh128:9d69e627b078442041a2fc229cc9a8c4",
    "hvit_b_cells": "xxh128:7854c938a67af3bd46339e821b38f5b0",
    "hvit_l_cells": "xxh128:3ca5cba0d9622b228615d6aaa1de5d08",
    "hvit_l_cells_decoder": "xxh128:4b7a0fab243696a706055f81bba81a14",
    "hvit_s_em_mito": "xxh128:126d208c5014e9579d989f780bee3591",
    "hvit_s_em_mito_decoder": "xxh128:3f99d3a5bdb814c099b19fbf33c8b33e",
    "hvit_s_em_nuclei": "xxh128:c5e86906c09c3faddf1e37b2aa47042a",
    "hvit_s_em_nuclei_decoder": "xxh128:e5e7e3c7015b57ac4c42a2d69c7a1123",
}


def models():
    """Return the finetuned SAM2 models registry.

    Mirrors `micro_sam.v1.util.models`: finetuned SAM2 checkpoints and their Hiera-U decoders are
    registered with their xxh128 hashes and download URLs and fetched via pooch. The base SAM2
    backbones (hvit_t/s/b/l) are downloaded separately, see `_get_checkpoint`.

    Returns:
        The pooch registry for the finetuned SAM2 models.
    """
    registry = pooch.create(
        path=get_model_cache_directory(),
        base_url="",
        registry=FINETUNED_HASHES,
        urls=FINETUNED_URLS,
        # The model hosts can fail temporarily. pooch waits 1 s to 10 s between the attempts.
        retry_if_failed=10,
    )
    return registry


def get_model_names():
    """Return the names of the finetuned SAM2 models available in the download console."""
    return list(FINETUNED_MODELS)


def has_registered_decoder(model_type):
    """Whether a finetuned SAM2 model has a registered Hiera-U decoder (for automatic segmentation).

    A cheap registry lookup (no download), used e.g. to decide the default automatic-segmentation mode
    before the model / decoder has actually been loaded.

    Args:
        model_type: The SAM2 model name, e.g. 'hvit_t_cells'.

    Returns:
        Whether a '<model_type>_decoder' is registered.
    """
    return f"{model_type}_decoder" in FINETUNED_HASHES


def _progress_bar(name, progress_bar_factory):
    """Get the pooch progress bar for the download of a file.

    Args:
        name: The file name.
        progress_bar_factory: The function that creates the progress bar, or None.

    Returns:
        The bar of the factory if the file is not in the cache. Else True, so that pooch uses tqdm.
    """
    if progress_bar_factory is None or os.path.exists(get_model_cache_directory() / name):
        return True
    return progress_bar_factory(name)


def registry_files(model_type):
    """Get the names of the files that the download of a model fetches.

    The files are the weights, and the decoder if the model has one.

    Args:
        model_type: The SAM2 model name, e.g. 'hvit_t_cells'.

    Returns:
        The file names in the model cache directory.
    """
    if model_type in FINETUNED_MODELS and has_registered_decoder(model_type):
        return [model_type, f"{model_type}_decoder"]
    return [model_type]


def _download_finetuned_sam2_model(model_type, progress_bar_factory=None):
    """Download a finetuned SAM2 model and (if available) its Hiera-U decoder.

    Mirrors `micro_sam.v1.util._download_sam_model`.

    Args:
        model_type: The finetuned model name, e.g. 'hvit_t_cells'.
        progress_bar_factory: The optional function that creates the progress bar for the download of
            a file. It gets the file name. The download calls it only for a file that is not in the cache.

    Returns:
        A tuple of (checkpoint_path, model_hash, decoder_path). 'decoder_path' is None if the model
        does not have a registered decoder.
    """
    model_registry = models()
    checkpoint_path = model_registry.fetch(model_type, progressbar=_progress_bar(model_type, progress_bar_factory))
    model_hash = model_registry.registry[model_type]

    decoder_name = f"{model_type}_decoder"
    decoder_path = model_registry.fetch(
        decoder_name, progressbar=_progress_bar(decoder_name, progress_bar_factory)
    ) if decoder_name in model_registry.registry else None

    return checkpoint_path, model_hash, decoder_path


def _get_device(device=None):
    if device is None or device == "auto":
        device = get_device()
    else:
        _configure_mps_memory(device)

    if device_type(device) == "cuda":
        # NOTE: Adapt global variables to work with flash attentions.
        sam2.modeling.sam.transformer.OLD_GPU = True
        sam2.modeling.sam.transformer.USE_FLASH_ATTN = True
        sam2.modeling.sam.transformer.MATH_KERNEL_ON = True

    return device


def _get_checkpoint(model_type=DEFAULT_BASE_MODEL, progress_bar_factory=None):
    return pooch.retrieve(
        url=URLS[model_type], known_hash=HASHES[model_type], fname=model_type, path=get_model_cache_directory(),
        progressbar=_progress_bar(model_type, progress_bar_factory),
    )


def _get_registry_checkpoint(model_type, progress_bar_factory=None):
    """Download the weights of a model name: finetuned micro-sam weights or a base SAM2 backbone.

    Args:
        model_type: The SAM2 model name.
        progress_bar_factory: The optional function that creates the progress bar for the download of
            a file. It gets the file name. The download calls it only for a file that is not in the cache.

    Returns:
        The path to the weights.
    """
    if model_type in FINETUNED_MODELS:
        checkpoint_path, _, _ = _download_finetuned_sam2_model(model_type, progress_bar_factory)
        return checkpoint_path
    return _get_checkpoint(model_type=model_type, progress_bar_factory=progress_bar_factory)


def _build_sam2_backbone(model_cfg, checkpoint_path, device, input_type):
    """Build the SAM2 image model or the SAM2 video predictor from a config and a checkpoint."""
    if input_type == "images":
        return build_sam2(
            config_file=model_cfg, ckpt_path=checkpoint_path, device=device, mode="eval", apply_postprocessing=False
        )
    return _build_sam2_video_predictor(config_file=model_cfg, ckpt_path=checkpoint_path, device=device)


# The (embedding dimension, number of blocks) of the Hiera trunk of each SAM2 backbone.
BACKBONE_SIGNATURES = {(96, 12): "hvit_t", (96, 16): "hvit_s", (112, 24): "hvit_b", (144, 48): "hvit_l"}


def strip_wrapper_prefixes(state: dict) -> dict:
    """Remove the key prefixes that DDP ('module.') and torch.compile ('_orig_mod.') add to model weights.

    Args:
        state: The model weights.

    Returns:
        The model weights without these prefixes.
    """
    prefixes = ("module.", "_orig_mod.")

    def _strip(key):
        while key.startswith(prefixes):
            key = key[len(next(p for p in prefixes if key.startswith(p))):]
        return key

    return {_strip(key): value for key, value in state.items()}


def _read_sam2_checkpoint(checkpoint_path):
    """Read a SAM2 checkpoint.

    Args:
        checkpoint_path: The path to the checkpoint. It holds the weights directly, or under 'model'
            (the SAM2 and registry format) or 'model_state' (the training format). A checkpoint of the
            automatic training holds only the image encoder of the SAM2 model.

    Returns:
        The full checkpoint, the weights of the SAM2 model, and whether these are only the image encoder.

    Raises:
        ValueError: If the checkpoint holds no SAM2 image encoder.
    """
    from ..util import load_checkpoint

    state = load_checkpoint(checkpoint_path)
    model_state = state
    if isinstance(state, dict):
        for key in ("model", "model_state"):
            if isinstance(state.get(key), dict):
                model_state = state[key]
                break
    model_state = strip_wrapper_prefixes(model_state)

    # TODO: The checkpoints of a SSF finetuning cannot be loaded. `SSFSurgery` wraps the patch embedding, so
    # the weight has the name '...patch_embed.proj.layer.weight'. This function and `detect_sam2_backbone`
    # (also for `micro_sam.v2.semantic_segmentation.get_semantic_model`) expect '...patch_embed.proj.weight'.
    # Support both names and add a checkpoint round-trip test for SSF before SSF is used.
    encoder_only = "image_encoder.trunk.patch_embed.proj.weight" not in model_state
    if encoder_only:
        # The Hiera-U model holds the SAM2 image encoder under 'encoder.inner'.
        prefix = "encoder.inner."
        model_state = {"image_encoder." + k[len(prefix):]: v for k, v in model_state.items() if k.startswith(prefix)}
    if "image_encoder.trunk.patch_embed.proj.weight" not in model_state:
        raise ValueError(f"'{checkpoint_path}' holds no SAM2 model.")
    return state, model_state, encoder_only


def detect_sam2_backbone(model_state: dict) -> str:
    """Detect the SAM2 backbone of model weights from the shape of the Hiera trunk.

    Args:
        model_state: The weights of a SAM2 model, with or without PEFT.

    Returns:
        The backbone name, for example 'hvit_s'.

    Raises:
        ValueError: If the trunk matches no known backbone.
    """
    embed_dim = int(model_state["image_encoder.trunk.patch_embed.proj.weight"].shape[0])
    prefix = "image_encoder.trunk.blocks."
    n_blocks = 1 + max(int(k[len(prefix):].split(".")[0]) for k in model_state if k.startswith(prefix))
    backbone = BACKBONE_SIGNATURES.get((embed_dim, n_blocks))
    if backbone is None:
        raise ValueError(f"No SAM2 backbone has {n_blocks} blocks with embedding dimension {embed_dim}.")
    return backbone


def _load_sam2_from_state(model_cfg, input_type, model_state, device, peft_kwargs=None):
    """Build a SAM2 model and load all of its weights from a checkpoint, without the base weights.

    The function applies the PEFT method before it loads the weights, so that the added parameters exist.

    Args:
        model_cfg: The SAM2 model config path.
        input_type: The input type, which is images or videos.
        model_state: The weights of the SAM2 model.
        device: The pytorch device.
        peft_kwargs: The arguments for `PEFT_Sam2`, or None for a model without PEFT.

    Returns:
        The SAM2 model with the weights loaded.
    """
    # The checkpoint defines every weight, so the base weights are not loaded or downloaded.
    model = _build_sam2_backbone(model_cfg, None, device, input_type)
    if peft_kwargs:
        from micro_sam.v2.models.peft_sam2 import PEFT_Sam2
        model = PEFT_Sam2(model, **peft_kwargs).sam

    try:
        model.load_state_dict(model_state)
    except RuntimeError as e:
        hint = f"Pass the PEFT settings of the training, not peft_kwargs={peft_kwargs}." if peft_kwargs else ""
        raise RuntimeError(f"The checkpoint does not match the SAM2 model. {hint}") from e
    model.to(device)
    model.eval()
    return model


def get_sam2_model(
    model_type: str = DEFAULT_BASE_MODEL,
    device: Optional[Union[torch.device, str]] = None,
    checkpoint_path: Optional[Union[os.PathLike, str]] = None,
    input_type: Literal["images", "videos"] = "images",
    peft_kwargs: Optional[dict] = None,
):
    """Get the Segment Anything 2 (SAM2) model for interactive segmentation of images and videos.

    Args:
        model_type: The choice of size for the vision transformer, eg. `hvit_t`. The default is `hvit_t` model.
            With `checkpoint_path`, the backbone of the checkpoint replaces the backbone of this name.
        device: The pytorch device.
        checkpoint_path: Filepath to the model weights. The function then does not download the weights of
            `model_type`.
        input_type: Whether the inputs are images or videos.
        peft_kwargs: The arguments for `PEFT_Sam2`. The function uses the arguments in the checkpoint by default.

    Returns:
        The SAM2 model.
    """
    device = _get_device(device)

    if input_type not in ("images", "videos"):
        raise ValueError(f"'{input_type}' is not a valid input type.")

    from micro_sam._provenance import local_reference, registry_reference

    # The cached embeddings of other weights with the same model name must not be reused.
    if checkpoint_path is None:
        checkpoint_path = _get_registry_checkpoint(model_type)
        # The registered checksum identifies the weights, also if new weights replace them under the same name.
        model_hash = FINETUNED_HASHES.get(model_type, HASHES.get(model_type))
        url = FINETUNED_URLS[model_type] if model_type in FINETUNED_MODELS else URLS[model_type]
        weights_reference = registry_reference(url, model_hash, "model")
    else:
        from micro_sam.util import _compute_hash
        model_hash = _compute_hash(checkpoint_path)
        weights_reference = {**local_reference(checkpoint_path, "model"), "checksum": model_hash}

    state, model_state, encoder_only = _read_sam2_checkpoint(checkpoint_path)
    backbone = detect_sam2_backbone(model_state)
    if backbone != model_type[:6]:
        print(f"The checkpoint holds a '{backbone}' model, so it is used instead of '{model_type[:6]}'.")
        model_type = backbone + model_type[6:]
    if encoder_only:
        # The prompt encoder, mask decoder and memory come from the registry, the image encoder from the checkpoint.
        base_type = model_type if model_type in FINETUNED_MODELS else backbone
        _, base_state, _ = _read_sam2_checkpoint(_get_registry_checkpoint(base_type))
        model_state = {**{k: v for k, v in base_state.items() if not k.startswith("image_encoder.")}, **model_state}

    if not peft_kwargs and isinstance(state, dict) and state.get("peft_kwargs") is not None:
        from micro_sam.v2.models.peft_sam2 import PEFT_MODULES
        from micro_sam.models.peft import deserialize_peft_kwargs
        peft_kwargs = deserialize_peft_kwargs(state["peft_kwargs"], PEFT_MODULES)
    if peft_kwargs:
        peft_kwargs = {k: v for k, v in peft_kwargs.items() if k != "quantize"}

    model = _load_sam2_from_state(CFG_PATHS[backbone], input_type, model_state, device, peft_kwargs)
    if peft_kwargs:
        from micro_sam.models.peft import serialize_peft_kwargs
        # Training reads the PEFT settings from here, so that it continues with the same PEFT layers.
        model.peft_config = serialize_peft_kwargs(peft_kwargs)
    # Only inference uses the video predictor. Training builds the image model, which stays in fp32.
    if input_type == "videos":
        _use_half_precision_encoder(model)

    # Both predictor wrappers and direct model use need this metadata for embedding signatures.
    model.model_type = model_type
    model.model_name = model_type  # TODO: What is this exactly?
    model._hash = model_hash
    # The source of the weights, for the provenance metadata of results.
    model._weights_reference = weights_reference

    return model


def export_custom_qlora_sam2_model(
    checkpoint_path: Optional[Union[str, os.PathLike]],
    finetuned_path: Union[str, os.PathLike],
    model_type: str,
    save_path: Union[str, os.PathLike],
) -> None:
    """Export a SAM2 model from QLoRA to a full-precision LoRA checkpoint.

    The export keeps the trained parameters. It gets the frozen encoder parameters from the base model.

    Args:
        checkpoint_path: The path to the base checkpoint. Use None to download the default checkpoint.
        finetuned_path: The path to the QLoRA checkpoint.
        model_type: The SAM2 model type, for example, 'hvit_t'.
        save_path: The path for the exported checkpoint.
    """
    sam = get_sam2_model(model_type=model_type, checkpoint_path=checkpoint_path, device="cpu")

    from ..util import load_checkpoint

    ft_state = load_checkpoint(finetuned_path)
    if isinstance(ft_state, dict) and "model_state" in ft_state:
        ft_model_state = ft_state["model_state"]
    elif isinstance(ft_state, dict) and "model" in ft_state:
        ft_model_state = ft_state["model"]
    else:
        ft_model_state = ft_state
    ft_model_state = strip_wrapper_prefixes(ft_model_state)

    updated_model_state = {k: v for k, v in ft_model_state.items() if not k.startswith("image_encoder.")}
    modified_attn_layers = set()
    modified_mlp_layers = set()
    for k, v in ft_model_state.items():
        if not k.startswith("image_encoder."):
            continue
        layer_id = int(k.split("blocks.")[1].split(".")[0]) if "blocks." in k else None
        if "qkv.w_a_linear" in k or "qkv.w_b_linear" in k:
            modified_attn_layers.add(layer_id)
            updated_model_state[k] = v
        if "mlp.w_a_linear" in k or "mlp.w_b_linear" in k:
            modified_mlp_layers.add(layer_id)
            updated_model_state[k] = v

    for k, v in sam.state_dict().items():
        if not k.startswith("image_encoder."):
            continue
        layer_id = int(k.split("blocks.")[1].split(".")[0]) if "blocks." in k else None
        if "attn.qkv." in k:
            if layer_id in modified_attn_layers:
                k = k.replace("qkv", "qkv.qkv_proj")
        elif "mlp" in k and "image_encoder" in k:
            if layer_id in modified_mlp_layers:
                k = k.replace("mlp.", "mlp.mlp_layer.")
        updated_model_state[k] = v

    if isinstance(ft_state, dict) and "model_state" in ft_state:
        ft_state["model_state"] = updated_model_state
        out_state = ft_state
    elif isinstance(ft_state, dict) and "model" in ft_state:
        ft_state["model"] = updated_model_state
        out_state = ft_state
    else:
        out_state = {"model": updated_model_state, "model_type": model_type}

    torch.save(out_state, save_path)


class _PrecisionImagePredictor(SAM2ImagePredictor):
    """A SAM2 image predictor whose prompt encoder and mask decoder run in the device precision."""

    def _predict(self, *args, **kwargs):
        with autocast(self.device):
            return to_float32(super()._predict(*args, **kwargs))


def configure_image_predictor(predictor):
    """Configure a SAM2 image predictor to always use resize-longest."""
    old = predictor._transforms
    predictor._transforms = ResizeLongestSideTransforms(
        resolution=predictor.model.image_size,
        mask_threshold=predictor.mask_threshold,
        max_hole_area=getattr(old, "max_hole_area", 0.0),
        max_sprinkle_area=getattr(old, "max_sprinkle_area", 0.0),
    )
    return predictor


def get_sam2_image_predictor(model, **kwargs):
    """Build a SAM2 image predictor with resize-longest preprocessing and the device precision.

    The predictor takes the 'model_type', 'model_name' and '_hash' of a model from `get_sam2_model`,
    which the embedding cache writes to its signature and checks. On MPS, this converts the image encoder
    of the model to fp16 in place, so do not train the model afterwards.
    """
    _use_half_precision_encoder(model)
    predictor = configure_image_predictor(_PrecisionImagePredictor(model, **kwargs))
    for name in ("model_type", "model_name", "_hash", "_weights_reference"):
        if hasattr(model, name):
            setattr(predictor, name, getattr(model, name))
    return predictor


def _predictor_device(predictor) -> torch.device:
    """The device a predictor runs on, whether it exposes it as an attribute or as a method."""
    device = getattr(predictor, "device", None)
    if callable(device):
        device = device()
    if device is None:
        device = next(predictor.parameters()).device
    return torch.device(device)


def _normalization_bounds_digest(norm_bounds):
    """Return a stable digest of the arrays that determine volume normalization."""
    if norm_bounds is None:
        return None
    digest = hashlib.sha1()
    for bound in norm_bounds:
        array = np.asarray(bound)
        digest.update(array.dtype.str.encode("utf-8"))
        digest.update(np.asarray([array.ndim], dtype="<i8").tobytes())
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _write_normalization_bounds(f, norm_bounds):
    """Store the normalization bounds of a volume and their digest in the attributes of the embedding zarr."""
    f.attrs["normalization_bounds_digest"] = _normalization_bounds_digest(norm_bounds)
    f.attrs["normalization_bounds"] = [
        {"dtype": bound.dtype.str, "shape": list(bound.shape), "values": bound.ravel().tolist()}
        for bound in map(np.asarray, norm_bounds)
    ]


def load_normalization_bounds(
    save_path: Union[str, os.PathLike], data_signature: Optional[str] = None, predictor=None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Load the normalization bounds of a volume from an embedding zarr.

    Pass them as `norm_bounds` to a later encoder pass for the same volume, so that it uses the same
    normalization as the stored embeddings and does not compute the bounds again.

    Args:
        save_path: The path of the embedding zarr.
        data_signature: The signature of the volume, see `micro_sam.util._compute_data_signature`.
            If it is given, the bounds are loaded only if the embeddings belong to this volume.
        predictor: The model for the later encoder pass. If it is given, the bounds are loaded only if the
            embeddings were normalized with the percentiles of this model, see `model_norm_percentiles`.

    Returns:
        The (lower, upper) bounds. None if the zarr does not exist or holds no valid bounds.
    """
    if save_path is None or not os.path.exists(save_path):
        return None
    from micro_sam.util import _open_embeddings

    attrs = _open_embeddings(save_path, mode="r").attrs
    if data_signature is not None and attrs.get("data_signature") != data_signature:
        return None
    expected = preprocessing_tag(VIDEO_PREPROCESSING, model_norm_percentiles(predictor))
    if predictor is not None and attrs.get("normalization") != expected:
        return None
    stored = attrs.get("normalization_bounds")
    if stored is None:
        return None
    bounds = tuple(
        np.asarray(bound["values"], dtype=bound["dtype"]).reshape(bound["shape"]) for bound in stored
    )
    return bounds if _normalization_bounds_digest(bounds) == attrs.get("normalization_bounds_digest") else None


def _check_saved_embeddings(
    input_, predictor, f, save_path, tile_shape, halo, preprocessing, norm_bounds=None, mask_signature=None,
    data_signature=None,
):
    """Validate saved embeddings against the requested configuration.

    Returns True if the saved embeddings are stale and should be recomputed (the model, tiling,
    preprocessing, normalization bounds or mask changed), False if they can be loaded. Raises if they
    belong to different image data (data signature mismatch). Another precision only leads to a
    warning, so embeddings can move between devices. `preprocessing` is the policy expected
    for the current path (2d image or 3d / video, see `micro_sam.v2.normalization`).
    """
    # We can have an empty zarr file that was already created to save the embeddings in. A
    # feature-bearing file without the completion metadata is a partial cache: reject it unless it
    # explicitly records the current preprocessing policy. Untagged caches can use the former video
    # resize implementation and cannot be safely resumed.
    bounds_digest = _normalization_bounds_digest(norm_bounds) if preprocessing == VIDEO_PREPROCESSING else None
    # The policy holds the percentiles of the model, so that embeddings with other percentiles are stale.
    preprocessing = preprocessing_tag(preprocessing, model_norm_percentiles(predictor))
    if "input_size" not in f.attrs:
        normalization = f.attrs.get("normalization")
        bounds_changed = (
            bounds_digest is not None and f.attrs.get("normalization_bounds_digest") != bounds_digest
        )
        return "features" in f and (normalization != preprocessing or bounds_changed)

    # Creates all the metadata that is stored along with the embeddings.
    # TODO: This is currently paired with `micro_sam`-level metadata. Should we get separate for `micro_sam.v2`?
    from micro_sam.util import _get_embedding_signature
    signature = _get_embedding_signature(input_, predictor, tile_shape, halo, data_signature=data_signature)
    signature["normalization"] = preprocessing
    if bounds_digest is not None:
        signature["normalization_bounds_digest"] = bounds_digest

    stale = False
    for key, val in signature.items():
        # Missing current preprocessing metadata means stale. We still tolerate other legacy signature fields.
        if key not in f.attrs:
            if key in ("normalization", "normalization_bounds_digest"):
                stale = True
            continue
        if f.attrs[key] == val:
            continue
        # Different image data: surface as an error rather than silently overwriting it.
        if key in ("data_signature", "data_shape", "data_dtype"):
            raise RuntimeError(
                f"Embeddings file {save_path} is invalid due to mismatch in {key}: "
                f"{f.attrs.get(key)} != {val}. Please recompute embeddings in a new file."
            )
        # A version bump alone does not invalidate the embeddings.
        if key == "micro_sam_version":
            warnings.warn(
                f"The signature for {key} in embeddings file {save_path} has a mismatch: "
                f"{f.attrs.get(key)} != {val}. This key was recently added, so your embeddings are likely correct. "
                "But please recompute them if model predictions don't look as expected."
            )
            continue
        # Model, tiling or normalization changed: the saved embeddings are stale and must be recomputed.
        stale = True
    # Tiled embeddings with a mask leave out the tiles outside of it, so they are only valid for the same mask.
    stale = stale or f.attrs.get("mask_signature") != mask_signature

    if not stale:
        warn_about_precision(save_path, f.attrs.get("precision"), precision_name(_predictor_device(predictor)))
    return stale


def _write_embedding_signature(
    f, input_, predictor, tile_shape, halo, input_size, original_size, preprocessing, norm_bounds=None,
    data_signature=None,
):
    """Write the common embedding metadata plus the SAM2 preprocessing policy, bounds and precision."""
    from micro_sam.util import _write_embedding_signature as _write_common_signature

    _write_common_signature(
        f, input_, predictor, tile_shape, halo, input_size, original_size, data_signature=data_signature,
    )
    f.attrs["normalization"] = preprocessing_tag(preprocessing, model_norm_percentiles(predictor))
    if preprocessing == VIDEO_PREPROCESSING and norm_bounds is not None:
        _write_normalization_bounds(f, norm_bounds)
    # Only for the warning in `_check_saved_embeddings`.
    f.attrs["precision"] = precision_name(_predictor_device(predictor))


def _compute_2d(
    input_, predictor, f, save_path, pbar_init, pbar_update, target=None, normalization=None, data_signature=None,
):
    """Compute the embeddings of an image.

    With a `target`, the segmentation decoder runs in the same pass as the encoder and its prediction
    is written to the target, see `micro_sam.v2.batched_inference._PredictionTarget`.
    A `normalization` function normalizes the image instead of the percentiles of the model, see
    `micro_sam.v2.normalization.apply_normalization`.
    """
    from micro_sam.v2.batched_inference import _embedding_cache_is_complete

    # Check if the embeddings are already cached.
    if _embedding_cache_is_complete(f, save_path, tiled=False):
        # In this case we load the embeddings.
        features = f["features"][:]
        original_size = f.attrs["original_size"]
        input_size = f.attrs["input_size"]
        # The high-resolution features are stored as a list of datasets and are needed by the decoder.
        high_res_features = _load_list_datasets(f, "high_res_feats", lazy_loading=False)
        image_embeddings = {
            "features": features,
            "high_res_feats": high_res_features,
            "input_size": input_size,
            "original_size": original_size,
        }
        # Also set the embeddings.
        set_precomputed(predictor, image_embeddings)
        return image_embeddings

    pbar_init(1, "Compute Image Embeddings 2D")
    # Otherwise we have to compute the embeddings.
    predictor.reset_predictor()

    norm_percentiles = model_norm_percentiles(predictor)
    if target is None:
        encode_image(predictor, to_image(input_, norm_percentiles, normalization))
    else:
        from micro_sam.v2.batched_inference import _capture_encoder_output, _model_device

        device = _model_device(predictor.model)
        with target.on_devices([device]):
            with _capture_encoder_output(predictor.model) as captured:
                encode_image(predictor, to_image(input_, norm_percentiles, normalization))
            prediction = target.decode(device, captured["levels"], captured["image"], predictor._orig_hw[0])
        target.write((), prediction[0])
    features = predictor.get_image_embedding().cpu().numpy()
    high_res_features = predictor._features.get("high_res_feats")
    original_size = predictor._orig_hw
    # SAM2ImagePredictor exposes the model resolution via its underlying model, unlike the
    # video predictor which subclasses SAM2Base and has 'image_size' directly.
    input_size = predictor.model.image_size
    pbar_update(1)

    # Save the embeddings if we have a save_path.
    if save_path is not None:
        from micro_sam.util import _create_dataset_with_data
        _create_dataset_with_data(f, "features", data=features)
        # Store the high-resolution features (a list of tensors) needed by the SAM2 decoder.
        high_res_group = f.require_group("high_res_feats")
        for i, feat in enumerate(high_res_features):
            _create_dataset_with_data(high_res_group, str(i), data=feat.cpu().numpy())
        _write_embedding_signature(
            f, input_, predictor, tile_shape=None, halo=None, input_size=input_size,
            original_size=original_size, preprocessing=IMAGE_PREPROCESSING, data_signature=data_signature,
        )

    image_embeddings = {
        "features": features,
        "high_res_feats": high_res_features,
        "input_size": input_size,
        "original_size": original_size,
    }
    return image_embeddings


def _load_list_datasets(group, prefix_name, lazy_loading):
    if prefix_name not in group:
        return []

    subgroup = group[prefix_name]
    out = []
    i = 0
    while str(i) in subgroup:
        ds = subgroup[str(i)]
        out.append(ds if lazy_loading else ds[:])
        i += 1
    return out


def precompute_image_embeddings(
    predictor,
    input_: np.ndarray,
    save_path: Optional[Union[str, os.PathLike]] = None,
    lazy_loading: bool = False,
    ndim: Optional[int] = None,
    tile_shape: Optional[Tuple[int, ...]] = None,
    halo: Optional[Tuple[int, ...]] = None,
    verbose: bool = True,
    batch_size: Optional[int] = None,
    devices: Devices = None,
    num_prefetch_workers: int = 4,
    num_write_workers: int = 2,
    norm_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    pbar_init: Optional[callable] = None,
    pbar_update: Optional[callable] = None,
    decoder: Optional[torch.nn.Module] = None,
    prediction=None,
    z_block: Optional[int] = None,
    z_halo: Optional[int] = None,
    slice_wise: bool = False,
    decode_cached: bool = True,
    mask: Optional[np.ndarray] = None,
    data_signature: Optional[str] = None,
):
    """Compute the image embeddings (output of the encoder) for the input.

    If 'save_path' is given the embeddings will be loaded/saved in a zarr container.

    With a `decoder`, the segmentation decoder runs in the same encoder pass and writes its prediction to
    `prediction`. If the embeddings are loaded from `save_path`, the encoder runs again for the prediction,
    unless `decode_cached` is False.

    Args:
        predictor: The SAM2 image or video predictor.
        input_: The input image or volume.
        save_path: Optional zarr path for persistent embedding storage.
        lazy_loading: Stream embeddings from zarr instead of materializing them in memory. Without
            `save_path`, the returned `ImageEmbeddings` owns an ephemeral on-disk store; use it as a
            context manager or call `close()` when finished.
        ndim: The number of spatial dimensions. By default this is inferred from the input.
        tile_shape: Optional tile shape. Pass (y, x) for 2d data or (z, y, x) for 3d data. The
            encoder uses only the in-plane entries for 3d data.
        halo: Optional tile halo with the same axes as `tile_shape`.
        verbose: Whether to show progress.
        batch_size: The batch size used when running inference for multiple slices and / or tiles.
            By default it is looked up independently on each CUDA device from its free VRAM (see
            `recommend_batch_size`). Pass an integer to run every device at that batch size.
        devices: Device or devices used for embedding inference. If None and the predictor is on
            CUDA, all visible CUDA devices are used.
        num_prefetch_workers: Number of threads used to read and preprocess input jobs.
        num_write_workers: Number of threads used to write the embeddings. Only has an effect for
            volumes and tiled images, which are written incrementally.
        norm_bounds: Volumes only (`ndim == 3`). Precomputed (lower, upper) percentile bounds (see
            `batched_inference._volume_normalization_bounds`), computed from `input_` when not
            given. Pass this to normalize `input_` against a larger volume's bounds instead of its
            own, e.g. when `input_` is only one tile/block of that volume - every tile/block must
            share the same bounds, never estimate its own from its own, smaller, biased crop.
        pbar_init: Optional callback to initialize external progress.
        pbar_update: Optional callback to update external progress.
        decoder: The segmentation decoder, see `micro_sam.v2.instance_segmentation.get_decoder`.
        prediction: The container for the decoder prediction with shape (5, [Z,] Y, X) in float32.
            It is a numpy array, a zarr array or a z5py dataset. It is required with a `decoder`.
            Pass a function without arguments that returns the container, if the container is in the zarr at
            `save_path`. The function is called after stale embeddings were removed from this zarr.
            With `slice_wise`, a mapping from the slice index to the container (5, Y, X) of this slice.
        z_block: The number of slices that the decoder processes together for a volume,
            see `micro_sam.v2.batched_inference.resolve_z_blocking`.
        z_halo: The number of context slices on each side of a Z block.
        slice_wise: Whether the decoder processes each slice of a volume on its own,
            see `micro_sam.v2.batched_inference.encode_and_decode`.
        decode_cached: Whether the encoder runs again for the decoder prediction if the embeddings are loaded
            from `save_path`. If False, the function then only loads the embeddings and leaves `prediction`
            unchanged. A function that is passed as `prediction` is not called.
        mask: An optional boolean foreground mask with the spatial shape of the input. Tiled embeddings are not
            computed for the tiles without mask foreground in the tile or its halo (for a volume: in any slice).
            The foreground of the decoder prediction is zero outside of the mask.
            Stored embeddings that were computed with another mask are computed again.
        data_signature: The signature of the input, see `micro_sam.util._compute_data_signature`.
            By default it is computed from the input.

    Returns:
        An `ImageEmbeddings` resource. Call `close()` when finished or use it as a context manager.
    """
    ndim = input_.ndim if ndim is None else ndim
    if (decoder is None) != (prediction is None):
        raise ValueError("Pass both 'decoder' and 'prediction', or neither of them.")
    if tile_shape is not None:
        if halo is None:
            raise ValueError("The 'halo' parameter is required when 'tile_shape' is set.")
        if len(tile_shape) != ndim or len(halo) != ndim:
            raise ValueError(
                f"'tile_shape' and 'halo' must have {ndim} entries for {ndim}d data, got "
                f"{len(tile_shape)} and {len(halo)}."
            )
    in_plane_tile_shape = tile_shape[-2:] if ndim == 3 and tile_shape is not None else tile_shape
    in_plane_halo = halo[-2:] if ndim == 3 and halo is not None else halo
    # Only tiled embeddings leave out the parts outside of the mask.
    mask_signature = None if (mask is None or tile_shape is None) else get_mask_signature(mask)
    preprocessing = IMAGE_PREPROCESSING if ndim == 2 else VIDEO_PREPROCESSING
    if ndim == 2:
        configure_image_predictor(predictor)
    elif ndim == 3 and norm_bounds is None:
        from micro_sam.v2.batched_inference import _volume_normalization_bounds
        norm_bounds = _volume_normalization_bounds(input_, percentiles=model_norm_percentiles(predictor))

    is_streamed = ndim == 3 or tile_shape is not None
    temporary_path = None
    if lazy_loading and is_streamed and save_path is None:
        # Without a save path the zarr is held in memory, which defeats lazy loading. Back it by an
        # ephemeral on-disk store so the tiles / slices are streamed from disk instead.
        temporary_path = save_path = make_temp_embedding_path()
        if data_signature is None:
            data_signature = TEMPORARY_DATA_SIGNATURE

    # Handle the embedding save_path.
    # We don't have a save path, open in memory zarr file to hold tiled embeddings.
    if save_path is None:
        f = _open_embeddings(None)

    # We have a save path and it already exists. Embeddings will be loaded from it,
    # check that the saved embeddings in there match the parameters of the function call.
    elif os.path.exists(save_path):
        f = _open_embeddings(save_path, mode="a")
        if _check_saved_embeddings(
            input_, predictor, f, save_path, in_plane_tile_shape, in_plane_halo, preprocessing, norm_bounds,
            mask_signature, data_signature=data_signature,
        ):
            warnings.warn(
                f"The saved embeddings at '{save_path}' do not match the current model, tiling, normalization "
                "or mask. "
                "They will be overwritten and computed again."
            )
            # Close the old handle before truncating the store.
            getattr(f, "file", f).close()
            f = _open_embeddings(save_path, mode="w")

    # We have a save path and it does not exist yet. Create the zarr file to which the
    # embeddings will then be saved.
    else:
        f = _open_embeddings(save_path, mode="a")

    # Persist normalization metadata before any features, so a partial cache is validated the same way.
    if save_path is not None:
        f.attrs["normalization"] = preprocessing_tag(preprocessing, model_norm_percentiles(predictor))
        if ndim == 3:
            _write_normalization_bounds(f, norm_bounds)
        f.attrs["mask_signature"] = mask_signature

    from micro_sam.util import handle_pbar
    from micro_sam.v2.batched_inference import _compute_embeddings, _embedding_cache_is_complete, _PredictionTarget

    _, pbar_init, pbar_update, pbar_close = handle_pbar(verbose, pbar_init, pbar_update)

    if decoder is not None and not decode_cached:
        # The stored embeddings are only loaded, so there is no encoder pass that the decoder can share.
        if _embedding_cache_is_complete(f, save_path, tiled=in_plane_tile_shape is not None):
            decoder = None

    target = None
    if decoder is not None:
        # The store is valid now. A container that was created in it before could be lost, see above.
        if callable(prediction):
            prediction = prediction()
        image_size = int(getattr(predictor, "model", predictor).image_size)
        target = _PredictionTarget(
            decoder, prediction, image_size, z_block=z_block, z_halo=z_halo, slice_wise=slice_wise, mask=mask,
        )

    resource = ImageEmbeddings({}, store=f, temporary_path=temporary_path, path=save_path)
    embeddings = _compute_embeddings(
        input_, predictor, ndim, in_plane_tile_shape, in_plane_halo, f, save_path, lazy_loading,
        pbar_init, pbar_update, target=target, norm_bounds=norm_bounds, batch_size=batch_size, devices=devices,
        num_prefetch_workers=num_prefetch_workers, num_write_workers=num_write_workers, mask=mask,
        data_signature=data_signature,
    )

    pbar_close()
    uses_store = tile_shape is not None or (ndim == 3 and lazy_loading)
    if not uses_store:
        resource.close()
    resource.update(embeddings)
    return resource


def _shared_pos_enc(level):
    """Read the positional encoding shared by every slice. Unlike 'features' and 'fpn', it is stored once.

    Args:
        level: One stored positional-encoding level, shaped (1, 1, C, H, W).

    Returns:
        The encoding for any slice, shaped (1, C, H, W).
    """
    return level[0]


def _backbone_fpn(fpn_levels, features):
    """Rebuild the encoder's FPN levels, whose last one is stored as 'features' rather than twice.

    Args:
        fpn_levels: The stored FPN levels for one slice, all but the last.
        features: That slice's 'features', which is the missing last level.

    Returns:
        The full list of FPN levels, in the order the encoder produced them.
    """
    return list(fpn_levels) + [features]


def _to_device_tensor(data, device):
    """Convert embedding data (numpy array or torch tensor on any device) to a float tensor.

    Freshly computed embeddings may still be tensors on MPS/CUDA, which 'np.asarray' cannot
    convert; move those to the target device directly instead of via numpy.

    Args:
        data: The embedding data, either a numpy array or a torch tensor on any device.
        device: The target device for the returned tensor.

    Returns:
        The data as a float tensor on the given device.
    """
    if torch.is_tensor(data):
        return data.detach().to(device).float()
    return torch.as_tensor(np.asarray(data), device=device).float()


def tile_size(tile_embeddings):
    """Get the size of a tile from the attributes of its image embeddings.

    Args:
        tile_embeddings: The dataset with the embeddings of the tile.

    Returns:
        The size (height, width) of the tile inside of the image, with the padding that the image encoder got,
        see `micro_sam.v2.transforms.resize.TileSize`.
    """
    from micro_sam.v2.transforms.resize import TileSize

    size = np.asarray(tile_embeddings.attrs["original_size"]).reshape(-1)[-2:]
    # Tiles of SAM1 and of the other feature models are clipped to the image, so they have no padding.
    return TileSize(size, tile_embeddings.attrs.get("padding", ((0, 0), (0, 0))))


def tile_features_in_image(features: np.ndarray, size) -> np.ndarray:
    """Get the feature map of a tile for the part of the tile inside of the image.

    The feature map of a tile covers the tile padded to its full size, see `tile_size`. This function samples
    the part inside of the image. The result has the layout of the feature map of an image: it is square, and
    the content is at the top left with the aspect ratio of the tile inside of the image.

    Args:
        features: The feature map of the tile with shape (C, H, W).
        size: The size of the tile, see `tile_size`.

    Returns:
        The feature map for the tile inside of the image with shape (C, S, S).
    """
    from micro_sam.v2.transforms.resize import padded_frame

    padded, offset = padded_frame(size)
    if padded == tuple(int(value) for value in size):
        return features

    features = np.asarray(features)
    # The encoder resizes the longest side of the padded tile to its input size, so a pixel has the same
    # number of feature cells in y and x.
    cells_per_pixel = features.shape[-1] / max(padded)
    # The cells of the longest side, and the cells of the other side from the aspect ratio. This is the layout
    # that the feature map of an image has, see `micro_sam.pixel_classification._aspect_crop`.
    n_long = max(1, int(round(max(size) * cells_per_pixel)))
    out_shape = [n_long if extent == max(size) else max(1, int(round(extent / max(size) * n_long))) for extent in size]
    grid = []
    for extent, begin, n_out, n_cells in zip(size, offset, out_shape, features.shape[-2:]):
        # The centers of the output cells, in feature cells of the padded tile and then in [-1, 1].
        centers = (begin + (np.arange(n_out) + 0.5) * extent / n_out) * cells_per_pixel
        grid.append(torch.from_numpy(centers / n_cells * 2 - 1).float())
    grid = torch.stack(torch.meshgrid(grid[1], grid[0], indexing="xy"), dim=-1)[None]
    sampled = torch.nn.functional.grid_sample(
        torch.from_numpy(np.ascontiguousarray(features, dtype="float32"))[None], grid,
        mode="bilinear", padding_mode="border", align_corners=False,
    )[0].numpy()
    result = np.zeros((features.shape[0],) + (max(out_shape),) * 2, dtype=features.dtype)
    result[:, :out_shape[0], :out_shape[1]] = sampled
    return result


def set_precomputed(predictor, image_embeddings, i: Optional[int] = None, tile_id: Optional[int] = None):
    """Set precomputed image embeddings on a SAM2 image predictor.

    Only 2d embeddings are set this way. A volume's embeddings are not: the video predictor reads
    them per frame while it tracks, see `CustomVideoPredictor.init_state`.

    Args:
        predictor: The SAM2 image predictor to set the embeddings on.
        image_embeddings: The precomputed embeddings, as returned by `precompute_image_embeddings`.
        i: The slice index, which 2d embeddings do not have. Passing one raises, so that a volumetric
            call routed here by mistake fails instead of segmenting the wrong thing.
        tile_id: The tile to set, for tiled embeddings. That tile's features are read from the store
            and set as if they were those of a whole image.

    Returns:
        The predictor, with the embeddings set on it.
    """
    if tile_id is not None:
        tile_features = image_embeddings["features"][str(tile_id)]
        # The SAM2 image predictor also needs the high-resolution features (used by the decoder),
        # which are stored per tile under 'high_res_feats/{tile_id}/{level}'.
        high_res_feats = _load_list_datasets(image_embeddings["high_res_feats"], str(tile_id), lazy_loading=False)
        tile_image_embeddings = {
            "features": tile_features,
            "high_res_feats": high_res_feats,
            "input_size": tile_features.attrs["input_size"],
            # The embeddings come from the padded tile. Prompts and masks refer to the tile inside of the image.
            "original_size": [tile_size(tile_features)],
        }
        return set_precomputed(predictor, tile_image_embeddings, i=i)

    try:
        device = predictor.device()  # Works for video predictor.
    except TypeError:
        device = predictor.device  # Otherwise, for image predictor.

    features = image_embeddings["features"]
    if features.ndim != 4:
        raise ValueError(
            f"Expected 2d embeddings, whose features have 4 dimensions, got {features.ndim}. The "
            "embeddings of a volume are read by the video predictor's 'init_state' instead."
        )
    if i is not None:
        raise ValueError("The data is 2D so an index is not needed.")

    # Convert to tensors on the predictor device, as 'predictor.set_image' would for the decoder.
    image_embed = _to_device_tensor(features, device)
    high_res_feats = [_to_device_tensor(feat, device) for feat in image_embeddings["high_res_feats"]]
    predictor._features = {"image_embed": image_embed, "high_res_feats": high_res_feats}
    predictor._is_image_set = True
    predictor._orig_hw = image_embeddings["original_size"]
    return predictor
