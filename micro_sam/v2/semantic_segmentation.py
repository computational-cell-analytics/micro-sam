"""Automatic semantic segmentation with a SAM2 image encoder and the Hiera-U decoder.

The models predict one class id per voxel. The class layout comes from the label transform that the model
was trained with. :func:`micro_sam.v2.transforms.labels.semantic_labels` derives the three class layout of
background, object boundary and object interior from an instance segmentation.
"""

import os
from typing import Callable, Optional, Tuple, Union

import numpy as np

import torch

from torch_em.util.prediction import predict_with_halo

from micro_sam.v2.models.hiera_u import HieraUSAM2
from micro_sam.v2.normalization import normalize_raw
from micro_sam.util import get_device, load_checkpoint
from micro_sam.v2.util import (
    autocast_dtype, detect_sam2_backbone, CFG_PATHS, DEFAULT_TILE_SHAPE, DEFAULT_HALO,
    _build_sam2_backbone, get_sam2_model, strip_wrapper_prefixes,
)

# The z tile and z halo for the tiled prediction of a volume. A tile with its halo on each side has
# 4 + 2 * 2 = 8 slices, the depth of the training crop of the semantic model.
DEFAULT_TILE_Z = 4
DEFAULT_HALO_Z = 2


def get_semantic_model(
    model_type: Optional[str] = None,
    num_classes: Optional[int] = None,
    checkpoint_path: Optional[Union[str, os.PathLike]] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.nn.Module:
    """Get a Hiera-U model for semantic segmentation.

    Args:
        model_type: The SAM2 encoder variant the model was trained with. By default it is read from the checkpoint.
            With `checkpoint_path`, the backbone of the checkpoint replaces the backbone of this name.
        num_classes: The number of semantic classes, the background class included.
            One selects a binary model with a single foreground channel. By default it is read from the checkpoint.
        checkpoint_path: The 'best.pt' or 'latest.pt' file of a training run. The checkpoint replaces every
            weight, so the pretrained weights of `model_type` are not downloaded. The model keeps the pretrained
            SAM2 encoder and an untrained decoder if this is None.
        device: The device to load the model on. Auto-selects if None.

    Returns:
        The model in evaluation mode.

    Raises:
        ValueError: If the checkpoint holds no finetuned model for semantic segmentation, if its number of classes
            differs from `num_classes`, or if `model_type` or `num_classes` is missing without a checkpoint.
    """
    device = get_device(device)
    if checkpoint_path is None:
        if model_type is None or num_classes is None:
            raise ValueError("Pass 'model_type' and 'num_classes' to get a model without a checkpoint.")
        model_state = None
        encoder = get_sam2_model(model_type=model_type, input_type="images", device=device).image_encoder
    else:
        checkpoint = load_checkpoint(checkpoint_path, map_location=device)
        model_state = strip_wrapper_prefixes(checkpoint.get("model_state", {}))
        if "decoder.out_conv.weight" not in model_state:
            raise ValueError(
                f"'{checkpoint_path}' holds no model for semantic segmentation. "
                "Train one with 'micro_sam train --mode semantic' and pass its 'best.pt' file."
            )
        # A model for instance segmentation with as many channels as classes would load without an error.
        if checkpoint.get("decoder_task", "instance") != "semantic":
            raise ValueError(
                f"'{checkpoint_path}' holds a model for automatic instance segmentation. "
                "Use it with 'micro_sam inference segmentation' in the command line, or load its decoder with "
                "'micro_sam.v2.instance_segmentation.get_decoder' in python."
            )
        checkpoint_classes = int(model_state["decoder.out_conv.weight"].shape[0])
        if num_classes not in (None, checkpoint_classes):
            raise ValueError(f"'{checkpoint_path}' holds a model for {checkpoint_classes} classes, not {num_classes}.")
        num_classes = checkpoint_classes
        prefix = "encoder.inner."
        encoder_state = {"image_encoder." + k[len(prefix):]: v for k, v in model_state.items() if k.startswith(prefix)}
        backbone = detect_sam2_backbone(encoder_state)
        if model_type is None:
            model_type = checkpoint["encoder_model_type"]
        if backbone != model_type[:6]:
            print(f"The checkpoint holds a '{backbone}' model, so it is used instead of '{model_type[:6]}'.")
            model_type = backbone + model_type[6:]
        sam2_model = _build_sam2_backbone(CFG_PATHS[backbone], None, device, "images")
        if checkpoint.get("peft_kwargs") is not None:
            from micro_sam.models.peft import deserialize_peft_kwargs
            from micro_sam.v2.models.peft_sam2 import PEFT_MODULES, PEFT_Sam2
            peft_kwargs = deserialize_peft_kwargs(checkpoint["peft_kwargs"], PEFT_MODULES)
            peft_kwargs.pop("quantize", None)  # The model is not quantized for inference.
            sam2_model = PEFT_Sam2(sam2_model, **peft_kwargs).sam
        encoder = sam2_model.image_encoder

    model = HieraUSAM2(encoder=encoder, out_channels=num_classes, semantic=True, model_type=model_type).to(device)
    if model_state is not None:
        model.load_state_dict(model_state)
    model.eval()
    return model


def _resolve_tiling(spatial_shape, tile_shape, halo):
    """Get the tile shape and halo with one entry per spatial axis. An all-zero in-plane tile shape turns tiling off."""
    is_3d = len(spatial_shape) == 3
    tile_shape = DEFAULT_TILE_SHAPE if tile_shape is None else tuple(tile_shape)
    is_untiled = not any(tile_shape[-2:])
    if halo is None:
        halo = (0, 0) if is_untiled else DEFAULT_HALO
    halo = tuple(halo)
    if is_untiled:
        if any(halo[-2:]):
            raise ValueError(f"The halo {halo} needs a tile shape, but tiling is turned off.")
        tile_shape = tile_shape[:-2] + tuple(spatial_shape[-2:])
    if is_3d and len(tile_shape) == 2:
        tile_shape = (DEFAULT_TILE_Z,) + tile_shape
    if is_3d and len(halo) == 2:
        halo = (DEFAULT_HALO_Z,) + halo
    if len(tile_shape) != len(spatial_shape) or len(halo) != len(spatial_shape) or min(tile_shape) < 1:
        raise ValueError(f"The tile shape {tile_shape} and the halo {halo} do not fit the image shape {spatial_shape}.")
    return tile_shape, halo


def semantic_segmentation(
    model: torch.nn.Module,
    raw: np.ndarray,
    tile_shape: Optional[Tuple[int, ...]] = None,
    halo: Optional[Tuple[int, ...]] = None,
    verbose: bool = True,
    normalize: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    with_channels: bool = False,
) -> np.ndarray:
    """Run semantic segmentation on an image or a volume.

    The raw data is normalized once over the whole input and is then predicted in tiles. The model resizes
    every tile to its encoder size, so the tile shape plus twice the halo sets the scale at which the model
    sees the objects. Keep that sum close to the training patch shape.

    Args:
        model: The semantic segmentation model, see :func:`get_semantic_model`.
        raw: The image of shape (Y, X), or the volume of shape (Z, Y, X). With a trailing axis of three channels
            for `with_channels`.
        tile_shape: The inner shape of a prediction tile. Uses the micro-sam tiling defaults if None.
            A volume also takes the in-plane shape (Y, X) only. An all-zero in-plane shape turns the tiling
            in the plane off.
        halo: The halo added to every side of a tile. Uses the micro-sam tiling defaults if None.
            A volume also takes the in-plane halo (Y, X) only.
        verbose: Whether to show a progress bar.
        normalize: A function that maps the whole input to float values in [0, 1], with the shape of the input.
            It replaces the default percentile normalization. The input is normalized once, before the tiling.
        with_channels: Whether the raw data has a trailing channel axis. Each channel is normalized on its own.

    Returns:
        The class ids, with the spatial shape of the raw data. A binary model returns the foreground mask.
    """
    spatial_shape = raw.shape[:-1] if with_channels else raw.shape
    if len(spatial_shape) not in (2, 3):
        raise ValueError(
            f"The raw data has {len(spatial_shape)} spatial dimensions. "
            "Expected an image (Y, X) or a volume (Z, Y, X)."
        )
    if with_channels and raw.shape[-1] != 3:
        raise ValueError(f"The raw data has {raw.shape[-1]} channels. Expected three channels.")

    is_3d = len(spatial_shape) == 3
    tile_shape, halo = _resolve_tiling(spatial_shape, tile_shape, halo)

    # 2d normalizes over the image and 3d over every z slice, which is what the training transforms do.
    if normalize is None:
        normalized = normalize_raw(raw, axis=(1, 2) if is_3d else (0, 1))
    else:
        normalized = normalize(raw)
        if normalized.shape != raw.shape:
            raise ValueError(f"The normalization changed the shape from {raw.shape} to {normalized.shape}.")

    if with_channels:
        normalized = np.moveaxis(normalized, -1, 0)

    device = next(model.parameters()).device
    dtype = autocast_dtype(device)

    def prediction_function(net, inp):
        # The tiles arrive as (B, C, Z, Y, X) or (B, C, Y, X), and the encoder expects three channels.
        x = inp if with_channels else torch.cat([inp] * 3, dim=1)
        if not is_3d:
            x = x.unsqueeze(2)  # the model always expects a z axis
        if dtype is None:
            prediction = net(x)
        else:
            with torch.autocast(device_type=device.type, dtype=dtype):
                prediction = net(x)
        prediction = prediction.float()
        return prediction if is_3d else prediction.squeeze(2)

    logits = predict_with_halo(
        input_=normalized,
        model=model,
        gpu_ids=[device],
        block_shape=tile_shape,
        halo=halo,
        with_channels=with_channels,
        preprocess=None,
        prediction_function=prediction_function,
        disable_tqdm=not verbose,
        tqdm_desc="Run semantic segmentation",
    )
    # A single output channel holds the foreground logits of a binary model.
    if logits.shape[0] == 1:
        return (logits[0] > 0).astype("uint8")
    return np.argmax(logits, axis=0).astype(np.min_scalar_type(logits.shape[0] - 1))
