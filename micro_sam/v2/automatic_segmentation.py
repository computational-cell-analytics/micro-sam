"""Front-end and CLI helpers for automatic instance segmentation and tracking with SAM2.

This module mirrors the micro-sam v1 `automatic_segmentation` module: it provides only the
CLI / front-end entry points and delegates all inference to the backend engines in
`micro_sam.v2.instance_segmentation` (grid-based AMG and decoder-based AIS with the segmentation decoder).

- `get_predictor_and_segmenter`: load the SAM2 predictor and the automatic segmentation generator.
- `automatic_instance_segmentation`: run automatic segmentation for a single 2d image or 3d volume.
- `automatic_tracking`: run automatic tracking for a timeseries.
"""

import os
import inspect
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

import torch

from .util import DEFAULT_MODEL, Devices, check_block_shape


def get_predictor_and_segmenter(
    model_type: str = DEFAULT_MODEL,
    checkpoint: Optional[Union[str, os.PathLike]] = None,
    device: Optional[Union[str, torch.device]] = None,
    segmentation_mode: Optional[str] = None,
    is_tiled: bool = False,
    ndim: int = 2,
    **kwargs,
) -> Tuple[object, object]:
    """Get the SAM2 predictor and the generator for automatic instance segmentation.

    Automatic segmentation with SAM2 uses one of three engines, selected via `segmentation_mode`:
    the decoder-based AIS (with the segmentation decoder of a finetuned model, e.g. 'hvit_t_cells', or a
    `checkpoint`), the grid-based AMG (no decoder), or APG, which derives candidates from the decoder
    and prompts the interactive branch with them. By default AIS is used when a decoder is available
    and AMG otherwise. APG costs several forward passes per image, so it is opt-in.

    Args:
        model_type: The SAM2 model. Either a finetuned model with a registered decoder (see
            `micro_sam.v2.util.get_model_names`) or a base backbone combined with `checkpoint`.
        checkpoint: Optional path to a custom checkpoint. It defines the SAM2 model and the segmentation decoder.
            The model size is read from the checkpoint.
        device: The torch device. By default the best available device is selected.
        segmentation_mode: The segmentation engine, one of 'amg', 'ais' or 'apg'. By default 'ais' is
            used if a decoder is available, otherwise 'amg'.
        is_tiled: Whether to return a segmenter for in-plane (xy) tiled segmentation.
        ndim: The number of spatial dimensions the segmenter is built for. Only APG needs to know:
            it propagates its prompts through a volume, which needs the video predictor.
        kwargs: Keyword arguments for the automatic mask generation (AMG) class.

    Returns:
        The SAM2 predictor (used to precompute embeddings) and the automatic segmentation generator.

    Raises:
        NoDecoderError: If `checkpoint` has no decoder, because it was trained for interactive segmentation
            only, and `segmentation_mode` is not 'amg'.
        TypeError: If `kwargs` has an argument that the segmentation engine does not know.
    """
    from ..util import get_device, _get_sam_model
    from .instance_segmentation import NoDecoderError, get_decoder, get_instance_segmentation_generator

    # Kept apart from the placement below, so 'use all visible GPUs' stays distinct from one device.
    requested_device = device
    model_device = get_device(device)

    # Volumetric APG propagates its prompts, so it needs the video predictor, which also encodes.
    predictor, _ = _get_sam_model(
        model_type=model_type, ndim=3 if (segmentation_mode == "apg" and ndim == 3) else 2,
        device=model_device, checkpoint_path=checkpoint, decoder_path=None, use_cli=True,
    )
    # A custom checkpoint can hold another backbone than the name.
    model_type = predictor.model_type

    # 'ais' and 'apg' require a decoder, 'amg' never uses one, and 'auto' prefers one if it loads.
    decoder = None
    if segmentation_mode != "amg":
        try:
            decoder = get_decoder(model_type, checkpoint=checkpoint, device=model_device)
        except NoDecoderError:
            # A custom checkpoint without decoder was trained for interactive segmentation only.
            raise
        except Exception as e:
            if segmentation_mode in ("ais", "apg"):
                raise
            print(f"Could not load a segmentation decoder for '{model_type}', falling back to AMG: {e}")

    # An explicit mode is honored; only the automatic choice falls back to what the decoder allows.
    if segmentation_mode is None:
        engine = "ais" if decoder is not None else "amg"
    else:
        engine = segmentation_mode
    if engine == "amg":  # Tags the cached embeddings, so the AMG state is not reused across models.
        kwargs.setdefault("model_type", model_type)
    segmenter = get_instance_segmentation_generator(
        # The video predictor is the SAM2 model itself, an image predictor wraps one.
        model=getattr(predictor, "model", predictor), decoder=decoder, is_tiled=is_tiled,
        segmentation_mode=engine, device=model_device, inference_device=requested_device, ndim=ndim, **kwargs,
    )
    return predictor, segmenter


def _generate_parameters(segmenter, engine, model_type, mode, ndim, generate_kwargs):
    """The parameters that `segmenter.generate` uses: its defaults, updated with `generate_kwargs`."""
    from .._provenance import default_parameters
    from .automatic_prompt_generation import default_prompt_generation
    from .postprocessing import default_postprocessing

    # The mode is recorded apart. The other names are not parameters of the post-processing.
    not_recorded = ("mode", "output", "block_shape", "halo", "intermediates")
    parameters = {
        name: value for name, value in default_parameters(segmenter.generate).items()
        if name not in not_recorded and not name.startswith("pbar")
    }
    # A model that was not loaded by micro_sam has no model type, and no default parameters.
    has_defaults = model_type is not None
    try:
        if has_defaults and engine == "ais":
            parameters.update(default_postprocessing(model_type, mode, is_volume=ndim == 3))
        elif has_defaults and engine == "apg":
            parameters.update(default_prompt_generation(model_type, is_volume=ndim == 3))
    except ValueError:  # A model type without default parameters.
        pass
    parameters.update(generate_kwargs)
    return parameters


def _provenance_step(
    predictor, segmenter, input_path, key, output_path, ndim, tile_shape, halo, mode, norm_bounds,
    generate_kwargs, started, mask_path=None, mask_key=None, selection=None,
):
    """Get the provenance step for a result of `automatic_instance_segmentation`."""
    from .._provenance import image_reference, make_step

    config = getattr(segmenter, "_generator_config", None) or {}
    model = config.get("model", getattr(predictor, "model", predictor))
    decoder = config.get("decoder")
    if "segmentation_mode" in config:
        engine = config["segmentation_mode"]
    elif not getattr(segmenter, "_is_decoder_based", False):
        engine = "amg"
    else:
        engine = "ais" if getattr(segmenter, "_has_postprocessing_mode", True) else "apg"
    model_type = getattr(model, "model_type", None) or getattr(predictor, "model_type", None)

    parameters = {"model_type": model_type, "segmentation_mode": engine}
    if engine == "ais":
        parameters["mode"] = mode
    parameters.update(ndim=ndim, tile_shape=tile_shape, halo=halo)
    if ndim == 3:
        # The bounds can be arrays with one entry per slice, so only their use is recorded.
        parameters["norm_bounds"] = "default" if norm_bounds is None else "custom"
    # The parameters of a segmenter from 'get_predictor_and_segmenter', for example for the point grid of AMG.
    init_parameters = {
        name: value for name, value in config.items()
        if name not in ("model", "decoder", "is_tiled", "segmentation_mode", "device", "inference_device", "ndim")
    }
    if init_parameters:
        parameters["segmenter"] = init_parameters
    parameters["generate"] = _generate_parameters(segmenter, engine, model_type, mode, ndim, generate_kwargs)

    model_reference = getattr(model, "_weights_reference", None)
    decoder_reference = getattr(decoder, "_weights_reference", None)
    # A joint checkpoint holds the model and the decoder. It is recorded once.
    if model_reference is not None and decoder_reference is not None and all(
        model_reference.get(field) == decoder_reference.get(field) for field in ("id", "uri", "checksum")
    ):
        decoder_reference = None

    return make_step(
        name="Automatic instance segmentation",
        category="Segmentation",
        entry_point="micro_sam.v2.automatic_segmentation.automatic_instance_segmentation",
        parameters=parameters,
        inputs=[
            image_reference(input_path, key, output_path, selection=selection),
            image_reference(mask_path, mask_key, output_path, name="mask", type=None),
            model_reference, decoder_reference,
        ],
        started=started,
    )


def _resolve_tiling(spatial_shape, tile_shape, halo, prediction_path=None):
    """Resolve the in-plane tiling for the headless entry points.

    Tiling is supported by every engine, so it is applied by default for images whose in-plane size
    exceeds the cutoff - the model resizes whatever it is given to its encoder patch, so running a
    large image in one piece shrinks the objects far below the scale the model was trained on. This
    shares `micro_sam.v2.util.resolve_default_tiling` with the annotation tools, so the CLI, the
    Python API and the GUI all tile the same image the same way, and all of them reuse the tiling of
    already stored embeddings or decoder predictions rather than recomputing them with different settings.
    Pass an all-zero `tile_shape` and `halo` to run untiled regardless of the size.

    Args:
        spatial_shape: The image shape without any channel axis, (y, x) or (z, y, x).
        tile_shape: The requested tile shape. Only its in-plane entries (the last two) are used.
        halo: The requested tile overlap. Only its in-plane entries (the last two) are used.
        prediction_path: Optional filepath of stored embeddings or decoder predictions, whose tiling is reused.

    Returns:
        The resolved in-plane tile shape and halo, None if the run stays untiled. Plus whether the result
        tiles in-plane, which decides the tiled or non-tiled segmenter.

    Raises:
        ValueError: If tiling is turned off with an all-zero tile shape but a real halo is given.
    """
    from ..precompute_state import read_decoder_prediction_tiling
    from ..util import read_cached_tiling
    from .util import resolve_default_tiling

    tile_shape = None if tile_shape is None else tuple(tile_shape[-2:])
    halo = None if halo is None else tuple(halo[-2:])
    # AIS stores only the decoder predictions, so their signature holds the tiling. APG also stores the
    # embeddings, whose tiling `resolve_default_tiling` reads.
    if tile_shape is None and prediction_path is not None and read_cached_tiling(prediction_path) is None:
        stored = read_decoder_prediction_tiling(prediction_path)
        # As for stored embeddings, a prediction without tiling does not switch off the default tiling.
        if stored is not None and stored[0] is not None:
            tile_shape = stored[0]
            halo = stored[1] if halo is None else halo
    tile_shape, halo = resolve_default_tiling(spatial_shape, tile_shape, halo, prediction_path)
    return tile_shape, halo, tile_shape is not None


def _check_generate_kwargs(segmenter, mode, ndim, generate_kwargs):
    """Check the post-processing mode and parameter names, so that a wrong value fails before the inference."""
    from .automatic_prompt_generation import AutomaticPromptGenerator, TiledAutomaticPromptGenerator
    from .instance_segmentation import amg_3d_segmentation
    from .postprocessing import check_postprocessing_mode, postprocessing_parameter_names

    is_decoder_based = getattr(segmenter, "_is_decoder_based", False)
    uses_mode = is_decoder_based and getattr(segmenter, "_has_postprocessing_mode", True)
    if uses_mode:
        check_postprocessing_mode(mode)
    if not generate_kwargs:
        return
    if uses_mode:
        names = postprocessing_parameter_names(segmenter._model_type, mode, is_volume=ndim == 3)
    else:
        # The tiled APG passes its parameters on to the generator of each tile.
        is_tiled_apg = isinstance(segmenter, TiledAutomaticPromptGenerator)
        parameters = inspect.signature(
            AutomaticPromptGenerator.generate if is_tiled_apg else segmenter.generate
        ).parameters
        if any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters.values()):
            return
        names = set(parameters)
        if not is_decoder_based and ndim == 3:
            names |= set(inspect.signature(amg_3d_segmentation).parameters)
        names -= {"self", "volume", "segmenter", "kwargs", "mask"}

    unknown = sorted(set(generate_kwargs) - names)
    if unknown:
        raise TypeError(
            f"Unknown post-processing parameters: {', '.join(unknown)}. "
            f"See `{type(segmenter).__name__}.generate` for the valid parameters."
        )


def postprocess_prediction(
    segmenter,
    mode: str,
    spatial_shape: Tuple[int, ...],
    store: Optional[Union[str, os.PathLike]] = None,
    output=None,
    block_shape: Optional[Tuple[int, ...]] = None,
    halo: Optional[Tuple[int, ...]] = None,
    **generate_kwargs,
):
    """Convert the prediction of an AIS segmenter into the segmentation, in memory or block by block.

    Args:
        segmenter: The segmenter with its prediction, see
            `micro_sam.v2.instance_segmentation.InstanceSegmentationWithDecoder`.
        mode: The post-processing mode, 'sparse' or 'dense'.
        spatial_shape: The shape of the image (Y, X) or of the volume (Z, Y, X).
        store: The Zarr path for the intermediate results of the block-wise post-processing, usually the path
            of the decoder predictions. None keeps them in memory.
        output: The container for the segmentation. By default a numpy array is allocated.
        block_shape: The block shape for the block-wise post-processing. By default
            `micro_sam.v2.postprocessing.default_block_shape` selects it; a small input is post-processed
            in memory.
        halo: The overlap of the blocks for the mode 'sparse'. By default it is derived from the parameters.
        generate_kwargs: The arguments for the 'generate' method of the segmenter.

    Returns:
        The instance segmentation in uint32: 'output', or a new numpy array.
    """
    from ..precompute_state import temporary_intermediates
    from .postprocessing import default_block_shape

    if block_shape is None:
        block_shape = default_block_shape(spatial_shape, containers=[] if output is None else [output])
    kwargs = dict(mode=mode, output=output, **generate_kwargs)
    if block_shape is None:
        return segmenter.generate(**kwargs)
    if store is None:
        return segmenter.generate(block_shape=block_shape, halo=halo, **kwargs)
    with temporary_intermediates(store) as intermediates:
        return segmenter.generate(block_shape=block_shape, halo=halo, intermediates=intermediates, **kwargs)


def segment_from_prediction(
    segmenter, prediction, mode: str, store: Optional[Union[str, os.PathLike]] = None, **generate_kwargs,
):
    """Convert a decoder prediction into the segmentation, in memory or block by block.

    The annotation tools and the headless functions use this function for a stored prediction,
    so that they post-process it in the same way.

    Args:
        segmenter: The AIS segmenter, see `micro_sam.v2.instance_segmentation.InstanceSegmentationWithDecoder`.
            The function sets the prediction as its state.
        prediction: The prediction of the decoder with shape (5, [Z,] Y, X), in memory or on disk.
        mode: The post-processing mode, 'sparse' or 'dense'.
        store: The Zarr path for the intermediate results of the block-wise post-processing, usually the path
            of the decoder predictions. None keeps them in memory.
        generate_kwargs: The arguments for `postprocess_prediction` and the 'generate' method of the segmenter.

    Returns:
        The instance segmentation in uint32.
    """
    segmenter.set_state({"prediction": prediction})
    return postprocess_prediction(segmenter, mode, tuple(prediction.shape[1:]), store=store, **generate_kwargs)


def automatic_instance_segmentation(
    predictor,
    segmenter,
    input_path: Union[str, os.PathLike, np.ndarray],
    output_path: Optional[Union[str, os.PathLike]] = None,
    model_type: str = DEFAULT_MODEL,
    checkpoint: Optional[Union[str, os.PathLike]] = None,
    key: Optional[str] = None,
    ndim: Optional[int] = None,
    tile_shape: Optional[tuple] = None,
    halo: Optional[tuple] = None,
    mode: str = "sparse",
    device: Optional[Union[str, torch.device]] = None,
    verbose: bool = True,
    batch_size: Optional[int] = 1,
    devices: Devices = None,
    num_prefetch_workers: int = 4,
    num_write_workers: int = 2,
    norm_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    decoder_prediction_path: Optional[Union[str, os.PathLike]] = None,
    output=None,
    postprocessing_block_shape: Optional[tuple] = None,
    postprocessing_halo: Optional[tuple] = None,
    mask_path: Optional[Union[str, os.PathLike, np.ndarray]] = None,
    mask_key: Optional[str] = None,
    label_name: Optional[str] = None,
    overwrite: bool = False,
    selection: Optional[Dict[str, Any]] = None,
    **generate_kwargs,
) -> np.ndarray:
    """Run automatic instance segmentation for a single input and save the result.

    The decoder-based engines (AIS and APG) run the image encoder and the segmentation decoder in one pass.
    For a volume or a tiled image, the prediction of the decoder is written to a Zarr and not held in memory.
    AIS post-processes a large prediction block by block, see `micro_sam.v2.postprocessing`.

    Args:
        predictor: The SAM2 predictor (see `get_predictor_and_segmenter`). The segmenter holds the models that
            it needs, so the function does not use it.
        segmenter: The automatic instance segmentation generator (see `get_predictor_and_segmenter`).
        input_path: The input image, either a filepath (e.g. tif or a container with `key`) or an array.
            A filepath can be the URL of a remote ome-zarr file ('s3', 'http' or 'https').
            A remote input needs an `output_path`.
            An RGB whole slide image (svs, ndpi or scn) is read tile by tile, at the pyramid level `key`.
            Only the input is read in parts: the segmentation is held in memory, unless `output` is given.
        output_path: Optional path to save the segmentation. A path that ends with '.ome.zarr' saves it as an
            ome-zarr label image: as 'labels/<label_name>' with the scale levels of an existing ome-zarr image,
            which can be the input itself, or at the root of a new file. Any other path saves it as an image file,
            by default a tif. If the result exists already, the function loads and returns it
            instead of a new computation, unless `overwrite` is True.
            With a `selection`, the result is stored in the selected part of the label image of the input.
            A new file stores only the result of the selected part.
        model_type: Retained for API compatibility; the loaded predictor determines the embedding model.
        checkpoint: Retained for API compatibility; the loaded predictor already contains its weights.
        key: The key of the image data, see `micro_sam.util.load_image_data`.
        ndim: The number of spatial dimensions (2 or 3). By default an ome-zarr image gives it with its axes.
            For any other input it is inferred from the data: a
            trailing axis of size 2, 3 or 4 is read as channels, anything else as a volume. Pass 2
            to read a 3d array as a multi-channel image (channels-first or channels-last).
        tile_shape: Shape of the tiles for tiled prediction, (y, x). See
            `micro_sam.v2.util.check_tile_shape` for the valid sizes. For a 3d AIS or APG volume,
            always the full (z, y, x) instead - it is chunked along z regardless of tiling, so the z
            entry sets that chunk too (its own default when tile_shape is None). For AIS the z entry is
            the Z block of the decoder, see `batched_inference.resolve_z_blocking`. For tiled APG it is the
            depth of the blocks that are prompted and stitched. AMG segments a
            volume slice by slice, so it stays (y, x) even for a 3d volume. By default the tiling of
            a store at 'decoder_prediction_path' is reused, else images exceeding the in-plane size threshold
            are tiled with the default tile shape and smaller ones run untiled.
        halo: Overlap of the tiles, matching `tile_shape`'s axes. By default the overlap of a store
            at 'decoder_prediction_path' is reused, else the default overlap whenever tiling is active.
        mode: The AIS post-processing mode, 'sparse' (flow) or 'dense' (multicut). Ignored for AMG.
        device: The device to run inference on.
        verbose: Whether to print progress.
        batch_size: The batch size used when running inference for multiple slices and / or tiles.
            Defaults to one. Pass None to select it per device from the free VRAM.
        devices: Inference device or devices. None uses all visible GPUs when the model is on CUDA.
        num_prefetch_workers: Number of input reading and preprocessing threads.
        num_write_workers: Number of output writing threads.
        norm_bounds: Volumes only, for the decoder-based engines. Precomputed (lower, upper) percentile
            bounds that normalize the input of the image encoder (see
            `batched_inference._volume_normalization_bounds`), computed from the input when not given.
            Pass the bounds of the whole volume when the input is only one block of it, so that a
            block of mostly background is not stretched to its own bounds.
        decoder_prediction_path: The optional Zarr path for the decoder predictions. Open them with
            `precompute_state.open_decoder_predictions`. The decoder-based engines write the predictions to
            this path during the inference. APG also writes the image embeddings to it. A later call with the
            same input, models and tiling reads them and runs no model.
            You cannot use this path with 'amg', because 'amg' has no decoder.
        output: The optional container for the segmentation with shape ([Z,] Y, X) in uint32, for example a
            zarr array for a segmentation that does not fit in memory. Only AIS supports it.
            With `mask_path`, it must be zero outside of the mask.
        postprocessing_block_shape: The block shape for the block-wise post-processing of AIS. By default
            `micro_sam.v2.postprocessing.default_block_shape` selects it; a small input is post-processed
            in memory. Its in-plane entries must be multiples of 8.
        postprocessing_halo: The overlap of the post-processing blocks for the mode 'sparse'.
            By default it is derived from the post-processing parameters.
        mask_path: An optional foreground mask, either a filepath (with `mask_key` for a container) or an array.
            Non-zero values are foreground. The mask must have the spatial shape of the input, except for
            singleton axes. The segmentation is zero outside of the mask. The model does not run for the tiles,
            slices or Z blocks without mask foreground in the unit or its halo. APG on a volume computes all
            slices of the tiles in the mask, because it needs their embeddings.
        mask_key: The key for opening `mask_path` with `elf.io.open_file`.
        label_name: The name of the label image for an ome-zarr output. By default '<name>_segmentation',
            with the name of the input image for an ome-zarr input, otherwise the normalized name of the input file.
        overwrite: Whether to replace a result that exists already at `output_path`.
        selection: The part of an ome-zarr input to segment, see `micro_sam._selection`. It maps the name of
            an axis to an index, a slice or, for the channel axis, a list of indices, for example
            `{"t": 0, "c": 1, "z": slice(20, 80)}`. The entry 's' is the index of the scale level.
            The indices are pixel coordinates at this scale level. The selection must give one time point.
            A label image in the input file can store the results of several selections. A result exists
            already if the label image holds the selected part. The label ids stay unique in the label image:
            the result of a part gets the ids after the stored maximum id.
        generate_kwargs: Additional post-processing parameters forwarded to the segmenter's `generate`.

    Returns:
        The instance segmentation in uint32: a numpy array, or 'output' if it is given.
    """
    import shutil
    import warnings

    from .._io import (
        check_output, describe_output, get_label_name, get_output_path, is_ome_zarr_path, is_wsi, load_output,
        resolve_selection, skip_existing_output, write_segmentation,
    )
    from .._provenance import timestamp
    from ..util import TEMPORARY_DATA_SIGNATURE, load_input, load_mask, make_temp_embedding_path
    from .instance_segmentation import amg_3d_segmentation, retile_instance_segmentation_generator

    check_output(input_path, output_path)
    selection = resolve_selection(input_path, key, selection)
    if output_path is not None:
        output_path = get_output_path(output_path)
        label_name = get_label_name(input_path, key=key, label_name=label_name)
        if skip_existing_output(output_path, label_name, overwrite, selection):
            stored = load_output(output_path, label_name, selection, ndim=ndim)
            if output is None:
                return stored
            output[:] = stored
            return output
    started = timestamp()

    # Normalize the input the same way the annotation tools do: squeeze singleton axes and move a
    # channel axis to the trailing RGB position, so a channels-first (C, Y, X) array is read as an
    # image rather than a volume. The spatial shape below is then the real (y, x) / (z, y, x), which
    # is what the tiling decision and the segmenters need. An ome-zarr image gives its axes. For any other
    # input, 'ndim' disambiguates a 3d array; without it a trailing axis of size 2, 3 or 4 is taken as
    # channels and anything else as a volume.
    # A whole slide image stays lazy: the tiled inference reads it tile by tile.
    raw, ndim, is_rgb, selection = load_input(input_path, key, selection, ndim, lazy_loading=is_wsi(input_path))
    spatial_shape = raw.shape[:-1] if is_rgb else raw.shape
    mask = load_mask(mask_path, spatial_shape, mask_key=mask_key, selection=selection)

    # Decoder-based segmenters encode the input themselves. AMG computes its own embeddings.
    # Both tiling variants of an engine share this, so it is safe to read before the swap below.
    is_decoder_based = getattr(segmenter, "_is_decoder_based", False)
    takes_mode = getattr(segmenter, "_has_postprocessing_mode", True)
    if not is_decoder_based and decoder_prediction_path is not None:
        raise ValueError(
            f"The segmenter {type(segmenter).__name__} has no decoder, so it has no decoder predictions. "
            "Use the 'ais' or the 'apg' engine."
        )
    if output is not None and not (is_decoder_based and takes_mode):
        raise ValueError("Only the 'ais' engine can write the segmentation to an 'output' container.")

    # Tiling is decided from the image, which the caller has usually not read yet when it builds the
    # segmenter, so swap in the tiling variant that matches. The tiling is in-plane. Only decoder-based
    # inference on a volume also takes a z entry, see below.
    requested_tile_shape, requested_halo = tile_shape, halo
    tile_shape, halo, is_tiled = _resolve_tiling(
        spatial_shape, tile_shape, halo, prediction_path=decoder_prediction_path,
    )
    check_block_shape(postprocessing_block_shape, "postprocessing_block_shape")
    swapped = retile_instance_segmentation_generator(segmenter, is_tiled=is_tiled)

    # A generator built by hand (not through the factory) records no build config, so it cannot be
    # swapped. Handing a non-tiled one the tiling we picked ourselves would silently drop it - the
    # in-plane entries are ignored there - and quietly produce the untiled result the default exists
    # to avoid. Run untiled instead, and say why, rather than claiming a tiling that never happens.
    can_tile = getattr(swapped, "_handles_tiling", False) or getattr(swapped, "_generator_config", None) is not None
    if is_tiled and requested_tile_shape is None and not can_tile:
        warnings.warn(
            f"The image is {spatial_shape}, which would be tiled by default, but this segmenter was "
            "built by hand and cannot be swapped for its tiled variant, so the image is segmented in "
            "one piece. Build it with 'get_predictor_and_segmenter' (or pass 'tile_shape' yourself) "
            "to tile."
        )
        tile_shape, halo, is_tiled = None, None, False
    segmenter = swapped
    _check_generate_kwargs(segmenter, mode, ndim, generate_kwargs)

    if is_decoder_based:
        from .postprocessing import default_block_shape

        # A tile shape with three entries also sets the Z block. Otherwise the segmenter selects it.
        z_block = z_halo = None
        if ndim == 3 and is_tiled and requested_tile_shape is not None and len(requested_tile_shape) == 3:
            z_block = int(requested_tile_shape[0])
            z_halo = int(requested_halo[0]) if requested_halo is not None and len(requested_halo) == 3 else 0

        # A large volume or tiled image keeps the prediction on disk. A store that the caller did not select
        # is removed after the call. An input that is small enough for the in-memory post-processing also keeps
        # its prediction in memory, because writing and removing the store takes longer than the decoder.
        # APG also stores its image embeddings, so it always gets a store.
        store, temporary_store = decoder_prediction_path, None
        in_memory = takes_mode and postprocessing_block_shape is None and default_block_shape(spatial_shape) is None
        if store is None and (ndim == 3 or tile_shape is not None) and not in_memory:
            store = temporary_store = make_temp_embedding_path()
        try:
            segmenter.initialize(
                raw, ndim=ndim, tile_shape=tile_shape, halo=halo, z_block=z_block, z_halo=z_halo,
                norm_bounds=norm_bounds if ndim == 3 else None, batch_size=batch_size,
                # Without a device selection, the segmenter uses its device intent.
                devices=devices if devices is not None else device,
                num_prefetch_workers=num_prefetch_workers, num_write_workers=num_write_workers,
                verbose=verbose, save_path=store, mask=mask,
                # A temporary store is removed below. The input is not hashed for it.
                data_signature=None if temporary_store is None else TEMPORARY_DATA_SIGNATURE,
            )
            if takes_mode:
                segmentation = postprocess_prediction(
                    segmenter, mode, spatial_shape, store=store, output=output,
                    block_shape=postprocessing_block_shape, halo=postprocessing_halo, verbose=verbose,
                    **generate_kwargs,
                )
            else:
                segmentation = segmenter.generate(**generate_kwargs)
        finally:
            if store is not None:
                segmenter.clear_state()
            if temporary_store is not None:
                shutil.rmtree(temporary_store, ignore_errors=True)

    elif ndim == 3:
        # Grid-based AMG on a volume: segment slice-by-slice and stitch across z.
        segmentation = amg_3d_segmentation(
            raw, segmenter, tile_shape=tile_shape, halo=halo, verbose=verbose, mask=mask, **generate_kwargs,
        )
    else:
        # Grid-based AMG on a single 2d image. The segmenter computes its own embeddings.
        init_kwargs = {"tile_shape": tile_shape, "halo": halo} if tile_shape is not None else {}
        segmenter.initialize(raw, verbose=verbose, mask=mask, **init_kwargs)
        segmentation = segmenter.generate(**generate_kwargs)

    if output_path is not None:
        provenance = None
        if is_ome_zarr_path(output_path):
            provenance = [_provenance_step(
                predictor, segmenter, input_path, key, output_path, ndim, tile_shape, halo, mode, norm_bounds,
                generate_kwargs, started, mask_path=mask_path, mask_key=mask_key, selection=selection,
            )]
        id_offset = write_segmentation(
            output_path, np.asarray(segmentation[:]), label_name=label_name, overwrite=overwrite,
            provenance=provenance, selection=selection, unique_ids=True,
        )
        if id_offset:
            # Return the segmentation with the label ids that are stored.
            stored = np.asarray(segmentation[:])
            stored[stored != 0] += np.asarray(id_offset, dtype=stored.dtype)
            segmentation[:] = stored
        if verbose:
            print(f"The automatic segmentation results are stored in {describe_output(output_path, label_name)}.")

    return segmentation


def automatic_tracking(
    predictor,
    segmenter,
    input_path: Union[str, os.PathLike, np.ndarray],
    output_path: Optional[Union[str, os.PathLike]] = None,
    key: Optional[str] = None,
    tile_shape: Optional[tuple] = None,
    halo: Optional[tuple] = None,
    mode: str = "sparse",
    device: Optional[Union[str, torch.device]] = None,
    gap_closing: Optional[int] = None,
    min_time_extent: Optional[int] = None,
    verbose: bool = True,
    selection: Optional[Dict[str, Any]] = None,
    **generate_kwargs,
):
    """Run automatic tracking for a timeseries.

    Each frame is segmented independently with the segmenter, the
    per-frame results are relabeled to globally-unique ids, and the objects are linked across frames
    with Trackastra (see `micro_sam.v1.multi_dimensional_segmentation.track_across_frames`).

    AIS predicts all frames in one pass, as images with the intensity normalization of the full series.
    The tracking tool does the same, so both give the same segmentation.
    AMG and APG segment each frame with `automatic_instance_segmentation`.

    Args:
        predictor: The SAM2 predictor (see `get_predictor_and_segmenter`).
        segmenter: The automatic instance segmentation generator (see `get_predictor_and_segmenter`).
        input_path: The input timeseries, a filepath (tif / container with `key`) or a (T, Y, X) array.
            A filepath can be the URL of a remote ome-zarr file ('s3', 'http' or 'https').
            A remote input needs an `output_path`.
        output_path: Optional folder to save the tracking result in CTC format.
        key: The key of the image data, see `micro_sam.util.load_image_data`.
        tile_shape: Shape of the tiles for tiled per-frame prediction, (y, x). By default frames
            exceeding the in-plane size threshold are tiled with the default tile shape.
        halo: Overlap of the tiles for tiled per-frame prediction. By default the default overlap
            is used whenever tiling is active.
        mode: The AIS post-processing mode, 'sparse' (flow) or 'dense' (multicut). Ignored for AMG.
        device: The device to run inference on.
        gap_closing: If given, close gaps in the tracks over this many frames.
        min_time_extent: If given, require tracks to span at least this many frames.
        verbose: Whether to print progress.
        selection: The part of an ome-zarr input to track, see `micro_sam._selection`. It maps the name of
            an axis to an index or a slice, for example `{"t": slice(0, 50), "c": 1, "z": 4}`.
            The entry 's' is the index of the scale level. The selected data must be a (T, Y, X) timeseries.
        generate_kwargs: Additional post-processing parameters forwarded to the segmenter's `generate`.

    Returns:
        The tracking result, a (T, Y, X) array where each object is labeled by its track id.
        The lineages, encoding cell divisions.
    """
    import shutil

    from tqdm import trange

    from .._io import check_output
    from ..precompute_state import get_decoder_predictions
    from ..util import TEMPORARY_DATA_SIGNATURE, load_timeseries, make_temp_embedding_path
    from ..v1.multi_dimensional_segmentation import _require_trackastra, track_across_frames
    from .instance_segmentation import retile_instance_segmentation_generator

    check_output(input_path, output_path)
    _require_trackastra()
    timeseries = load_timeseries(input_path, key, selection)

    # Every frame has the same shape, so resolve the tiling and swap the segmenter once here rather
    # than per frame, then pass the resolved settings down.
    tile_shape, halo, is_tiled = _resolve_tiling(timeseries.shape[1:], tile_shape, halo)
    segmenter = retile_instance_segmentation_generator(segmenter, is_tiled=is_tiled)
    _check_generate_kwargs(segmenter, mode, 2, generate_kwargs)
    n_frames = timeseries.shape[0]
    uses_decoder_postprocessing = (
        getattr(segmenter, "_is_decoder_based", False) and getattr(segmenter, "_has_postprocessing_mode", True)
    )

    store = None
    if uses_decoder_postprocessing:
        # The predictions of all frames stay on disk. Only the prediction of one frame is in memory.
        store = make_temp_embedding_path()

        def segment_frames():
            predictions, _ = get_decoder_predictions(
                segmenter._encoder_predictor(3), segmenter._decoder, timeseries, 3, store,
                state_index=range(n_frames), tile_shape=tile_shape, halo=halo, batch_size=1,
                devices=segmenter._inference_devices(device), verbose=verbose,
                data_signature=TEMPORARY_DATA_SIGNATURE,
            )
            for t in trange(n_frames, desc="Segment frames", disable=not verbose):
                yield segment_from_prediction(
                    segmenter, predictions[t], mode, store=store, verbose=False, **generate_kwargs,
                )
    else:
        # None means "default" to the per-frame call, so keep an untiled run explicit.
        frame_tiling = (tile_shape, halo) if is_tiled else ((0, 0), (0, 0))

        def segment_frames():
            for t in trange(n_frames, desc="Segment frames", disable=not verbose):
                yield automatic_instance_segmentation(
                    predictor=predictor, segmenter=segmenter, input_path=timeseries[t], ndim=2,
                    tile_shape=frame_tiling[0], halo=frame_tiling[1], mode=mode, device=device, verbose=False,
                    **generate_kwargs,
                )

    # Segment every frame independently and relabel so ids do not overlap across frames.
    segmentation = np.zeros(timeseries.shape, dtype="uint32")
    offset = 0
    try:
        for t, frame_seg in enumerate(segment_frames()):
            max_id = int(frame_seg.max())
            if max_id == 0:
                continue
            frame_seg[frame_seg != 0] += offset
            offset += max_id
            segmentation[t] = frame_seg
    finally:
        if store is not None:
            segmenter.clear_state()
            shutil.rmtree(store, ignore_errors=True)

    segmentation, lineage = track_across_frames(
        timeseries=timeseries, segmentation=segmentation, gap_closing=gap_closing,
        min_time_extent=min_time_extent, verbose=verbose, output_folder=output_path,
    )
    return segmentation, lineage
