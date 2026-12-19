"""Precompute and cache image embeddings for image data (SAM1, SAM2 or VFM encoders).
"""

import os
import pickle
import inspect
from contextlib import contextmanager
from glob import glob
from numbers import Integral
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union
from uuid import uuid4

import numpy as np

import torch

from segment_anything.predictor import SamPredictor

from . import util
from .util import AutoSegBase


def cache_amg_state(
    predictor: SamPredictor,
    raw: np.ndarray,
    image_embeddings: util.ImageEmbeddings,
    save_path: Union[str, os.PathLike],
    verbose: bool = True,
    i: Optional[int] = None,
    **kwargs,
) -> AutoSegBase:
    """Compute and cache or load the state for the automatic mask generator.

    Args:
        predictor: The Segment Anything predictor.
        raw: The image data.
        image_embeddings: The image embeddings.
        save_path: The embedding save path. The AMG state will be stored in 'save_path/amg_state.pickle'.
        verbose: Whether to run the computation verbose. By default, set to 'True'.
        i: The index for which to cache the state.
        kwargs: The keyword arguments for the amg class.

    Returns:
        The automatic mask generator class with the cached state.
    """
    # Imported here rather than at module scope: SAM1 instance segmentation pulls in the torch_em
    # training stack, which a SAM2 precompute run does not need and which dominates its start-up.
    from .v1 import instance_segmentation

    is_tiled = image_embeddings["input_size"] is None
    amg = instance_segmentation.get_instance_segmentation_generator(predictor, is_tiled=is_tiled, **kwargs)

    # If i is given we compute the state for a given slice/frame.
    # And we have to save the state for slices/frames separately.
    if i is None:
        save_path_amg = os.path.join(save_path, "amg_state.pickle")
    else:
        os.makedirs(os.path.join(save_path, "amg_state"), exist_ok=True)
        save_path_amg = os.path.join(save_path, "amg_state", f"state-{i}.pkl")

    if os.path.exists(save_path_amg):
        if verbose:
            print("Load the AMG state from", save_path_amg)
        with open(save_path_amg, "rb") as f:
            amg_state = pickle.load(f)
        amg.set_state(amg_state)
        return amg

    if verbose:
        print("Precomputing the state for instance segmentation.")

    amg.initialize(raw if i is None else raw[i], image_embeddings=image_embeddings, verbose=verbose, i=i)
    amg_state = amg.get_state()

    # put all state onto the cpu so that the state can be deserialized without a gpu
    new_crop_list = []
    for mask_data in amg_state["crop_list"]:
        for k, v in mask_data.items():
            if torch.is_tensor(v):
                mask_data[k] = v.cpu()
        new_crop_list.append(mask_data)
    amg_state["crop_list"] = new_crop_list

    with open(save_path_amg, "wb") as f:
        pickle.dump(amg_state, f)

    return amg


def cache_is_state(
    predictor: SamPredictor,
    decoder: torch.nn.Module,
    raw: np.ndarray,
    image_embeddings: util.ImageEmbeddings,
    save_path: Union[str, os.PathLike],
    verbose: bool = True,
    i: Optional[int] = None,
    skip_load: bool = False,
    **kwargs,
) -> Optional[AutoSegBase]:
    """Compute and cache or load the state for the decoder-based instance segmentation.

    Args:
        predictor: The Segment Anything predictor.
        decoder: The instance segmentation decoder.
        raw: The image data.
        image_embeddings: The image embeddings.
        save_path: The embedding save path. The state will be stored in 'save_path/is_state.h5'.
        verbose: Whether to run the computation verbose. By default, set to 'True'.
        i: The index for which to cache the state.
        skip_load: Skip loading the state if it is precomputed. By default, set to 'False'.
        kwargs: The keyword arguments for the instance segmentation class.

    Returns:
        The instance segmentation class with the cached state.
    """
    import h5py

    from .v1 import instance_segmentation

    is_tiled = image_embeddings["input_size"] is None
    amg = instance_segmentation.get_instance_segmentation_generator(
        predictor, is_tiled=is_tiled, decoder=decoder, **kwargs
    )

    # If i is given we compute the state for a given slice/frame.
    # And we have to save the state for slices/frames separately.
    save_path = os.path.join(save_path, "is_state.h5")
    save_key = "state" if i is None else f"state-{i}"

    with h5py.File(save_path, "a") as f:
        if save_key in f:
            if skip_load:  # Skip loading to speed this up for cases where we don't need the return val.
                return

            if verbose:
                print("Load instance segmentation state from", save_path, ":", save_key)
            g = f[save_key]
            state = {
                "foreground": g["foreground"][:],
                "boundary_distances": g["boundary_distances"][:],
                "center_distances": g["center_distances"][:],
            }
            amg.set_state(state)
            return amg

    if verbose:
        print("Precomputing the state for instance segmentation.")

    amg.initialize(raw, image_embeddings=image_embeddings, verbose=verbose, i=i)
    state = amg.get_state()

    with h5py.File(save_path, "a") as f:
        g = f.create_group(save_key)
        g.create_dataset("foreground", data=state["foreground"], compression="gzip")
        g.create_dataset("boundary_distances", data=state["boundary_distances"], compression="gzip")
        g.create_dataset("center_distances", data=state["center_distances"], compression="gzip")

    return amg


AUTOSEG_STATE_GROUP = "autoseg_state"
AUTOSEG_STATE_ATTRIBUTE = "autoseg_state"
AUTOSEG_STATE_VERSION = 1
# The group for the intermediate results of a post-processing run. It is not inside the state group,
# because the number of entries of the state group is the number of states.
TEMPORARY_GROUP = "autoseg_tmp"


def _autoseg_state_key(i):
    """Return the Zarr key for a whole-image/volume state or a per-slice state."""
    return "state" if i is None else f"state-{i}"


def _get_autoseg_state_group(embeddings, mode, create=False):
    """Return the mode-specific state group from an open embedding Zarr."""
    if mode not in ("amg", "ais"):
        raise ValueError(f"Invalid automatic segmentation mode: {mode}")

    if create:
        root = embeddings.require_group(AUTOSEG_STATE_GROUP)
        group = root.require_group(mode)
        group.attrs["version"] = AUTOSEG_STATE_VERSION
        return group

    if AUTOSEG_STATE_GROUP not in embeddings:
        return None
    root = embeddings[AUTOSEG_STATE_GROUP]
    return root.get(mode, None)


def _record_autoseg_state(embeddings, mode, group):
    """Record which automatic-segmentation states are present in the embedding metadata."""
    modes = embeddings.attrs.get(AUTOSEG_STATE_ATTRIBUTE, [])
    if isinstance(modes, str):
        modes = [modes]
    modes = sorted(set(modes) | {mode})
    embeddings.attrs[AUTOSEG_STATE_ATTRIBUTE] = modes
    group.attrs["state_count"] = len(group)


# Embedding metadata that defines the identity of the embeddings the state was computed from. If any
# of these change (image, tiling, model, normalization) the cached state is stale and must not be
# reused. 'micro_sam_version' is deliberately excluded (a version bump alone does not invalidate it).
EMBEDDING_SIGNATURE_KEYS = ("data_signature", "tile_shape", "halo", "normalization", "model_name", "model_hash")


def _embedding_signature(save_path):
    """A stable signature of the embeddings at `save_path`, or None if it cannot be read.

    Stamped into the cached automatic-segmentation state so it is not reused against embeddings that
    were recomputed with different settings (e.g. tiling toggled) but the same image data.
    """
    if save_path is None:
        return None
    try:
        attrs = dict(util._open_embeddings(save_path, mode="r").attrs)
    except Exception:
        return None
    return "|".join(f"{key}={attrs.get(key)}" for key in EMBEDDING_SIGNATURE_KEYS)


def _signature_matches(cached, requested):
    """Whether a cached signature is compatible: equal, or unknown on either side (lenient)."""
    return cached is None or requested is None or cached == requested


def _save_amg_state_v2(segmenter, save_path, key, embedding_signature=None):
    """Serialize an AMG state as a byte array inside the embedding Zarr."""
    state = segmenter.get_state()
    payload = np.frombuffer(pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL), dtype="uint8")

    embeddings = util._open_embeddings(save_path, mode="a")
    group = _get_autoseg_state_group(embeddings, "amg", create=True)
    if key in group:
        del group[key]
    chunks = (min(len(payload), 1024 ** 2),)
    dataset = util._create_dataset_with_data(group, key, data=payload, chunks=chunks)
    if embedding_signature is not None:
        dataset.attrs["embedding_signature"] = embedding_signature
    _record_autoseg_state(embeddings, "amg", group)


def _load_amg_state_v2(save_path, key):
    """Load one AMG state from the embedding Zarr, without touching other slice states."""
    embeddings = util._open_embeddings(save_path, mode="r")
    group = _get_autoseg_state_group(embeddings, "amg")
    if group is None or key not in group:
        return None
    dataset = group[key]
    state = pickle.loads(np.asarray(dataset[:], dtype="uint8").tobytes())
    state["embedding_signature"] = dataset.attrs.get("embedding_signature", None)
    return state


def decoder_prediction_signature(
    input_, sam_model, decoder, ndim, tile_shape=None, halo=None, z_block=None, z_halo=None, norm_bounds=None,
    data_signature=None,
):
    """Get the signature that identifies the decoder predictions for an input.

    Args:
        input_: The image or volume.
        sam_model: The SAM2 model that provides the image encoder.
        decoder: The segmentation decoder.
        ndim: The number of spatial dimensions (2 or 3).
        tile_shape: The in-plane tile shape, or None without tiling.
        halo: The in-plane overlap of the tiles.
        z_block: The number of slices per decoder block for a volume.
        z_halo: The number of context slices on each side of a decoder block.
        norm_bounds: The percentile bounds for the normalization of a volume.
        data_signature: The signature of the input, see `micro_sam.util._compute_data_signature`.
            By default it is computed from the input.

    Returns:
        The signature as a dictionary that can be stored in Zarr attributes.
    """
    from .v2.normalization import IMAGE_PREPROCESSING, VIDEO_PREPROCESSING
    from .v2.util import _normalization_bounds_digest

    def as_list(value):
        return None if value is None else [int(v) for v in value]

    return {
        "data_signature": util._compute_data_signature(input_) if data_signature is None else data_signature,
        "model_name": getattr(sam_model, "model_name", None),
        "model_hash": getattr(sam_model, "_hash", None),
        "decoder": getattr(decoder, "checkpoint_hash", None),
        "tile_shape": as_list(tile_shape),
        "halo": as_list(halo),
        "z_block": None if z_block is None else int(z_block),
        "z_halo": None if z_halo is None else int(z_halo),
        "normalization": IMAGE_PREPROCESSING if ndim == 2 else VIDEO_PREPROCESSING,
        "normalization_bounds_digest": _normalization_bounds_digest(norm_bounds) if ndim == 3 else None,
    }


def _prediction_chunks(shape, tile_shape):
    """Get the chunks for a prediction dataset, with one chunk per channel and per slice.

    Each tile must cover full chunks, so that two writers of the inference pipeline never share a chunk.
    The tile shape is a multiple of 8, see `micro_sam.v2.util.check_tile_shape`.
    """
    def in_plane_chunk(size, tile):
        if tile is None or tile >= size:  # One tile covers the axis, so the chunk needs no alignment.
            return min(size, 512)
        return util._aligned_chunk(tile, size, 512)

    tiles = (None, None) if tile_shape is None else tile_shape
    in_plane = tuple(in_plane_chunk(int(size), tile) for size, tile in zip(shape[-2:], tiles))
    return (1,) * (len(shape) - 2) + in_plane


def create_decoder_predictions(save_path, shape, signature, tile_shape=None, state_index=None):
    """Create the dataset for the decoder predictions in the embedding Zarr.

    The state is not complete until `finish_decoder_predictions` is called.

    Args:
        save_path: The Zarr path for the predictions.
        shape: The shape of the predictions, (5, *spatial).
        signature: The signature of the predictions, see `decoder_prediction_signature`.
        tile_shape: The in-plane tile shape of the inference, or None without tiling.
        state_index: The slice index of a per-slice state, or None for the whole image / volume.

    Returns:
        The empty prediction dataset in float32.
    """
    embeddings = util._open_embeddings(save_path, mode="a")
    group = _get_autoseg_state_group(embeddings, "ais", create=True)
    key = _autoseg_state_key(state_index)
    if key in group:
        del group[key]
    state_group = group.create_group(key)
    state_group.attrs["complete"] = False
    state_group.attrs["signature"] = signature
    return util._create_dataset_without_data(
        state_group, "prediction", shape=tuple(int(s) for s in shape), dtype="float32",
        chunks=_prediction_chunks(shape, tile_shape),
    )


def finish_decoder_predictions(save_path, state_index=None):
    """Mark the decoder predictions in the embedding Zarr as complete.

    Args:
        save_path: The Zarr path that holds the predictions.
        state_index: The slice index of a per-slice state, or None for the whole image / volume.
    """
    embeddings = util._open_embeddings(save_path, mode="a")
    group = _get_autoseg_state_group(embeddings, "ais")
    group[_autoseg_state_key(state_index)].attrs["complete"] = True
    _record_autoseg_state(embeddings, "ais", group)


def open_decoder_predictions(save_path, state_index=None, signature=None):
    """Open the stored decoder predictions from the embedding Zarr.

    The function does not load the predictions into memory.

    Args:
        save_path: The Zarr path that holds the predictions.
        state_index: The slice index of a per-slice state, or None for the whole image / volume.
        signature: The expected signature, see `decoder_prediction_signature`. If it is given, the function
            returns the predictions only if they are complete and each entry of the signature matches.

    Returns:
        The on-disk prediction dataset, shape (5, *spatial), or None if there are no predictions.
    """
    if not os.path.exists(save_path):
        return None
    embeddings = util._open_embeddings(save_path, mode="r")
    group = _get_autoseg_state_group(embeddings, "ais")
    key = _autoseg_state_key(state_index)
    if group is None or key not in group:
        return None
    state_group = group[key]
    if signature is not None:
        stored = state_group.attrs.get("signature", None)
        if stored is None or not state_group.attrs.get("complete", False):
            return None
        if any(stored.get(name) != value for name, value in signature.items()):
            return None
    return state_group["prediction"]


def read_decoder_prediction_tiling(save_path, state_index=None):
    """Read the in-plane tiling that stored decoder predictions were computed with.

    The tiling is part of the signature of the predictions, so predictions with another tiling than the
    requested one are computed again. A caller without a tiling of its own can thus use this tiling.

    Args:
        save_path: The Zarr path that holds the predictions.
        state_index: The slice index of a per-slice state, or None for the whole image / volume.

    Returns:
        The in-plane (tile_shape, halo) of the predictions, where a tile shape of None means that they were
        computed without tiling. None if `save_path` holds no complete predictions.
    """
    if not isinstance(save_path, (str, os.PathLike)) or not os.path.exists(save_path):
        return None
    try:
        group = _get_autoseg_state_group(util._open_embeddings(save_path, mode="r"), "ais")
    except (OSError, RuntimeError):  # Not a readable container.
        return None
    key = _autoseg_state_key(state_index)
    if group is None or key not in group:
        return None
    attrs = group[key].attrs
    signature = attrs.get("signature", None)
    if signature is None or not attrs.get("complete", False):
        return None
    tile_shape, halo = signature.get("tile_shape"), signature.get("halo")
    return (
        None if tile_shape is None else tuple(int(size) for size in tile_shape),
        None if halo is None else tuple(int(size) for size in halo),
    )


def get_decoder_predictions(
    predictor,
    decoder: torch.nn.Module,
    input_: np.ndarray,
    ndim: int,
    save_path: Optional[Union[str, os.PathLike]] = None,
    state_index: Optional[Union[int, Sequence[int]]] = None,
    *,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    z_block: Optional[int] = None,
    z_halo: Optional[int] = None,
    norm_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    data_signature: Optional[str] = None,
    with_embeddings: bool = False,
    decode_cached: bool = True,
    lazy_loading: bool = False,
    batch_size: Optional[int] = None,
    devices: Optional[Union[str, torch.device, Sequence[Union[str, torch.device]]]] = None,
    num_prefetch_workers: int = 4,
    num_write_workers: int = 2,
    verbose: bool = False,
    pbar_init: Optional[callable] = None,
    pbar_update: Optional[callable] = None,
):
    """Get the predictions of the segmentation decoder for an input.

    The function returns the predictions that are stored at `save_path`, if they are complete and belong to the
    input, the models and the tiling. Otherwise it runs the image encoder and the decoder and stores the
    predictions at `save_path`. The headless functions, `precompute_state` and the annotation tools use
    this function, so that they can share stored predictions.

    Args:
        predictor: The SAM2 image predictor for `ndim == 2`. The SAM2 model or the video predictor for `ndim == 3`.
        decoder: The segmentation decoder, see `micro_sam.v2.instance_segmentation.get_decoder`.
        input_: The image with shape (Y, X) or (Y, X, C), or the volume with shape (Z, Y, X) or (Z, Y, X, C).
        ndim: The number of spatial dimensions, 2 or 3.
        save_path: The Zarr path for the predictions. None keeps the predictions in memory.
        state_index: None selects the prediction for the full input. A slice index or a sequence of them selects
            one prediction per slice of a volume or a time series. The decoder then processes each slice on its
            own, with the preprocessing of the volume.
        tile_shape: The in-plane tile shape (y, x). None runs each plane in one piece.
            The entries must be multiples of 8, see `micro_sam.v2.util.check_tile_shape`.
        halo: The in-plane overlap of the tiles (y, x).
        z_block: The number of slices that the decoder processes together for a volume, see
            `micro_sam.v2.batched_inference.resolve_z_blocking`. With None, stored predictions with each
            Z block are valid, because the default depends on the free memory of the device.
        z_halo: The number of context slices on each side of a Z block.
        norm_bounds: The (lower, upper) percentile bounds for the normalization of a volume.
            By default the bounds of the embeddings at `save_path`, or else the bounds of the volume.
        data_signature: The signature of the input, see `micro_sam.util._compute_data_signature`.
            By default it is computed from the input.
        with_embeddings: Whether to also compute the image embeddings, in the same encoder pass.
            They are stored at `save_path`, or loaded from it.
        decode_cached: Whether to compute missing predictions that cannot come from the encoder pass of the
            embeddings. This is the case if the embeddings are loaded from `save_path`: the image encoder then
            has to run again for the predictions. If False, these predictions are not computed and
            returned as None. Only used with `with_embeddings`.
        lazy_loading: Whether the embeddings are read from the Zarr on access. Only used with `with_embeddings`.
        batch_size: The number of tiles or slices per encoder call. None selects it from the free VRAM.
        devices: The device or devices for the inference.
        num_prefetch_workers: The number of threads that read and preprocess the input.
        num_write_workers: The number of threads that write the results.
        verbose: Whether to show a progress bar.
        pbar_init: Callback to initialize an external progress bar.
        pbar_update: Callback to update an external progress bar.

    Returns:
        The predictions with shape (5, [Z,] Y, X): an on-disk array that is not loaded, or a numpy array
            without `save_path`. For a `state_index`, a dictionary from each slice index to its predictions
            with shape (5, Y, X). A prediction is None if it was not computed, see `decode_cached`.
        The image embeddings as `micro_sam.v2.util.ImageEmbeddings`, or None without `with_embeddings`.
    """
    from .v2.batched_inference import _volume_normalization_bounds, encode_and_decode, resolve_z_blocking
    from .v2.util import (
        DECODER_OUTPUT_CHANNELS, check_tile_shape, load_normalization_bounds, precompute_image_embeddings,
    )

    check_tile_shape(tile_shape)
    slice_wise = state_index is not None
    if slice_wise and ndim != 3:
        raise ValueError("Predictions per slice require a volume or a time series.")
    if slice_wise and (z_block is not None or z_halo is not None):
        raise ValueError("Predictions per slice have no Z block and no Z halo.")
    if not slice_wise:
        keys = [None]
    elif isinstance(state_index, Integral):
        keys = [int(state_index)]
    else:
        keys = [int(index) for index in state_index]

    sam_model = getattr(predictor, "model", predictor)
    if save_path is not None and data_signature is None:
        data_signature = util._compute_data_signature(input_)
    if ndim == 3 and norm_bounds is None:
        # The bounds of stored embeddings, if they belong to this input.
        norm_bounds = load_normalization_bounds(save_path, data_signature=data_signature)
        if norm_bounds is None:
            norm_bounds = _volume_normalization_bounds(input_)

    signature = decoder_prediction_signature(
        input_, sam_model, decoder, ndim, tile_shape=tile_shape, halo=halo, norm_bounds=norm_bounds,
        data_signature=data_signature if save_path is not None else "",
    )
    expected = dict(signature)
    uses_z_block = ndim == 3 and not slice_wise
    # A Z block from the caller is part of the expected signature. Otherwise the Z block is selected only
    # if the decoder has to run, because it depends on the free memory of the device.
    z_block_is_given = uses_z_block and z_block is not None
    if z_block_is_given:
        z_block, z_halo = resolve_z_blocking(sam_model, input_.shape[0], z_block, z_halo, devices)
        expected.update(z_block=z_block, z_halo=z_halo)
    else:
        del expected["z_block"], expected["z_halo"]

    def stored(key):
        return None if save_path is None else open_decoder_predictions(save_path, key, expected)

    def create(missing):
        shape = (DECODER_OUTPUT_CHANNELS, *input_.shape[(1 if slice_wise else 0):ndim])
        if save_path is None:
            return {key: np.zeros(shape, dtype="float32") for key in missing}
        return {
            key: create_decoder_predictions(save_path, shape, signature, tile_shape=tile_shape, state_index=key)
            for key in missing
        }

    def finish(created):
        if save_path is not None:
            for key in created:
                finish_decoder_predictions(save_path, key)

    predictions = {key: stored(key) for key in keys}
    missing = [key for key in keys if predictions[key] is None]
    if uses_z_block and missing:
        if not z_block_is_given:
            z_block, z_halo = resolve_z_blocking(sam_model, input_.shape[0], z_block, z_halo, devices)
        signature.update(z_block=z_block, z_halo=z_halo)

    inference_kwargs = dict(
        ndim=ndim, norm_bounds=norm_bounds if ndim == 3 else None, batch_size=batch_size, devices=devices,
        num_prefetch_workers=num_prefetch_workers, num_write_workers=num_write_workers, verbose=verbose,
        pbar_init=pbar_init, pbar_update=pbar_update,
    )

    def target(containers):
        return containers if slice_wise else containers[None]

    embeddings = None
    if with_embeddings:
        # The slice-wise pass can compute the embeddings only together with the predictions of all slices.
        single_pass = bool(missing) and (not slice_wise or sorted(missing) == list(range(input_.shape[0])))
        created = {}

        def create_in_store():
            created.update(create(missing))
            return target(created)

        embeddings = precompute_image_embeddings(
            predictor, input_, save_path=save_path, lazy_loading=lazy_loading,
            # The embedding function takes the tiling for all spatial axes. The encoder tiles only in-plane.
            tile_shape=tile_shape if tile_shape is None or ndim == 2 else (input_.shape[0], *tile_shape),
            halo=halo if halo is None or ndim == 2 else (0, *halo),
            decoder=decoder if single_pass else None, prediction=create_in_store if single_pass else None,
            z_block=z_block if single_pass else None, z_halo=z_halo if single_pass else None,
            slice_wise=slice_wise and single_pass, decode_cached=decode_cached, **inference_kwargs,
        )
        finish(created)
        predictions.update(created)
        # Stale embeddings are removed with the full Zarr, which also removes the predictions in it.
        if save_path is not None:
            predictions = {key: stored(key) for key in keys}
        missing = [key for key in keys if predictions[key] is None]
        if not decode_cached:
            missing = []

    if missing:
        created = create(missing)
        encode_and_decode(
            predictor, decoder, input_, tile_shape=tile_shape, halo=halo, z_block=z_block, z_halo=z_halo,
            prediction=target(created), slice_wise=slice_wise, **inference_kwargs,
        )
        finish(created)
        predictions.update(created if save_path is None else {key: stored(key) for key in missing})

    return (predictions if slice_wise else predictions[None]), embeddings


@contextmanager
def temporary_intermediates(save_path: Union[str, os.PathLike]):
    """Provide a Zarr group for the intermediate results of the block-wise post-processing.

    The group is removed when the context ends. Groups that an interrupted run left behind are removed first,
    so only one post-processing run can use a Zarr at a time.

    Args:
        save_path: The Zarr path, usually the path that holds the decoder predictions.

    Yields:
        The group, see `micro_sam.v2.postprocessing.create_intermediates`.
    """
    root = util._open_embeddings(save_path, mode="a").require_group(TEMPORARY_GROUP)
    for name in list(root.keys()):
        del root[name]
    name = uuid4().hex
    try:
        yield root.create_group(name)
    finally:
        if name in root:
            del root[name]


def _has_autoseg_state(save_path, mode, state_count=1):
    """Check cache completeness from Zarr metadata without loading state arrays or bitstreams."""
    if save_path is None or not os.path.exists(save_path):
        return False
    # Any failure to read the metadata (unreadable / partial zarr, backend error) means we cannot
    # confirm a usable cache, so we treat it as absent rather than propagate into the GUI gating.
    try:
        embeddings = util._open_embeddings(save_path, mode="r")
        group = _get_autoseg_state_group(embeddings, mode)
        if group is None:
            return False
        return int(group.attrs.get("state_count", len(group))) >= state_count
    except Exception:
        return False


def _cache_amg_state_v2(
    model: torch.nn.Module,
    raw: np.ndarray,
    image_embeddings: Optional[dict],
    save_path: Optional[Union[str, os.PathLike]],
    model_type: Optional[str] = None,
    i: Optional[int] = None,
    state_index: Optional[int] = None,
    is_tiled: Optional[bool] = None,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    points_per_side: int = 32,
    pred_iou_thresh: float = 0.8,
    stability_score_thresh: float = 0.9,
    verbose: bool = True,
    pbar_init: Optional[callable] = None,
    pbar_update: Optional[callable] = None,
    **kwargs,
):
    """Compute and cache, or load, the SAM2 grid-based (AMG) automatic-segmentation state.

    The SAM2 counterpart of `cache_amg_state`. The state (the predicted masks) is stored in the
    embedding Zarr under 'autoseg_state/amg'. A cached state is reused only if it was
    computed with the same AMG parameters; otherwise it is recomputed and overwritten. Pass
    'save_path=None' to compute in memory without caching.

    Args:
        model: The SAM2 model, loaded via `micro_sam.v2.util.get_sam2_model`.
        raw: The image data.
        image_embeddings: The (optionally precomputed) image embeddings. When None the segmenter
            computes them from `raw`.
        save_path: The embedding save path used to store the state, or None to skip caching.
        model_type: The SAM2 model type, e.g. 'hvit_t'. Recorded in the cached state.
        i: The slice index passed to the segmenter's `initialize` (for reusing volume embeddings).
        state_index: The index used for the on-disk state (defaults to `i`). Set this to identify a
            slice on disk when `i`/`image_embeddings` do not (e.g. a prebuilt single-slice embedding).
        is_tiled: Whether to use the tiled segmenter. By default inferred from the embeddings.
        tile_shape: The tile shape for the tiled segmenter.
        halo: The tile overlap for the tiled segmenter.
        points_per_side: The number of grid points sampled per image side.
        pred_iou_thresh: The predicted-IoU filter threshold.
        stability_score_thresh: The stability-score filter threshold.
        verbose: Whether to run verbose.
        pbar_init: Callback to initialize an external progress bar.
        pbar_update: Callback to update an external progress bar.
        kwargs: Additional keyword arguments for the AMG segmenter.

    Returns:
        The AMG segmenter with the (cached or freshly computed) state set.
    """
    from .v2.instance_segmentation import get_amg_segmenter

    if is_tiled is None:
        is_tiled = image_embeddings is not None and image_embeddings.get("input_size") is None

    segmenter = get_amg_segmenter(
        model, is_tiled=is_tiled, model_type=model_type, points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh, stability_score_thresh=stability_score_thresh, **kwargs,
    )

    key_index = i if state_index is None else state_index
    key, signature = None, None
    if save_path is not None:
        key = _autoseg_state_key(key_index)
        signature = _embedding_signature(save_path)
        state = _load_amg_state_v2(save_path, key)
        if state is not None:
            matches = state.get("params") == segmenter._amg_params
            matches = matches and _signature_matches(state.get("embedding_signature"), signature)
            if matches:
                if verbose:
                    print("Load the AMG state from", save_path, ":", key)
                segmenter.set_state(state)
                return segmenter

    if verbose:
        print("Precomputing the state for automatic mask generation.")

    init_kwargs = {"tile_shape": tile_shape, "halo": halo} if is_tiled else {}
    segmenter.initialize(
        raw, image_embeddings=image_embeddings, i=i, verbose=verbose,
        pbar_init=pbar_init, pbar_update=pbar_update, **init_kwargs,
    )
    if key is not None:
        _save_amg_state_v2(segmenter, save_path, key, embedding_signature=signature)
    return segmenter


def _cache_amg_slice(segmenter, save_path, i, init_fn, embedding_signature=None):
    """Load slice `i`'s AMG state from `save_path` if present and matching, else init and save.

    Used by `micro_sam.v2.instance_segmentation.amg_3d_segmentation` to cache the per-slice
    grid-prediction state of a volume. `init_fn(i)` runs the (expensive) `initialize` for the slice.
    """
    key = _autoseg_state_key(i)
    state = _load_amg_state_v2(save_path, key)
    if state is not None:
        matches = state.get("params") == segmenter._amg_params
        matches = matches and _signature_matches(state.get("embedding_signature"), embedding_signature)
        if matches:
            segmenter.set_state(state)
            return
    init_fn(i)
    _save_amg_state_v2(segmenter, save_path, key, embedding_signature=embedding_signature)


def _cache_amg_volume_state(
    model: torch.nn.Module,
    get_slice: callable,
    n_slices: int,
    image_embeddings: Optional[dict],
    save_path: Union[str, os.PathLike],
    model_type: Optional[str] = None,
    is_tiled: Optional[bool] = None,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    verbose: bool = True,
    pbar_init: Optional[callable] = None,
    pbar_update: Optional[callable] = None,
    **amg_kwargs,
):
    """Cache the per-slice AMG grid-prediction state for a whole volume with one shared segmenter.

    Builds the AMG segmenter and reads the embedding signature once, then caches each slice via
    `_cache_amg_slice`, reusing the shared 3d embeddings. This avoids rebuilding the segmenter and
    re-reading the signature on every slice, which a loop over `_cache_amg_state_v2` would do.

    Args:
        model: The SAM2 model.
        get_slice: Callable mapping a slice index to the 2d image for that slice. The image is only
            used if `image_embeddings` is None; with embeddings the slice is taken from them.
        n_slices: The number of slices in the volume.
        image_embeddings: The precomputed 3d (video-style) embeddings for the volume.
        save_path: The embedding save path used to store the per-slice state.
        model_type: The SAM2 model type, recorded in the cached state.
        is_tiled: Whether to use the tiled segmenter. By default inferred from the embeddings.
        tile_shape: The tile shape for the tiled segmenter.
        halo: The tile overlap for the tiled segmenter.
        verbose: Whether to report progress. By default, set to 'True'.
        pbar_init: Callback to initialize an external progress bar.
        pbar_update: Callback to update an external progress bar.
        amg_kwargs: Additional keyword arguments for the AMG segmenter.

    Returns:
        The AMG segmenter, with the last slice's state set.
    """
    from .v2.instance_segmentation import get_amg_segmenter

    if is_tiled is None:
        is_tiled = image_embeddings is not None and image_embeddings.get("input_size") is None

    segmenter = get_amg_segmenter(model, is_tiled=is_tiled, model_type=model_type, **amg_kwargs)
    signature = _embedding_signature(save_path)
    init_kwargs = {"tile_shape": tile_shape, "halo": halo} if is_tiled else {}

    def init_slice(i):
        segmenter.initialize(get_slice(i), image_embeddings=image_embeddings, i=i, verbose=False, **init_kwargs)

    _, pbar_init, pbar_update, pbar_close = util.handle_pbar(verbose, pbar_init, pbar_update)
    pbar_init(n_slices, "Precompute automatic segmentation state")
    for i in range(n_slices):
        _cache_amg_slice(segmenter, save_path, i, init_slice, embedding_signature=signature)
        pbar_update(1)
    pbar_close()
    return segmenter


def _resolve_decoder(predictor, checkpoint_path, device):
    """Return the segmentation decoder for the SAM2 model if one is available, else None (fall back to AMG).

    Uses `micro_sam.v2.instance_segmentation.get_decoder`: a decoder from a custom `checkpoint_path`
    (a joint checkpoint, or a model file with its '<name>_decoder' file next to it), or the registered
    decoder of a finetuned model (e.g. 'hvit_t_cells'). The decoder has no image encoder.
    Thus the function does not download or build the base backbone. Any failure (e.g. an
    interactive-only checkpoint without a decoder) returns None.
    """
    from .v2.util import FINETUNED_MODELS, has_registered_decoder
    from .v2.instance_segmentation import get_decoder

    # The 2d predictor holds the SAM2 model in '.model'. The 3d predictor is the SAM2 model.
    sam2_model = getattr(predictor, "model", predictor)
    # A custom checkpoint can hold a backbone that differs from the model type.
    model_type = sam2_model.model_type
    if checkpoint_path is None and not (model_type in FINETUNED_MODELS and has_registered_decoder(model_type)):
        return None
    try:
        return get_decoder(model_type, checkpoint=checkpoint_path, device=util.get_device(device))
    except Exception as e:
        print(f"Could not load a segmentation decoder for '{model_type}': {e}")
        return None


def _cache_amg_state_for_file(predictor, model_type, image_data, embeddings, save_path, ndim, verbose):
    """Cache the state of the grid-based mask generation (AMG) for one file."""
    model = getattr(predictor, "model", predictor)
    if ndim == 2:
        _cache_amg_state_v2(model, image_data, embeddings, save_path, model_type=model_type, verbose=verbose)
    else:  # Cache the state per slice, with the 3d embeddings and one segmenter.
        _cache_amg_volume_state(
            model, lambda i: image_data[i], image_data.shape[0], embeddings, save_path,
            model_type=model_type, verbose=verbose,
        )


def precompute_state(
    input_path: Union[os.PathLike, str],
    output_path: Union[os.PathLike, str],
    pattern: Optional[str] = None,
    model_type: Optional[str] = None,
    checkpoint_path: Optional[Union[os.PathLike, str]] = None,
    key: Optional[str] = None,
    ndim: Optional[int] = None,
    precompute_autoseg_state: bool = False,
    prefer_decoder: bool = True,
    batch_size: Optional[int] = None,
    devices: Optional[Union[str, Sequence[str]]] = None,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    z_block: Optional[int] = None,
    z_halo: Optional[int] = None,
    slice_wise: bool = False,
) -> None:
    """Precompute and cache the image embeddings (and, optionally, the automatic-segmentation state).

    The embeddings are saved in the same zarr format the annotators use, so the output can be loaded
    directly by the `micro_sam.annotator` CLI and the napari GUI by passing the same path as the
    embedding path (with a matching model and image).

    Args:
        input_path: The input image file(s). Can either be a single image file (e.g. tif or png),
            a container file (e.g. hdf5 or zarr) or a folder with image files.
            In case of a container file the argument `key` must be given. In case of a folder
            the `pattern` argument must be given to subselect files.
        output_path: The output path where the embeddings will be saved. For a single input this is the path
            to the embeddings zarr; for a folder of inputs this is the directory the embeddings are saved in.
        pattern: Glob pattern to select files in a folder. The embeddings will be computed
            for each of these files. To select all files in a folder pass "*".
        model_type: The model to use. Supports SAM1 ('vit_*'), SAM2 ('hvit_*') and VFM (DINO / UNI)
            encoders. By default the default model of the annotators (`hvit_t_cells`) is used.
        checkpoint_path: Path to a checkpoint for a custom model.
        key: The key to the input file. This is needed for container files (e.g. hdf5 or zarr)
            or to load several images as 3d volume. Provide a glob pattern, e.g. "*.tif", for this case.
        ndim: The dimensionality of the data. By default, computed from the input data. Like the annotators,
            the function reads a trailing axis of size 3 as the RGB channels of a 2D image.
        precompute_autoseg_state: Whether to also precompute the automatic-segmentation state in the
            embeddings (a longer start-up in exchange for a faster first automatic segmentation).
            Supported for SAM2 ('hvit_*') models.
        prefer_decoder: Whether to use the decoder-based state (AIS) when the SAM2 model has a decoder,
            instead of grid-based mask generation (AMG).
        batch_size: The number of tiles / slices per model call. By default it is selected per device
            from the free VRAM (SAM2; SAM1 uses a single tile / slice). Ignored by the families
            without batching (VFM encoders).
        devices: The device or devices to compute the embeddings and the decoder-based (AIS)
            automatic-segmentation state on. By default all visible CUDA devices are used. Only
            supported for SAM2 ('hvit_*') models.
        tile_shape: The in-plane tile shape. By default, the function uses the tiling of cached
            embeddings. Without them, it tiles an image that is larger than the in-plane size cutoff
            with the default tile shape. The annotation tools and the automatic segmentation use the
            same tiling, so they can reuse these embeddings. Pass all zeros to compute the embeddings
            without tiles.
        halo: The in-plane tile overlap. By default, the overlap of cached embeddings, or the default
            overlap for tiled embeddings.
        z_block: The number of slices that the segmentation decoder processes together for a volume, see
            `micro_sam.v2.batched_inference.resolve_z_blocking`. Only used for the decoder-based state.
        z_halo: The number of context slices on each side of a Z block.
        slice_wise: Whether the decoder-based state of a 3D input holds one prediction per slice.
            Use it for a time series. The tracking tool reads these predictions.
    """
    from .v2.util import DEFAULT_MODEL, resolve_default_tiling

    model_type = model_type or DEFAULT_MODEL
    is_sam2 = model_type.startswith("hvit")
    if precompute_autoseg_state and not is_sam2:
        raise ValueError(
            "Precomputing the automatic-segmentation state via 'precompute_state' is only supported for "
            "SAM2 ('hvit_*') models. For SAM1 use the annotator command with "
            "'--precompute_autoseg_state'."
        )

    # Dispatch to the embedding function for the model family (SAM1 / SAM2 / VFM). All share the same
    # interface, so the per-family predictor from '_get_sam_model' feeds directly into it.
    compute_embeddings = util.get_embedding_function(model_type)

    # Only SAM2 supports multi-device inference and only SAM1 / SAM2 support batching, so forward
    # these settings just to the families whose embedding function accepts them.
    supported = inspect.signature(compute_embeddings).parameters
    compute_kwargs = {
        name: value for name, value in (("batch_size", batch_size), ("devices", devices))
        if name in supported
    }

    # Load the segmentation decoder (AIS) once.
    # If no decoder is available, the function caches the state for AMG.
    decoder, decoder_resolved = None, False

    # Determine the input files and matching output embedding paths.
    single = pattern is None
    if single:
        input_files, output_paths = [input_path], [output_path]
    else:
        input_files = sorted(glob(os.path.join(input_path, pattern)))
        if len(input_files) == 0:
            raise ValueError(f"Could not find any files matching the pattern '{pattern}' in '{input_path}'.")
        os.makedirs(output_path, exist_ok=True)
        output_paths = [os.path.join(output_path, os.path.basename(f)) for f in input_files]

    predictor, current_ndim = None, None
    for input_file, out_path in util._progress_bar(
        zip(input_files, output_paths), total=len(input_files), desc="Precompute embeddings", disable=single
    ):
        image_data = input_file if isinstance(input_file, np.ndarray) else util.load_image_data(input_file, key)
        # Use the image rule of the annotators, so that a trailing RGB axis does not become the z axis.
        image_data, file_ndim, _ = util.prepare_annotation_image(image_data, ndim=ndim)

        # Build the predictor for the data dimensionality (for SAM2 a 2d image vs. 3d video predictor).
        # We reuse the annotator's model loader so the embeddings match what the GUI / CLI expect.
        if predictor is None or file_ndim != current_ndim:
            predictor, _ = util._get_sam_model(
                model_type=model_type, ndim=file_ndim, device=None,
                checkpoint_path=checkpoint_path, decoder_path=None, use_cli=True,
            )
            current_ndim = file_ndim

        if precompute_autoseg_state and prefer_decoder and not decoder_resolved:
            decoder = _resolve_decoder(predictor, checkpoint_path, device=None)
            decoder_resolved = True

        save_path = str(Path(out_path).with_suffix(".zarr"))
        # Use the tiling of the annotation tools, so that they can reuse these embeddings.
        spatial_shape = image_data.shape[:file_ndim]
        file_tile_shape, file_halo = resolve_default_tiling(spatial_shape, tile_shape, halo, save_path)

        if decoder is not None:
            # The embeddings and the decoder predictions come from one encoder pass.
            _, embeddings = get_decoder_predictions(
                predictor, decoder, image_data, file_ndim, save_path,
                state_index=range(image_data.shape[0]) if slice_wise and file_ndim == 3 else None,
                tile_shape=file_tile_shape, halo=file_halo, z_block=z_block, z_halo=z_halo,
                with_embeddings=True, lazy_loading=True, verbose=single, **compute_kwargs,
            )
            embeddings.close()
            continue

        if is_sam2 and file_ndim == 3 and file_tile_shape is not None:
            # The SAM2 embedding API takes all spatial axes; the encoder only tiles in-plane.
            file_tile_shape, file_halo = (spatial_shape[0], *file_tile_shape), (0, *file_halo)
        embeddings = compute_embeddings(
            predictor=predictor, input_=image_data, save_path=save_path, ndim=file_ndim, verbose=single,
            tile_shape=file_tile_shape, halo=file_halo, **compute_kwargs,
        )

        if precompute_autoseg_state:
            _cache_amg_state_for_file(
                predictor, model_type, image_data, embeddings, save_path, file_ndim, verbose=single,
            )
