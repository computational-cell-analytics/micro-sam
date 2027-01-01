"""Automatic instance segmentation backends for the SAM2 model.

This module holds all the backend engines for automatic segmentation with SAM2, mirroring the
micro-sam v1 `instance_segmentation` module (which holds AMG / AIS / APG). Two engines are provided:

- AMG (`AutomaticMaskGenerationSegmenter`, `TiledAutomaticMaskGenerationSegmenter`): grid-based
  automatic mask generation, no decoder required. The expensive grid prediction happens in
  `initialize`, the cheap conversion to an instance segmentation in `generate`. Supported for 2d
  images and, via `amg_3d_segmentation`, for 3d volumes (run slice-by-slice and stitched
  across z with `micro_sam.v1.multi_dimensional_segmentation.merge_instance_segmentation_3d`).

- AIS (`InstanceSegmentationWithDecoder`): decoder-based instance segmentation with the Hiera-U segmentation
  decoder (see `micro_sam.v2.models.segmentation_decoder.SegmentationDecoder`). The decoder runs on the
  features of the SAM2 image encoder, in the same pass as the encoder. It predicts a foreground probability
  map, three directed distance channels and the object boundaries, which `generate` converts into an
  instance segmentation via `micro_sam.v2.postprocessing` ('sparse' -> flow following for LM data,
  'dense' -> multicut for EM data).

Both engines share the `initialize` / `generate` / `get_state` / `set_state` interface of
`micro_sam.util.AutoSegBase`, support in-plane (xy) tiling with a halo, and are selected via
`get_instance_segmentation_generator`.
"""

import os
import shutil
import inspect
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

import torch

from bioimage_cpp.utils import Blocking

from micro_sam.v1.inference import _merge_segmentations
from micro_sam.v1.multi_dimensional_segmentation import merge_instance_segmentation_3d
from micro_sam.v2.models.segmentation_decoder import SegmentationDecoder, read_decoder_entries
from micro_sam.v2.postprocessing import (
    check_postprocessing_mode, create_intermediates, flow_instance_segmentation, multicut_segmentation,
)
from micro_sam.util import (
    TEMPORARY_DATA_SIGNATURE, AutoSegBase, apply_mask, get_blocks_in_mask, load_checkpoint,
    make_temp_embedding_path,
    mask_data_to_segmentation,
)
from micro_sam.v2.batched_inference import padded_tile
from micro_sam.v2.transforms.resize import TileSize
from micro_sam.v2.util import (
    get_sam2_image_predictor, precompute_image_embeddings, set_precomputed, tile_size, _load_list_datasets,
    DEFAULT_BASE_MODEL, Devices,
)

DEFAULT_SEGMENTATION_MODE_WITH_DECODER = "ais"

# Sentinel: pin the decoder to its model device unless the front end passes an explicit device intent.
USE_MODEL_DEVICE = object()


def _set_image_predictor_from_backbone(predictor, fpn_list, pos_enc_list, features, original_size, i):
    """Set a SAM2 image predictor's ``_features`` for slice ``i`` from stored backbone outputs.

    ``fpn_list`` and ``features`` are indexed by the slice, ``level[i] -> (1, C, H, W)``; ``features``
    is the last FPN level, which is not stored twice. ``pos_enc_list`` is stored once for the whole
    volume and is always read at index 0. This reconstructs the image predictor's features exactly as
    ``SAM2ImagePredictor.set_image`` does (``_prepare_backbone_features`` + reshape) but without
    re-running the (expensive) image encoder.
    """
    from micro_sam.v2.util import _backbone_fpn

    model = predictor.model
    device = next(model.parameters()).device

    def _slice(level, index):
        t = torch.as_tensor(np.asarray(level[index]), device=device).float()
        return t if t.ndim == 4 else t.unsqueeze(0)  # ensure (B, C, H, W)

    backbone_out = {
        "backbone_fpn": _backbone_fpn([_slice(level, i) for level in fpn_list], _slice(features, i)),
        "vision_pos_enc": [_slice(level, 0) for level in pos_enc_list],
    }
    _, vision_feats, _, _ = model._prepare_backbone_features(backbone_out)
    if model.directly_add_no_mem_embed:
        vision_feats[-1] = vision_feats[-1] + model.no_mem_embed

    feats = [
        feat.permute(1, 2, 0).view(1, -1, *feat_size)
        for feat, feat_size in zip(vision_feats[::-1], predictor._bb_feat_sizes[::-1])
    ][::-1]
    predictor._features = {"image_embed": feats[-1], "high_res_feats": feats[:-1]}
    predictor._orig_hw = [tuple(int(s) for s in np.array(original_size).reshape(-1)[:2])]
    predictor._is_image_set = True


def _set_image_predictor_from_3d_embeddings(predictor, image_embeddings, i):
    """Set a SAM2 image predictor's features for slice ``i`` from precomputed 3d (video-style) embeddings.

    The 3d embeddings produced for the volume (the same ones used for interactive 3d and the decoder)
    store the per-slice backbone FPN outputs (``fpn``) and positional encodings (``pos_enc``), so the
    per-slice AMG reuses them instead of re-encoding each slice.
    """
    _set_image_predictor_from_backbone(
        predictor, image_embeddings["fpn"], image_embeddings["pos_enc"], image_embeddings["features"],
        image_embeddings["original_size"], i,
    )


class _LazyRLEMask(dict):
    """A mask dict whose 'segmentation' is stored as an (uncompressed) RLE and decoded on access.

    The SAM2 mask generator can emit hundreds-thousands of masks; holding them all as full-resolution
    binary arrays is what makes AMG run out of memory (it gets OS-killed even for 2d). Storing them as
    compact RLE and decoding to a binary mask only when 'segmentation' is read (e.g. inside
    `mask_data_to_segmentation`'s loop) keeps the peak at a single full-resolution mask at a time.
    All other fields (area, bbox, ...) are plain dict entries and are read without decoding.
    The optional entry 'crop' holds the slices that crop the decoded mask.
    """

    def __getitem__(self, key):
        value = super().__getitem__(key)
        if key != "segmentation":
            return value
        if isinstance(value, dict):
            from sam2.utils.amg import rle_to_mask
            value = rle_to_mask(value)
        return value[self["crop"]] if "crop" in self else value


def _crop_masks(masks: List[Dict[str, Any]], crop: Tuple[slice, slice]) -> List[Dict[str, Any]]:
    """Crop the masks of a padded tile to the image, so that their area does not count the padding."""
    cropped = []
    for mask in masks:
        mask = _LazyRLEMask(mask, crop=crop)
        mask["area"] = int(np.count_nonzero(mask["segmentation"]))
        if mask["area"] > 0:
            cropped.append(mask)
    return cropped


class AutomaticMaskGenerationSegmenter(AutoSegBase):
    """Generates an instance segmentation for the SAM2 model using grid-based prompting (AMG).

    Wraps the native `sam2.automatic_mask_generator.SAM2AutomaticMaskGenerator` and exposes the
    same `initialize` / `generate` interface as the micro-sam v1 `AutomaticMaskGenerator`, so it
    can be used both for single 2d images and, via `amg_3d_segmentation`, for 3d volumes.

    The parameters that control the (expensive) mask prediction, e.g. `points_per_side` and the
    quality thresholds, are passed to the constructor. The (cheap) conversion of the predicted
    masks into an instance segmentation is controlled via `generate`.

    The image embeddings are computed and cached via `micro_sam.v2.util.precompute_image_embeddings`
    (or taken from precomputed embeddings passed to `initialize`, e.g. by the GUI) and set on the
    predictor with `set_precomputed`, so the grid prediction reuses them instead of recomputing.

    Use this class as follows:
    ```python
    segmenter = AutomaticMaskGenerationSegmenter(model)
    segmenter.initialize(image)  # Run the grid prediction, this is the expensive computation.
    masks = segmenter.generate(min_object_size=50)  # Convert to an instance segmentation, fast.
    ```

    Args:
        model: The SAM2 model, loaded via `micro_sam.v2.util.get_sam2_model`.
        model_type: The SAM2 model type, e.g. 'hvit_t'. Used to tag cached embeddings; only needed
            when caching embeddings via `save_path`.
        points_per_side: The number of points sampled along one side of the image. By default '32'.
        points_per_batch: The number of points run simultaneously by the model. By default '64'.
        pred_iou_thresh: Filter threshold in [0, 1] using the model's predicted mask quality.
            By default '0.8'.
        stability_score_thresh: Filter threshold in [0, 1] using the stability of the mask under
            changes to the binarization cutoff. By default '0.9'. This is lower than SAM2's native
            default of '0.95' because the embeddings here come from micro-sam's percentile-normalized
            inputs, under which masks score marginally lower in stability.
        kwargs: Additional keyword arguments forwarded to `SAM2AutomaticMaskGenerator`.
    """

    # The foreground mask from `initialize`, see there.
    _mask = None

    def __init__(
        self,
        model: torch.nn.Module,
        model_type: Optional[str] = None,
        points_per_side: Optional[int] = 32,
        points_per_batch: int = 32,
        pred_iou_thresh: float = 0.8,
        stability_score_thresh: float = 0.9,
        **kwargs,
    ) -> None:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

        # RLE masks, decoded one at a time by '_LazyRLEMask': holding every mask at full resolution
        # runs a large image out of memory.
        self._mask_generator = SAM2AutomaticMaskGenerator(
            model=model,
            points_per_side=points_per_side,
            points_per_batch=points_per_batch,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
            output_mode="uncompressed_rle",
            **kwargs,
        )
        # Use the shared resize-longest transform for AMG.
        from micro_sam.v2.util import configure_image_predictor
        configure_image_predictor(self._mask_generator.predictor)
        # The embedding signature is keyed on these, which an image predictor does not carry itself.
        predictor = self._mask_generator.predictor
        predictor.model_type = model_type or getattr(model, "model_type", None) or "hvit"
        predictor.model_name = model_type or getattr(model, "model_name", None) or predictor.model_type
        # Baked into the masks by 'initialize', so a reused state can be validated against them.
        self._amg_params = {
            "points_per_side": points_per_side,
            "pred_iou_thresh": pred_iou_thresh,
            "stability_score_thresh": stability_score_thresh,
            "model_type": predictor.model_type,
        }
        self._masks = None
        self._original_size = None
        self._mask = None
        self._is_initialized = False

    def _generate_masks_for_shape(self, shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        """Run the grid-based mask prediction reusing the embeddings already set on the predictor.

        The embeddings are expected to be set on `self._mask_generator.predictor` (via
        `precompute_image_embeddings` or `set_precomputed`). We temporarily neutralize the
        predictor's `set_image`, which the native mask generator calls once per crop, so that it
        reuses the precomputed embeddings instead of recomputing them. This is only valid for the
        single-crop case (`crop_n_layers=0`, the default). `shape` is the (Y, X) size the mask
        generator should assume (the full image, or a single tile).
        """
        predictor = self._mask_generator.predictor
        dummy = np.zeros((*shape, 3), dtype="uint8")
        original_set_image = predictor.set_image
        predictor.set_image = lambda *args, **kwargs: None
        try:
            masks = self._mask_generator.generate(dummy)
        finally:
            predictor.set_image = original_set_image
        # Decoded only when read, so not every mask is held at full resolution.
        return [_LazyRLEMask(mask) for mask in masks]

    @torch.no_grad()
    def initialize(
        self,
        image: np.ndarray,
        image_embeddings: Optional[dict] = None,
        i: Optional[int] = None,
        save_path: Optional[str] = None,
        verbose: bool = False,
        pbar_init: Optional[callable] = None,
        pbar_update: Optional[callable] = None,
        mask: Optional[np.ndarray] = None,
        **kwargs,
    ) -> None:
        """Run the grid-based mask prediction and store the resulting masks.

        The image embeddings are computed (and cached if `save_path` is given) via
        `micro_sam.v2.util.precompute_image_embeddings`, or taken from `image_embeddings` if
        provided (e.g. by the GUI), and set on the predictor with `set_precomputed`. The grid
        prediction then reuses these embeddings instead of recomputing them.

        Args:
            image: The input image, grayscale (Y, X) or RGB (Y, X, 3). When `image_embeddings` is
                given the image content is not used (only the precomputed embeddings are).
            image_embeddings: Optional precomputed image embeddings. See `precompute_image_embeddings`.
            i: Index for the image data. Only relevant for externally precomputed embeddings; for
                a single 2d image (the per-slice case) it must be None.
            save_path: Optional path to cache the computed embeddings in a zarr container.
            verbose: Verbosity flag. By default 'False'.
            pbar_init: Callback to initialize an external progress bar.
            pbar_update: Callback to update an external progress bar.
            mask: An optional boolean foreground mask with the shape (Y, X). The segmentation is zero outside
                of the mask. Nothing is computed if the mask is empty.
            kwargs: Additional arguments, ignored. Kept for interface compatibility.
        """
        predictor = self._mask_generator.predictor
        self._mask = mask
        if mask is not None and not mask.any():
            self._original_size = tuple(int(s) for s in mask.shape)
            self._masks = []
            self._is_initialized = True
            return

        if image_embeddings is None:
            # Computes (or loads from save_path) the embeddings and sets them on the predictor.
            precompute_image_embeddings(
                predictor, image, save_path=save_path, ndim=2, verbose=verbose,
                pbar_init=pbar_init, pbar_update=pbar_update,
            )
        elif "fpn" in image_embeddings and i is not None:
            # Reconstruct slice 'i' from the 3d embeddings, without re-running the encoder.
            _set_image_predictor_from_3d_embeddings(predictor, image_embeddings, i)
        else:
            set_precomputed(predictor, image_embeddings, i=i)

        self._original_size = tuple(int(s) for s in predictor._orig_hw[0])
        self._masks = self._generate_masks_for_shape(self._original_size)
        self._is_initialized = True

    def generate(
        self,
        min_object_size: int = 0,
        max_object_size: Optional[int] = None,
        with_background: bool = True,
        output_mode: str = "instance_segmentation",
    ) -> Union[List[Dict[str, Any]], np.ndarray]:
        """Convert the predicted masks into an instance segmentation.

        Args:
            min_object_size: The minimal size of an object in pixels. By default '0'.
            max_object_size: The maximal size of an object in pixels. By default 'None'.
            with_background: Whether to remove the largest object, which often covers the
                background for AMG. By default 'True'.
            output_mode: The form masks are returned in. Either 'instance_segmentation' to return
                a single label array, or 'binary_mask' to return the list of mask dictionaries.
                By default 'instance_segmentation'.

        Returns:
            The instance segmentation as a uint32 array, or the list of mask dictionaries.
            The instance segmentation is zero outside of the mask from `initialize`.
        """
        if not self._is_initialized:
            raise RuntimeError(
                "AutomaticMaskGenerationSegmenter has not been initialized. Call initialize first."
            )
        if output_mode != "instance_segmentation":
            if self._mask is not None:
                raise ValueError("A mask is only supported for output_mode='instance_segmentation'.")
            return self._masks
        if len(self._masks) == 0:  # No masks were found.
            return np.zeros(self._original_size, dtype="uint32")
        # Smaller masks paint over larger ones, as in micro-sam v1 AMG. With exclusive merging, the mask that
        # covers the whole image, which AMG always predicts, claims every pixel before the objects in it.
        segmentation = mask_data_to_segmentation(
            masks=self._masks,
            shape=self._original_size,
            min_object_size=min_object_size,
            max_object_size=max_object_size,
            with_background=with_background,
            merge_exclusively=False,
        )
        return apply_mask(segmentation, self._mask)

    def get_state(self) -> Dict[str, Any]:
        """Return the cached mask-generation state so it can be serialized and later restored.

        The state holds the predicted masks (as compact RLE dicts), the image size, the
        parameters the masks were generated with (used to validate a reused state) and the
        mask from `initialize`. Restore it with `set_state` to skip the expensive grid prediction
        in `initialize`.
        """
        if not self._is_initialized:
            raise RuntimeError("Cannot get the state before you initialize the segmenter.")
        return {
            "masks": [dict(mask) for mask in self._masks],
            "original_size": self._original_size,
            "params": dict(self._amg_params),
            "mask": self._mask,
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        """Restore the state produced by `get_state`, marking the segmenter initialized.

        The masks are re-wrapped in `_LazyRLEMask` so `generate` decodes them lazily as before.
        """
        self._masks = [_LazyRLEMask(mask) for mask in state["masks"]]
        self._original_size = tuple(int(s) for s in state["original_size"])
        self._mask = state.get("mask")
        self._is_initialized = True

    def clear_state(self) -> None:
        """Clear the cached masks."""
        self._masks = None
        self._original_size = None
        self._mask = None
        self._is_initialized = False


class TiledAutomaticMaskGenerationSegmenter(AutomaticMaskGenerationSegmenter):
    """Generates a tiled instance segmentation for the SAM2 model using grid-based prompting (AMG).

    Implements the same functionality as `AutomaticMaskGenerationSegmenter`, but the image is split
    into tiles with a halo, AMG is run on each tile, and the per-tile instance segmentations are
    stitched back into a single segmentation. This is the tiled backend used for large images (and
    by the GUI). The `initialize` / `generate` interface matches the micro-sam v1
    `TiledAutomaticMaskGenerator`.

    Args:
        model: The SAM2 model, loaded via `micro_sam.v2.util.get_sam2_model`.
        kwargs: Additional keyword arguments for `AutomaticMaskGenerationSegmenter`.
    """

    @torch.no_grad()
    def initialize(
        self,
        image: np.ndarray,
        tile_shape: Optional[Tuple[int, int]] = None,
        halo: Optional[Tuple[int, int]] = None,
        image_embeddings: Optional[dict] = None,
        i: Optional[int] = None,
        save_path: Optional[str] = None,
        verbose: bool = False,
        pbar_init: Optional[callable] = None,
        pbar_update: Optional[callable] = None,
        mask: Optional[np.ndarray] = None,
        **kwargs,
    ) -> None:
        """Run the grid-based mask prediction tile-by-tile and store the per-tile masks.

        The tiled image embeddings are computed (and cached if `save_path` is given) via
        `precompute_image_embeddings`, or taken from `image_embeddings` if provided (e.g. by the
        GUI). The per-tile embeddings are then set on the predictor with `set_precomputed` and the
        grid prediction reuses them. When embeddings are provided the tiling is taken from them.

        Args:
            image: The input image, grayscale (Y, X) or RGB (Y, X, 3). Content unused when
                `image_embeddings` is given.
            tile_shape: The tile shape for the tiled prediction, (y, x). Taken from the embeddings
                when `image_embeddings` is given.
            halo: The overlap between the tiles, (y, x). Taken from the embeddings when given.
            image_embeddings: Optional precomputed tiled image embeddings.
            i: Index of the slice to segment if `image` has three spatial dimensions.
            save_path: Optional path to cache the computed embeddings in a zarr container.
            verbose: Verbosity flag. By default 'False'.
            mask: An optional boolean foreground mask with the shape of `image` without channels. The segmentation
                is zero outside of the mask. The tiles without mask foreground in the tile or its halo are
                not computed.
            kwargs: Additional arguments, ignored. Kept for interface compatibility.
        """
        predictor = self._mask_generator.predictor
        if mask is not None and mask.ndim == 3 and i is not None:
            mask = mask[i]
        self._mask = mask
        # Reconstruct slice 'i' per tile from the 3d embeddings, without re-running the encoder.
        if image_embeddings is not None and "fpn" in image_embeddings and i is not None:
            self._initialize_slice_from_3d_embeddings(image_embeddings, i)
            return

        temporary_embedding_path = None
        self._is_initialized = False
        try:
            if image_embeddings is None:
                if tile_shape is None or halo is None:
                    raise ValueError("Both 'tile_shape' and 'halo' have to be passed for the tiled segmenter.")
                if image.ndim == 3 and image.shape[-1] != 3 and i is not None:
                    image = image[i]
                effective_save_path = save_path
                if effective_save_path is None:
                    temporary_embedding_path = make_temp_embedding_path()
                    effective_save_path = temporary_embedding_path
                image_embeddings = precompute_image_embeddings(
                    predictor, image, save_path=effective_save_path, ndim=2, tile_shape=tile_shape, halo=halo,
                    verbose=verbose, lazy_loading=True, mask=mask,
                    data_signature=None if temporary_embedding_path is None else TEMPORARY_DATA_SIGNATURE,
                )

            self._initialize_from_tiled_embeddings(predictor, image_embeddings, verbose, pbar_init, pbar_update)
        finally:
            if temporary_embedding_path is not None:
                try:
                    if image_embeddings is not None:
                        image_embeddings.close()
                finally:
                    image_embeddings = None
                    shutil.rmtree(temporary_embedding_path, ignore_errors=True)

    def _set_tiling(self, original_size, tile_shape, halo) -> None:
        """Set the in-plane tiling of the image with the shape `original_size`."""
        self._original_size = tuple(int(s) for s in original_size)
        self._tile_shape = tuple(int(s) for s in tile_shape)
        self._halo = tuple(int(s) for s in halo)
        self._tiling = Blocking([0, 0], list(self._original_size), list(self._tile_shape))

    def _tile_ids_in_mask(self) -> List[int]:
        """Get the ids of the tiles that are computed, see the argument 'mask' of `initialize`."""
        if self._mask is None:
            return list(range(self._tiling.number_of_blocks))
        return get_blocks_in_mask(self._mask, self._tiling, self._halo)

    def _initialize_from_tiled_embeddings(
        self, predictor, image_embeddings, verbose, pbar_init, pbar_update,
    ) -> None:
        """Run per-tile AMG from embeddings that remain valid for the duration of this call."""
        feats = image_embeddings["features"]
        self._set_tiling(feats.attrs["shape"], feats.attrs["tile_shape"], feats.attrs["halo"])

        from micro_sam.util import handle_pbar
        _, pbar_init, pbar_update, pbar_close = handle_pbar(verbose, pbar_init, pbar_update)

        # The position in the list is the tile id, so a tile outside of the mask gets no masks.
        tile_ids = self._tile_ids_in_mask()
        self._masks = [[] for _ in range(self._tiling.number_of_blocks)]
        pbar_init(len(tile_ids), "Automatic segmentation (tiles)")
        try:
            for tile_id in tile_ids:
                set_precomputed(predictor, image_embeddings, tile_id=tile_id)
                # The mask generator does not know the padding of a tile, so it runs on the padded tile.
                # `generate` crops the masks to the tile inside of the image.
                padded_size = predictor._orig_hw[0].padded
                predictor._orig_hw = [padded_size]
                self._masks[tile_id] = self._generate_masks_for_shape(padded_size)
                pbar_update(1)
        finally:
            pbar_close()

        self._is_initialized = True

    def _initialize_slice_from_3d_embeddings(self, image_embeddings, i):
        """Run the tiled AMG for slice ``i`` reusing precomputed 3d (video-style) tiled embeddings.

        Each tile's image features for slice ``i`` are reconstructed from the per-tile ``fpn``/``pos_enc``
        (no encoder pass), the grid prediction is run per tile, and the per-tile masks are stitched
        in-plane by `generate`. The tiling is taken from the embeddings; the z axis is not tiled.
        """
        predictor = self._mask_generator.predictor
        feats = image_embeddings["features"]
        # The shape of the embeddings is (Z, Y, X). The tiling is in-plane, z is not tiled.
        self._set_tiling(feats.attrs["shape"][1:], feats.attrs["tile_shape"], feats.attrs["halo"])

        self._masks = [[] for _ in range(self._tiling.number_of_blocks)]
        for tile_id in self._tile_ids_in_mask():
            # Lazy, so only slice 'i' is read rather than the tile's whole z-stack on every slice.
            fpn_tile = _load_list_datasets(image_embeddings["fpn"], str(tile_id), lazy_loading=True)
            pos_tile = _load_list_datasets(image_embeddings["pos_enc"], str(tile_id), lazy_loading=True)
            # The mask generator runs on the padded tile, see `_initialize_from_tiled_embeddings`.
            padded_size = tile_size(feats[str(tile_id)]).padded
            _set_image_predictor_from_backbone(predictor, fpn_tile, pos_tile, feats[str(tile_id)], padded_size, i)
            self._masks[tile_id] = self._generate_masks_for_shape(padded_size)

        self._is_initialized = True

    def generate(
        self,
        min_object_size: int = 0,
        max_object_size: Optional[int] = None,
        with_background: bool = True,
        output_mode: str = "instance_segmentation",
    ) -> np.ndarray:
        """Convert the per-tile masks into an instance segmentation and stitch the tiles.

        Args:
            min_object_size: The minimal size of an object in pixels. By default '0'.
            max_object_size: The maximal size of an object in pixels. By default 'None'.
            with_background: Whether to remove the largest object per tile. By default 'True'.
            output_mode: The form masks are returned in. Only 'instance_segmentation' is supported
                for the tiled segmenter. By default 'instance_segmentation'.

        Returns:
            The stitched instance segmentation as a uint32 array. It is zero outside of the mask from `initialize`.
        """
        if not self._is_initialized:
            raise RuntimeError(
                "TiledAutomaticMaskGenerationSegmenter has not been initialized. Call initialize first."
            )
        if output_mode != "instance_segmentation":
            raise ValueError("The tiled segmenter only supports output_mode='instance_segmentation'.")

        segmentation = np.zeros(self._original_size, dtype="uint32")
        offset = 0
        for tile_id, masks in enumerate(self._masks):
            if len(masks) == 0:
                continue
            # The masks of a tile cover the padded tile, see `_initialize_from_tiled_embeddings`.
            bb, padding, _, _ = padded_tile(self._tiling, self._tile_shape, self._halo, tile_id)
            size = TileSize([clipped.stop - clipped.start for clipped in bb], padding)
            if tuple(size) != size.padded:
                masks = _crop_masks(masks, size.crop)
            this_seg = mask_data_to_segmentation(
                masks=masks,
                shape=tuple(size),
                min_object_size=min_object_size,
                max_object_size=max_object_size,
                with_background=with_background,
                merge_exclusively=False,
            )

            # Offset the per-tile instance ids so that they stay unique across tiles.
            max_id = int(this_seg.max())
            if max_id == 0:
                continue
            this_seg[this_seg != 0] += offset
            offset += max_id

            if tile_id == 0:
                segmentation[bb] = this_seg
            else:
                segmentation[bb] = _merge_segmentations(this_seg, segmentation[bb])

        return apply_mask(segmentation, self._mask)

    def get_state(self) -> Dict[str, Any]:
        """Return the cached per-tile mask state, plus the tiling needed to restore it."""
        if not self._is_initialized:
            raise RuntimeError("Cannot get the state before you initialize the segmenter.")
        return {
            "masks": [[dict(mask) for mask in tile_masks] for tile_masks in self._masks],
            "original_size": self._original_size,
            "tile_shape": self._tile_shape,
            "halo": self._halo,
            "params": dict(self._amg_params),
            "mask": self._mask,
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        """Restore the per-tile masks and rebuild the tiling from `get_state`."""
        self._masks = [[_LazyRLEMask(mask) for mask in tile_masks] for tile_masks in state["masks"]]
        self._set_tiling(state["original_size"], state["tile_shape"], state["halo"])
        self._mask = state.get("mask")
        self._is_initialized = True


def get_amg_segmenter(
    model: torch.nn.Module, is_tiled: bool = False, **kwargs
) -> AutomaticMaskGenerationSegmenter:
    """Get the SAM2 automatic mask generation segmenter.

    Args:
        model: The SAM2 model, loaded via `micro_sam.v2.util.get_sam2_model`.
        is_tiled: Whether to use the tiled segmenter for large images. By default 'False'.
        kwargs: Additional keyword arguments for the segmenter.

    Returns:
        The automatic mask generation segmenter, either `TiledAutomaticMaskGenerationSegmenter`
        (if tiled) or `AutomaticMaskGenerationSegmenter`.
    """
    if is_tiled:
        return TiledAutomaticMaskGenerationSegmenter(model, **kwargs)
    return AutomaticMaskGenerationSegmenter(model, **kwargs)


def amg_3d_segmentation(
    volume: np.ndarray,
    segmenter: AutomaticMaskGenerationSegmenter,
    gap_closing: Optional[int] = None,
    min_z_extent: Optional[int] = None,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    image_embeddings: Optional[dict] = None,
    verbose: bool = True,
    pbar_init: Optional[callable] = None,
    pbar_update: Optional[callable] = None,
    mask: Optional[np.ndarray] = None,
    **kwargs,
) -> np.ndarray:
    """Automatically segment objects in a volume with the SAM2 mask generator.

    Segments each slice individually in 2d with AMG and then merges the slices across z based on
    the overlap of objects between adjacent slices, using the multi-dimensional segmentation
    stitching (`merge_instance_segmentation_3d`). When `tile_shape` and `halo` are given, the
    per-slice AMG is run with the tiled segmenter.

    Args:
        volume: The input volume, shape (Z, Y, X), or (Z, Y, X, C) with a trailing channel axis.
        segmenter: The automatic mask generation segmenter. Use a
            `TiledAutomaticMaskGenerationSegmenter` together with `tile_shape` and `halo`.
        gap_closing: If given, gaps in the segmentation are closed with a binary closing operation.
            The value is the number of iterations for the closing. By default 'None'.
        min_z_extent: Require a minimal extent in z for the segmented objects. This can help to
            prevent segmentation artifacts. By default 'None'.
        tile_shape: The tile shape for the tiled per-slice prediction, (y, x). By default 'None'.
        halo: The overlap between the tiles, (y, x). By default 'None'.
        image_embeddings: Optional precomputed 3d (video-style) embeddings for the volume. When given
            (and not tiled), each slice's AMG reuses the precomputed features instead of re-encoding.
        verbose: Verbosity flag. By default 'True'.
        pbar_init: Callback to initialize an external progress bar, called with the number of slices.
        pbar_update: Callback to update an external progress bar, called once per segmented slice.
        mask: An optional boolean foreground mask with the shape (Z, Y, X). The segmentation is zero outside of
            the mask. The slices without mask foreground are not segmented. See `initialize` of the segmenter
            for the tiles.
        kwargs: Keyword arguments for the 'generate' method of the segmenter.

    Returns:
        The 3d instance segmentation, uint32 array of shape (Z, Y, X).
    """
    if volume.ndim not in (3, 4):
        raise ValueError(f"Expected a 3d volume of shape (Z, Y, X) or (Z, Y, X, C), got shape {volume.shape}.")

    init_kwargs = {}
    if tile_shape is not None and halo is not None:
        init_kwargs = {"tile_shape": tile_shape, "halo": halo}
    # The segmenter reconstructs each slice's features from the 3d embeddings, so nothing re-encodes.
    reuse_embeddings = image_embeddings is not None

    from micro_sam.util import handle_pbar
    _, pbar_init, pbar_update, pbar_close = handle_pbar(verbose, pbar_init, pbar_update)
    pbar_init(volume.shape[0], "Automatic segmentation (slices)")

    def init_slice(i):
        slice_kwargs = dict(init_kwargs) if mask is None else dict(init_kwargs, mask=mask[i])
        if reuse_embeddings:
            segmenter.initialize(volume[i], image_embeddings=image_embeddings, i=i, verbose=False, **slice_kwargs)
        else:
            segmenter.initialize(volume[i], verbose=False, **slice_kwargs)

    segmentation = np.zeros(volume.shape[:3], dtype="uint32")
    offset = 0
    for i in range(volume.shape[0]):
        if mask is not None and not mask[i].any():
            pbar_update(1)
            continue
        init_slice(i)
        seg = segmenter.generate(**kwargs)

        # Offset the per-slice instance ids so that they are unique across the whole volume.
        max_z = int(seg.max())
        if max_z != 0:
            seg[seg != 0] += offset
            offset += max_z
            segmentation[i] = seg
        pbar_update(1)
    pbar_close()

    segmentation = merge_instance_segmentation_3d(
        segmentation,
        gap_closing=gap_closing,
        min_z_extent=min_z_extent,
        verbose=verbose,
    )
    # The gap closing can extend objects outside of the mask.
    return apply_mask(segmentation, mask)


class NoDecoderError(ValueError):
    """The checkpoint has no segmentation decoder."""

    def __init__(self, checkpoint_path):
        super().__init__(f"The checkpoint '{checkpoint_path}' has no decoder for automatic segmentation.")


def find_decoder_checkpoint(checkpoint_path):
    """Find the decoder file that belongs to a model file.

    The decoder file is next to the model file and has the name of the model file with '_decoder' added,
    for example 'hvit_t_cells_decoder.pt' for 'hvit_t_cells.pt' or 'hvit_t_cells_decoder' for 'hvit_t_cells'.

    Args:
        checkpoint_path: The path of the model file.

    Returns:
        The path of the decoder file, or None if there is no decoder file.
    """
    path = Path(checkpoint_path)
    candidates = [path.with_name(f"{path.stem}_decoder{path.suffix}"), path.with_name(f"{path.stem}_decoder.pt")]
    if path.suffix:
        candidates.append(path.with_name(f"{path.stem}_decoder"))
    return next((str(candidate) for candidate in candidates if candidate.is_file()), None)


def get_decoder(model_type, checkpoint=None, device=None):
    """Load a Hiera-U decoder for a SAM2 predictor.

    Args:
        model_type: The SAM2 model name.
        checkpoint: The decoder file or its adjacent predictor file. Defaults to the registered decoder.
        device: The target device. Defaults to CPU.

    Returns:
        The segmentation decoder in evaluation mode. Its attribute 'checkpoint_hash' identifies the decoder file.
    """
    from micro_sam._provenance import local_reference, registry_reference
    from micro_sam.util import _compute_hash
    from micro_sam.v2.util import FINETUNED_HASHES, FINETUNED_URLS, has_registered_decoder, models

    registered_name = None
    if checkpoint is None:
        if not has_registered_decoder(model_type):
            raise ValueError(f"No registered decoder for '{model_type}'. Supply a Hiera-U decoder checkpoint.")
        registered_name = f"{model_type}_decoder"
        checkpoint = models().fetch(registered_name)
    else:
        checkpoint = find_decoder_checkpoint(checkpoint) or checkpoint

    entries = read_decoder_entries(load_checkpoint(checkpoint), checkpoint)
    if entries is None:
        raise NoDecoderError(checkpoint)
    if entries["decoder_task"] != "instance":
        raise ValueError(
            f"'{checkpoint}' holds a decoder for semantic segmentation. "
            "Use it with 'micro_sam inference semantic-segmentation' in the command line, or load it with "
            "'micro_sam.v2.semantic_segmentation.get_semantic_model' in python."
        )

    decoder = SegmentationDecoder(model_type, entries["encoder_model_type"], entries["decoder_config"])
    decoder.load_state_dict(entries["decoder_state"])
    decoder.checkpoint_hash = _compute_hash(checkpoint)
    # The source of the weights, for the provenance metadata of results.
    if registered_name is None:
        decoder._weights_reference = {**local_reference(checkpoint, "decoder"), "checksum": decoder.checkpoint_hash}
    else:
        decoder._weights_reference = registry_reference(
            FINETUNED_URLS[registered_name], FINETUNED_HASHES[registered_name], "decoder"
        )
    return decoder.to(device).eval()


class InstanceSegmentationWithDecoder(AutoSegBase):
    """Generates an instance segmentation with the segmentation decoder (AIS).

    `initialize` runs the SAM2 image encoder and the decoder in one pass. The decoder needs encoder features
    that the image embeddings do not hold, so it cannot run on precomputed embeddings.
    `generate` converts the prediction of the decoder into an instance segmentation.
    Use the class as follows:
    ```python
    segmenter = InstanceSegmentationWithDecoder(decoder, model)
    segmenter.initialize(image, ndim=2)  # Run the encoder and the decoder.
    masks = segmenter.generate(mode="sparse", foreground_threshold=0.6)  # Post-process.
    ```

    Args:
        decoder: The segmentation decoder, see `get_decoder`.
        model: The SAM2 model, see `micro_sam.v2.util.get_sam2_model`. `initialize` requires it.
            A segmenter without it can post-process a prediction that is set with `set_state`.
        device: The device of the models.
        inference_device: The device intent used as the `devices=None` fallback. Defaults to the
            model device (single GPU); pass None to fan out over all visible GPUs, or a device / list.
    """

    _is_decoder_based = True
    # Tiling is an argument of `initialize`. There is no separate class for tiled inference.
    _handles_tiling = True
    # The foreground mask from `initialize`, see there.
    _mask = None

    def __init__(
        self,
        decoder: torch.nn.Module,
        model: Optional[torch.nn.Module] = None,
        device: Optional[Union[str, torch.device]] = None,
        inference_device: Devices = USE_MODEL_DEVICE,
    ) -> None:
        self._decoder = decoder
        self._sam_model = model
        self._image_predictor = None
        # 'model_type' can be unset on a manually assembled module; the postprocessing defaults need
        # a concrete backbone to look up, so fall back to the single-source default rather than None.
        self._model_type = getattr(decoder, "model_type", None) or DEFAULT_BASE_MODEL
        self._device = device
        self._inference_device = device if inference_device is USE_MODEL_DEVICE else inference_device
        self._prediction = None
        self._mask = None
        self._is_initialized = False

    def _inference_devices(self, devices: Devices) -> Devices:
        """Resolve the inference devices, falling back to the configured device intent."""
        return devices if devices is not None else self._inference_device

    def _encoder_predictor(self, ndim: int):
        """Get the predictor that encodes an image (`ndim == 2`) or a volume (`ndim == 3`)."""
        if self._sam_model is None:
            raise RuntimeError(
                "The segmenter needs the SAM2 model to encode the input. "
                "Pass it as 'model', or build the segmenter with 'get_instance_segmentation_generator'."
            )
        if ndim == 3:
            return self._sam_model
        if self._image_predictor is None:
            self._image_predictor = get_sam2_image_predictor(self._sam_model)
        return self._image_predictor

    @torch.no_grad()
    def initialize(
        self,
        image: np.ndarray,
        ndim: int,
        tile_shape: Optional[Tuple[int, int]] = None,
        halo: Optional[Tuple[int, int]] = None,
        z_block: Optional[int] = None,
        z_halo: Optional[int] = None,
        prediction=None,
        norm_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        batch_size: Optional[int] = 1,
        devices: Devices = None,
        num_prefetch_workers: int = 4,
        num_write_workers: int = 2,
        verbose: bool = False,
        pbar_init: Optional[callable] = None,
        pbar_update: Optional[callable] = None,
        save_path: Optional[Union[str, os.PathLike]] = None,
        mask: Optional[np.ndarray] = None,
        normalization: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        data_signature: Optional[str] = None,
    ) -> None:
        """Run the image encoder and the decoder, and keep the prediction of the decoder.

        Args:
            image: The input image with shape (Y, X) or the volume with shape (Z, Y, X),
                optionally with a trailing axis of 3 channels.
            ndim: The number of spatial dimensions (2 or 3).
            tile_shape: The in-plane tile shape (y, x). None runs each plane in one piece.
            halo: The in-plane overlap of the tiles (y, x).
            z_block: The number of slices that the decoder processes together for a volume,
                see `micro_sam.v2.batched_inference.resolve_z_blocking`.
            z_halo: The number of context slices on each side of a Z block.
            prediction: The container for the prediction with shape (5, [Z,] Y, X) in float32. It is a numpy
                array, a zarr array or a z5py dataset. By default a numpy array is allocated.
                You cannot use it together with 'save_path'. With `mask`, it must be zero for the parts
                that are not computed.
            norm_bounds: The (lower, upper) percentile bounds for the normalization of a volume.
                By default they are computed from the volume.
            batch_size: The number of tiles or slices per encoder call. Defaults to one.
                None selects it from the free VRAM of each CUDA device.
            devices: Inference device or devices. None uses the configured device intent.
            num_prefetch_workers: Number of input reading and preprocessing threads.
            num_write_workers: Number of output writing threads.
            verbose: Whether to show a progress bar.
            pbar_init: Callback to initialize an external progress bar.
            pbar_update: Callback to update an external progress bar.
            save_path: The Zarr path for the prediction. The segmenter uses a stored prediction for the same
                input, models and tiling, and runs no model. Otherwise it stores the prediction there.
                See `micro_sam.precompute_state.get_decoder_predictions`.
            mask: An optional boolean foreground mask with the spatial shape of the input. The segmentation is
                zero outside of the mask. The tiles, slices or Z blocks without mask foreground are not computed,
                see `micro_sam.v2.batched_inference.encode_and_decode`.
            normalization: A function that normalizes the input instead of the percentile normalization of the
                model. It is called for each image, for each tile of a tiled image and for each slice of a volume
                or of its tiles, with the data as it is read from the input, (Y, X) or (Y, X, C). It returns the
                data with the same shape in the range from 0 to 1. 'norm_bounds' is not used with it.
                You cannot use it together with 'save_path': a stored prediction does not record it.
            data_signature: The signature of the input for the store at `save_path`, see
                `micro_sam.util._compute_data_signature`. By default it is computed from the input.
                Pass `micro_sam.util.TEMPORARY_DATA_SIGNATURE` for a store that is removed after the run.
        """
        from micro_sam.precompute_state import get_decoder_predictions
        from micro_sam.v2.batched_inference import encode_and_decode

        if prediction is not None and save_path is not None:
            raise ValueError("Pass 'prediction' or 'save_path', not both of them.")
        if normalization is not None and save_path is not None:
            raise ValueError("Pass 'normalization' or 'save_path', not both of them.")
        predictor = self._encoder_predictor(ndim)
        inference_kwargs = dict(
            tile_shape=tile_shape, halo=halo, z_block=z_block, z_halo=z_halo, norm_bounds=norm_bounds,
            batch_size=batch_size, devices=self._inference_devices(devices),
            num_prefetch_workers=num_prefetch_workers, num_write_workers=num_write_workers,
            verbose=verbose, pbar_init=pbar_init, pbar_update=pbar_update, mask=mask,
        )

        self._is_initialized = False
        self._mask = mask
        if save_path is None:
            self._prediction = encode_and_decode(
                predictor, self._decoder, image, ndim, prediction=prediction, normalization=normalization,
                **inference_kwargs,
            )
        else:
            self._prediction, _ = get_decoder_predictions(
                predictor, self._decoder, image, ndim, save_path, data_signature=data_signature,
                **inference_kwargs,
            )
        self._is_initialized = True

    def generate(
        self,
        mode: str = "sparse",
        output=None,
        block_shape: Optional[Tuple[int, ...]] = None,
        halo: Optional[Tuple[int, ...]] = None,
        intermediates=None,
        **parameters,
    ) -> np.ndarray:
        """Convert the stored predictions into an instance segmentation.

        Args:
            mode: The segmentation mode. 'sparse' uses `flow_instance_segmentation` (LM data),
                'dense' uses `multicut_segmentation` (EM data).
            output: The container for the segmentation with shape ([Z,] Y, X) in uint32.
                By default a numpy array is allocated.
            block_shape: The block shape for the block-wise post-processing, see
                `micro_sam.v2.postprocessing.default_block_shape`. None post-processes the full prediction
                in memory.
            halo: The overlap of the blocks for the mode 'sparse'. By default it is derived from the parameters.
            intermediates: The zarr group for the intermediate results of the block-wise post-processing.
                By default they are kept in memory.
            parameters: The parameters of the post-processing, see the functions for the two modes.
                A parameter that is not given gets the default of the model.

        Returns:
            The instance segmentation in uint32: 'output', or a new numpy array.
            It is zero outside of the mask from `initialize`: the foreground of the prediction is zero there.
        """
        check_postprocessing_mode(mode)
        if not self._is_initialized:
            raise RuntimeError("The segmenter has not been initialized. Call 'initialize' first.")
        parameters.setdefault("model_type", self._model_type)
        if block_shape is not None and intermediates is not None:
            parameters.update(create_intermediates(intermediates, mode, self._prediction.shape[1:], block_shape))
        if mode == "dense":
            return multicut_segmentation(
                self._prediction, output, block_shape=block_shape, mask=self._mask, **parameters,
            )
        return flow_instance_segmentation(self._prediction, output, block_shape=block_shape, halo=halo, **parameters)

    def get_state(self) -> dict:
        """Return the cached decoder predictions so they can be serialized and later restored.

        The state holds the (5, *spatial) foreground, directed-distance and boundary predictions,
        and the mask from `initialize`. Restore it with `set_state` to skip the expensive inference
        in `initialize`. It is independent
        of the post-processing parameters (those are applied in `generate`), so it is always reusable.
        """
        if not self._is_initialized:
            raise RuntimeError("Cannot get the state before you initialize the segmenter.")
        return {"prediction": self._prediction, "mask": self._mask}

    def set_state(self, state: dict) -> None:
        """Restore the state produced by `get_state`, marking the segmenter initialized.

        The prediction can be an array on disk (a zarr array or a z5py dataset). It is not loaded here.
        """
        self._prediction = state["prediction"]
        self._mask = state.get("mask")
        self._is_initialized = True

    def clear_state(self) -> None:
        """Clear the cached decoder predictions."""
        self._prediction = None
        self._mask = None
        self._is_initialized = False


def get_ais_segmenter(
    decoder: torch.nn.Module,
    model: Optional[torch.nn.Module] = None,
    device: Optional[Union[str, torch.device]] = None,
    inference_device: Devices = USE_MODEL_DEVICE,
) -> InstanceSegmentationWithDecoder:
    """Get the segmenter for decoder-based instance segmentation (AIS).

    Args:
        decoder: The segmentation decoder, see `get_decoder`.
        model: The SAM2 model. The segmenter needs it to run the inference.
        device: The device the model lives on.
        inference_device: The `devices=None` fallback (see `InstanceSegmentationWithDecoder`).

    Returns:
        The segmenter.
    """
    return InstanceSegmentationWithDecoder(decoder, model=model, device=device, inference_device=inference_device)


def get_instance_segmentation_generator(
    model: Optional[torch.nn.Module] = None,
    decoder: Optional[torch.nn.Module] = None,
    is_tiled: bool = False,
    segmentation_mode: Optional[str] = None,
    device: Optional[Union[str, torch.device]] = None,
    inference_device: Devices = USE_MODEL_DEVICE,
    ndim: int = 2,
    **kwargs,
) -> AutoSegBase:
    """Get the automatic instance segmentation generator (AMG, AIS or APG), mirroring the v1 factory.

    Args:
        model: The SAM2 model, required for the 'amg' and 'apg' modes. For volumetric APG this must
            be the SAM2 video predictor, which propagates the derived prompts through the volume.
        decoder: The segmentation decoder, required for the 'ais' and 'apg' modes. See `get_decoder`.
        is_tiled: Whether to use the tiled segmenter. Without effect for 'ais', which takes the tiling
            as an argument of `initialize`.
        segmentation_mode: One of 'amg', 'ais' or 'apg'. By default 'ais' is used if a decoder is
            given, otherwise 'amg'.
        device: The device the model lives on ('ais' and 'apg' only).
        inference_device: The `devices=None` fallback ('ais' and 'apg' only, see
            `InstanceSegmentationWithDecoder`).
        ndim: The number of spatial dimensions. Only 'apg' has a separate volumetric segmenter; the
            other modes handle a volume in their front-end (see `automatic_instance_segmentation`).
        kwargs: Additional keyword arguments for the segmenter, e.g. 'beta' for tiled/blocked APG
            (see `TiledAutomaticPromptGenerator`).

    Returns:
        The segmentation generator instance.
    """
    if segmentation_mode is None:
        segmentation_mode = DEFAULT_SEGMENTATION_MODE_WITH_DECODER if decoder is not None else "amg"

    # Record what the generator was built from, so the tiled and non-tiled variants of the same
    # engine can be swapped without reloading the weights (see `retile_instance_segmentation_generator`).
    config = dict(
        model=model, decoder=decoder, is_tiled=is_tiled, segmentation_mode=segmentation_mode,
        device=device, inference_device=inference_device, ndim=ndim, **kwargs,
    )
    segmenter = _build_instance_segmentation_generator(
        model, decoder, is_tiled, segmentation_mode, device, inference_device, ndim, **kwargs
    )
    try:
        segmenter._generator_config = config
    except AttributeError:  # A generator that takes no attributes simply cannot be swapped.
        pass
    return segmenter


def retile_instance_segmentation_generator(segmenter: AutoSegBase, is_tiled: bool) -> AutoSegBase:
    """Return the same generator, or the other tiling variant of it, rebuilt from its build config.

    The tiled and non-tiled generators are different classes, so a front-end that decides on tiling
    only once it has seen the image (see `micro_sam.v2.automatic_segmentation`) has to be able to
    swap them. The swap reuses the already loaded model and decoder, so it costs nothing but the
    wrapper, and the counterpart is cached on both objects so repeated swaps are free. A generator
    built by hand (without a config) is returned unchanged.

    Args:
        segmenter: The automatic instance segmentation generator.
        is_tiled: Whether the returned generator should be the tiled one.

    Returns:
        The generator matching `is_tiled`.
    """
    if getattr(segmenter, "_handles_tiling", False):
        return segmenter
    config = getattr(segmenter, "_generator_config", None)
    if config is None or bool(config["is_tiled"]) == bool(is_tiled):
        return segmenter

    counterpart = getattr(segmenter, "_retiled_counterpart", None)
    if counterpart is None:
        counterpart = get_instance_segmentation_generator(**{**config, "is_tiled": is_tiled})
        segmenter._retiled_counterpart = counterpart
        counterpart._retiled_counterpart = segmenter
    return counterpart


def _check_segmenter_kwargs(segmentation_mode, kwargs):
    """Raise an error for unknown arguments of AIS and AMG. They would be ignored otherwise."""
    names = set()  # AIS has no additional arguments.
    if segmentation_mode == "amg":
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        for cls in (AutomaticMaskGenerationSegmenter, SAM2AutomaticMaskGenerator):
            names |= set(inspect.signature(cls).parameters)
        names -= {"model", "output_mode", "kwargs"}

    unknown = sorted(set(kwargs) - names)
    if unknown:
        raise TypeError(
            f"Unknown arguments for the segmentation mode '{segmentation_mode}': {', '.join(unknown)}. "
            "See `get_predictor_and_segmenter` for the valid arguments, for example 'checkpoint' for a custom model."
        )


def _build_instance_segmentation_generator(
    model, decoder, is_tiled, segmentation_mode, device, inference_device, ndim, **kwargs
):
    """Build the generator for one engine and tiling; see `get_instance_segmentation_generator`."""
    if segmentation_mode.lower() in ("amg", "ais"):
        _check_segmenter_kwargs(segmentation_mode.lower(), kwargs)
    if segmentation_mode.lower() == "amg":
        if model is None:
            raise ValueError("The 'amg' segmentation mode requires a SAM2 'model'.")
        return get_amg_segmenter(model, is_tiled=is_tiled, **kwargs)
    elif segmentation_mode.lower() == "ais":
        if decoder is None:
            raise ValueError("The 'ais' segmentation mode requires a segmentation 'decoder'.")
        return get_ais_segmenter(
            decoder, model=model, device=device, inference_device=inference_device,
        )
    elif segmentation_mode.lower() == "apg":
        # Imported here because the APG module builds on this one.
        from micro_sam.v2.automatic_prompt_generation import (
            AutomaticPromptGenerator, TiledAutomaticPromptGenerator,
        )
        from micro_sam.v2.util import get_sam2_image_predictor

        if decoder is None:
            raise ValueError("The 'apg' segmentation mode requires a segmentation 'decoder'.")
        if model is None:
            raise ValueError(
                "The 'apg' segmentation mode requires a SAM2 'model', which it prompts to turn the "
                "decoder's candidates into masks."
            )
        cls = TiledAutomaticPromptGenerator if is_tiled else AutomaticPromptGenerator
        # A volume is prompted through the video predictor, which is the SAM2 model and propagates its prompts.
        predictor = model if ndim == 3 else get_sam2_image_predictor(model)
        return cls(decoder, predictor, device=device, inference_device=inference_device, **kwargs)
    else:
        raise ValueError(
            f"Invalid segmentation_mode: {segmentation_mode}. Choose 'amg', 'ais' or 'apg'."
        )
