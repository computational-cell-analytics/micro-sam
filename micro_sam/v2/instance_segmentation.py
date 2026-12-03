"""Automatic instance segmentation backends for the SAM2 model.

This module holds all the backend engines for automatic segmentation with SAM2, mirroring the
micro-sam v1 `instance_segmentation` module (which holds AMG / AIS / APG). Two engines are provided:

- AMG (`AutomaticMaskGenerationSegmenter`, `TiledAutomaticMaskGenerationSegmenter`): grid-based
  automatic mask generation, no decoder required. The expensive grid prediction happens in
  `initialize`, the cheap conversion to an instance segmentation in `generate`. Supported for 2d
  images and, via `amg_3d_segmentation`, for 3d volumes (run slice-by-slice and stitched
  across z with `micro_sam.v1.multi_dimensional_segmentation.merge_instance_segmentation_3d`).

- AIS (`UniSAM2InstanceSegmentation`, `TiledUniSAM2InstanceSegmentation`): decoder-based instance
  segmentation with the UniSAM2 model (a UNETR decoder on top of the SAM2 image encoder, see
  `micro_sam.v2.models.util.UniSAM2`). The decoder predicts a foreground probability map and three
  directed distance channels, which `generate` converts into an instance segmentation via
  `micro_sam.v2.postprocessing` ('sparse' -> flow following for LM data, 'dense' -> multicut for EM
  data). All UniSAM2 inference is encapsulated in these classes.

Both engines share the `initialize` / `generate` / `get_state` / `set_state` interface of
`micro_sam.util.AutoSegBase`, support in-plane (xy) tiling with a halo, and are selected via
`get_instance_segmentation_generator`.
"""

import shutil
import contextlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

import torch

from bioimage_cpp.utils import Blocking

from micro_sam.v1.inference import _merge_segmentations
from micro_sam.v2.postprocessing import flow_instance_segmentation, multicut_boundary_map, run_multicut
from micro_sam.v1.multi_dimensional_segmentation import merge_instance_segmentation_3d
from micro_sam.util import AutoSegBase, load_checkpoint, make_temp_embedding_path, mask_data_to_segmentation
from micro_sam.v2.util import (
    autocast, precompute_image_embeddings, set_precomputed, to_float32, _load_list_datasets,
    DEFAULT_BASE_MODEL, DEFAULT_TILE_Z, DEFAULT_HALO_Z, Devices, UNISAM2_OUTPUT_CHANNELS,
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
    """

    def __getitem__(self, key):
        value = super().__getitem__(key)
        if key == "segmentation" and isinstance(value, dict):
            from sam2.utils.amg import rle_to_mask
            return rle_to_mask(value)
        return value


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
            kwargs: Additional arguments, ignored. Kept for interface compatibility.
        """
        predictor = self._mask_generator.predictor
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
        """
        if not self._is_initialized:
            raise RuntimeError(
                "AutomaticMaskGenerationSegmenter has not been initialized. Call initialize first."
            )
        if output_mode != "instance_segmentation":
            return self._masks
        if len(self._masks) == 0:  # No masks were found.
            return np.zeros(self._original_size, dtype="uint32")
        # Smaller masks paint over larger ones, as in micro-sam v1 AMG. With exclusive merging, the mask that
        # covers the whole image, which AMG always predicts, claims every pixel before the objects in it.
        return mask_data_to_segmentation(
            masks=self._masks,
            shape=self._original_size,
            min_object_size=min_object_size,
            max_object_size=max_object_size,
            with_background=with_background,
            merge_exclusively=False,
        )

    def get_state(self) -> Dict[str, Any]:
        """Return the cached mask-generation state so it can be serialized and later restored.

        The state holds the predicted masks (as compact RLE dicts), the image size and the
        parameters the masks were generated with (used to validate a reused state). Restore it
        with `set_state` to skip the expensive grid prediction in `initialize`.
        """
        if not self._is_initialized:
            raise RuntimeError("Cannot get the state before you initialize the segmenter.")
        return {
            "masks": [dict(mask) for mask in self._masks],
            "original_size": self._original_size,
            "params": dict(self._amg_params),
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        """Restore the state produced by `get_state`, marking the segmenter initialized.

        The masks are re-wrapped in `_LazyRLEMask` so `generate` decodes them lazily as before.
        """
        self._masks = [_LazyRLEMask(mask) for mask in state["masks"]]
        self._original_size = tuple(int(s) for s in state["original_size"])
        self._is_initialized = True

    def clear_state(self) -> None:
        """Clear the cached masks."""
        self._masks = None
        self._original_size = None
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
            kwargs: Additional arguments, ignored. Kept for interface compatibility.
        """
        predictor = self._mask_generator.predictor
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
                    verbose=verbose, lazy_loading=True,
                )

            self._initialize_from_tiled_embeddings(
                predictor, image_embeddings, verbose, pbar_init, pbar_update,
            )
        finally:
            if temporary_embedding_path is not None:
                try:
                    if image_embeddings is not None:
                        image_embeddings.close()
                finally:
                    image_embeddings = None
                    shutil.rmtree(temporary_embedding_path, ignore_errors=True)

    def _initialize_from_tiled_embeddings(
        self, predictor, image_embeddings, verbose, pbar_init, pbar_update,
    ) -> None:
        """Run per-tile AMG from embeddings that remain valid for the duration of this call."""
        feats = image_embeddings["features"]
        tile_shape = tuple(int(s) for s in feats.attrs["tile_shape"])
        halo = tuple(int(s) for s in feats.attrs["halo"])
        self._original_size = tuple(int(s) for s in feats.attrs["shape"])
        self._tile_shape = tile_shape
        self._tiling = Blocking([0, 0], list(self._original_size), list(tile_shape))
        self._halo = tuple(halo)

        from micro_sam.util import handle_pbar
        _, pbar_init, pbar_update, pbar_close = handle_pbar(verbose, pbar_init, pbar_update)

        self._masks = []
        n_tiles = self._tiling.number_of_blocks
        pbar_init(n_tiles, "Automatic segmentation (tiles)")
        try:
            for tile_id in range(n_tiles):
                block = self._tiling.get_block_with_halo(tile_id, list(self._halo)).outer_block
                set_precomputed(predictor, image_embeddings, tile_id=tile_id)
                tile_size = tuple(end - begin for begin, end in zip(block.begin, block.end))
                self._masks.append(self._generate_masks_for_shape(tile_size))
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
        full_shape = tuple(int(s) for s in feats.attrs["shape"])  # (Z, Y, X)
        tile_shape = tuple(int(s) for s in feats.attrs["tile_shape"])
        halo = tuple(int(s) for s in feats.attrs["halo"])
        self._original_size = full_shape[1:]  # in-plane (Y, X); z is not tiled
        self._tile_shape = tile_shape
        self._tiling = Blocking([0, 0], list(self._original_size), list(tile_shape))
        self._halo = halo

        self._masks = []
        for tile_id in range(self._tiling.number_of_blocks):
            block = self._tiling.get_block_with_halo(tile_id, list(self._halo)).outer_block
            # Lazy, so only slice 'i' is read rather than the tile's whole z-stack on every slice.
            fpn_tile = _load_list_datasets(image_embeddings["fpn"], str(tile_id), lazy_loading=True)
            pos_tile = _load_list_datasets(image_embeddings["pos_enc"], str(tile_id), lazy_loading=True)
            original_size = feats[str(tile_id)].attrs["original_size"]
            _set_image_predictor_from_backbone(
                predictor, fpn_tile, pos_tile, feats[str(tile_id)], original_size, i
            )
            tile_size = tuple(end - begin for begin, end in zip(block.begin, block.end))
            self._masks.append(self._generate_masks_for_shape(tile_size))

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
            The stitched instance segmentation as a uint32 array.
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
            block = self._tiling.get_block_with_halo(tile_id, list(self._halo)).outer_block
            bb = tuple(slice(begin, end) for begin, end in zip(block.begin, block.end))
            tile_shape = tuple(end - begin for begin, end in zip(block.begin, block.end))

            if len(masks) == 0:
                continue
            this_seg = mask_data_to_segmentation(
                masks=masks,
                shape=tile_shape,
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

        return segmentation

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
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        """Restore the per-tile masks and rebuild the tiling from `get_state`."""
        self._masks = [[_LazyRLEMask(mask) for mask in tile_masks] for tile_masks in state["masks"]]
        self._original_size = tuple(int(s) for s in state["original_size"])
        self._tile_shape = tuple(int(s) for s in state["tile_shape"])
        self._halo = tuple(int(s) for s in state["halo"])
        self._tiling = Blocking([0, 0], list(self._original_size), list(self._tile_shape))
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
    with_background: bool = True,
    gap_closing: Optional[int] = None,
    min_z_extent: Optional[int] = None,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    image_embeddings: Optional[dict] = None,
    state_save_path: Optional[str] = None,
    verbose: bool = True,
    pbar_init: Optional[callable] = None,
    pbar_update: Optional[callable] = None,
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
        with_background: Whether the segmentation has background. By default 'True'.
        gap_closing: If given, gaps in the segmentation are closed with a binary closing operation.
            The value is the number of iterations for the closing. By default 'None'.
        min_z_extent: Require a minimal extent in z for the segmented objects. This can help to
            prevent segmentation artifacts. By default 'None'.
        tile_shape: The tile shape for the tiled per-slice prediction, (y, x). By default 'None'.
        halo: The overlap between the tiles, (y, x). By default 'None'.
        image_embeddings: Optional precomputed 3d (video-style) embeddings for the volume. When given
            (and not tiled), each slice's AMG reuses the precomputed features instead of re-encoding.
        state_save_path: Optional path to the embedding Zarr in which to cache the per-slice
            grid-prediction state. When set, a slice reuses its cached state instead of re-running
            the grid prediction; freshly computed slices are written back.
        verbose: Verbosity flag. By default 'True'.
        pbar_init: Callback to initialize an external progress bar, called with the number of slices.
        pbar_update: Callback to update an external progress bar, called once per segmented slice.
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
        if reuse_embeddings:
            segmenter.initialize(volume[i], image_embeddings=image_embeddings, i=i, verbose=False, **init_kwargs)
        else:
            segmenter.initialize(volume[i], verbose=False, **init_kwargs)

    if state_save_path is not None:
        from micro_sam.precompute_state import _cache_amg_slice, _embedding_signature
        state_signature = _embedding_signature(state_save_path)

    segmentation = np.zeros(volume.shape[:3], dtype="uint32")
    offset = 0
    for i in range(volume.shape[0]):
        if state_save_path is not None:
            _cache_amg_slice(segmenter, state_save_path, i, init_slice, embedding_signature=state_signature)
        else:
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
        beta=0.5,
        with_background=with_background,
        gap_closing=gap_closing,
        min_z_extent=min_z_extent,
        verbose=verbose,
    )
    return segmentation


def _convert_automatic_qlora_state(model, model_state):
    """Merge trained QLoRA tensors into a full-precision UniSAM2 state."""
    full_precision_state = model.state_dict()
    trainable_encoder_keys = {
        name for name, param in model.named_parameters()
        if name.startswith("encoder.inner.") and param.requires_grad
    }
    finetuned_keys = trainable_encoder_keys | {
        key for key in full_precision_state if not key.startswith("encoder.inner.")
    }

    missing_keys = sorted(key for key in finetuned_keys if key not in model_state)
    mismatched_keys = sorted(
        key for key in finetuned_keys
        if key in model_state and model_state[key].shape != full_precision_state[key].shape
    )
    if missing_keys or mismatched_keys:
        problems = []
        if missing_keys:
            problems.append(f"missing trained keys: {missing_keys}")
        if mismatched_keys:
            problems.append(f"incompatible trained keys: {mismatched_keys}")
        raise RuntimeError(f"Could not convert the automatic QLoRA checkpoint: {'; '.join(problems)}")

    converted_state = dict(full_precision_state)
    converted_state.update({key: model_state[key] for key in finetuned_keys})
    return converted_state


# Older torch-em has no 'initial_features' in UNETR3D's signature, so '**kwargs' swallows it.
CONFIGURABLE_DECODER_WIDTH_VERSION = "0.10.3"


def _check_decoder_width(model, initial_features):
    """Check that the decoder was built at the width the checkpoint was trained with.

    Without this an outdated torch-em surfaces as size mismatches from `load_state_dict`, which do
    not point at the dependency behind them.

    Args:
        model: The freshly built UniSAM2 model.
        initial_features: The decoder width read off the checkpoint.

    Raises:
        RuntimeError: If the built decoder is not `initial_features` wide.
    """
    # A stub or a custom module may have no 'out_conv'; this is a diagnostic, so it is skipped there.
    out_conv = getattr(model, "out_conv", None)
    if out_conv is None:
        return

    built_features = out_conv.weight.shape[1]
    if built_features == initial_features:
        return

    import torch_em
    raise RuntimeError(
        f"The UniSAM2 decoder was built {built_features} channels wide, but the checkpoint was trained "
        f"{initial_features} wide. The installed torch-em ({torch_em.__version__}) ignores the decoder "
        f"width micro-sam requests. Update it to {CONFIGURABLE_DECODER_WIDTH_VERSION} or later."
    )


class NoDecoderError(ValueError):
    """The checkpoint has no decoder, because the model was trained for interactive segmentation only."""

    def __init__(self, checkpoint_path):
        super().__init__(
            f"The checkpoint '{checkpoint_path}' has no decoder for automatic segmentation, because the model was "
            "trained for interactive segmentation only. Automatic segmentation is not available with it. "
            "Train the model with 'train_automatic' or with joint training to get a decoder."
        )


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


def get_unisam2_model(
    checkpoint_path, device=None, encoder=DEFAULT_BASE_MODEL, peft_kwargs=None, encoder_model_type=None
):
    """Load a UniSAM2 model for automatic segmentation from a checkpoint.

    Args:
        checkpoint_path: Path to the UniSAM2 checkpoint.
        device: The device to load the model onto.
        encoder: The SAM2 encoder to build the decoder on. Either the backbone name to build from
            scratch, e.g. 'hvit_t', or a prebuilt SAM2 image-encoder module to reuse (which avoids
            rebuilding / downloading the base backbone). Its weights are (re)defined by the checkpoint.
        peft_kwargs: The arguments for `PEFT_Sam2`. The function uses the saved arguments by default.
        encoder_model_type: The SAM2 model type for a prebuilt PEFT encoder. You must set this argument for modules.

    Returns:
        The UniSAM2 model in eval mode.

    Raises:
        NoDecoderError: If the checkpoint has no decoder, because it was trained for interactive segmentation only.
    """
    from micro_sam.v2.models.util import UniSAM2, read_unisam2_state

    # Captured before 'encoder' is reassigned to the built PEFT module below.
    resolved_model_type = encoder if isinstance(encoder, str) else encoder_model_type

    device = "cpu" if device is None else device
    state = load_checkpoint(checkpoint_path, map_location=device)
    model_state = read_unisam2_state(state)
    if model_state is None:
        raise NoDecoderError(checkpoint_path)

    if peft_kwargs is None and isinstance(state, dict) and state.get("peft_kwargs") is not None:
        from micro_sam.v2.models.peft_sam2 import PEFT_MODULES
        from micro_sam.models.peft import deserialize_peft_kwargs

        peft_kwargs = deserialize_peft_kwargs(state["peft_kwargs"], PEFT_MODULES)

    is_qlora = bool(peft_kwargs and peft_kwargs.get("quantize", False))
    # A prebuilt encoder with the PEFT layers of the checkpoint is reused, so that no base backbone is built.
    if peft_kwargs and not is_qlora and isinstance(encoder, torch.nn.Module):
        encoder_keys = {"encoder.inner." + k for k in encoder.state_dict()}
        if encoder_keys == {k for k in model_state if k.startswith("encoder.inner.")}:
            peft_kwargs = None
    if peft_kwargs:
        from micro_sam.v2.util import get_sam2_model
        from micro_sam.v2.models.peft_sam2 import PEFT_Sam2

        peft_kwargs = {k: v for k, v in peft_kwargs.items() if k != "quantize"}
        base_model_type = encoder if isinstance(encoder, str) else encoder_model_type
        if base_model_type is None:
            raise ValueError("Set 'encoder_model_type' when you pass a prebuilt PEFT encoder.")
        sam2_model = get_sam2_model(model_type=base_model_type, input_type="images", device=device)
        sam2_model = PEFT_Sam2(sam2_model, **peft_kwargs).sam
        encoder = sam2_model.image_encoder

    # Neither the decoder width nor the channel count is recorded in the checkpoint, so read both off 'out_conv'.
    output_channels, initial_features = model_state["out_conv.weight"].shape[:2]
    if output_channels != UNISAM2_OUTPUT_CHANNELS:
        raise ValueError(
            f"The decoder predicts {output_channels} channels, but only decoders with {UNISAM2_OUTPUT_CHANNELS} "
            "output channels (foreground, three directed distances, boundary) are supported."
        )

    model = UniSAM2(encoder=encoder, output_channels=output_channels, initial_features=initial_features, device=device)
    _check_decoder_width(model, initial_features)
    if peft_kwargs and is_qlora:
        model_state = _convert_automatic_qlora_state(model, model_state)
    model.load_state_dict(model_state)

    model.eval()
    model.model_type = resolved_model_type
    return model


def get_decoder(model_type, checkpoint=None, device=None, encoder=None):
    """Resolve and load the UniSAM2 decoder for a SAM2 model.

    The decoder is provided either by an explicit `checkpoint` or by a finetuned model with a
    registered decoder (e.g. 'hvit_t_cells'). Mirrors the micro-sam v1 `get_decoder`.
    If `checkpoint` has no decoder, the decoder file next to it is used, see `find_decoder_checkpoint`.

    Args:
        model_type: The SAM2 model. A finetuned model with a registered decoder, or a base backbone
            combined with `checkpoint`.
        checkpoint: Optional path to a decoder checkpoint to build the UniSAM2 decoder from. This can also be
            a joint checkpoint, or a model file with its decoder file next to it.
        device: The device to load the decoder onto.
        encoder: Optional prebuilt SAM2 image-encoder module to build the decoder on, reused instead
            of rebuilding the base backbone (its weights are redefined by the checkpoint's strict
            load). By default the base backbone name (first 6 chars of `model_type`) is used.

    Returns:
        The UniSAM2 decoder model.

    Raises:
        NoDecoderError: If `checkpoint` has no decoder and there is no decoder file next to it.
    """
    from micro_sam.v2.util import FINETUNED_MODELS, has_registered_decoder, _download_finetuned_sam2_model

    # Without a prebuilt encoder, build on the base backbone name, e.g. 'hvit_t_cells' -> 'hvit_t'.
    if encoder is None:
        encoder = model_type[:6]
    if checkpoint is not None:
        decoder_source = checkpoint
    elif model_type in FINETUNED_MODELS and has_registered_decoder(model_type):
        _, _, decoder_source = _download_finetuned_sam2_model(model_type)
    else:
        raise ValueError(
            f"Automatic segmentation with SAM2 requires a finetuned model with a registered decoder "
            f"or a decoder checkpoint. '{model_type}' provides neither."
        )

    def _load(source):
        return get_unisam2_model(source, device=device, encoder=encoder, encoder_model_type=model_type[:6])

    try:
        decoder = _load(decoder_source)
    except NoDecoderError:
        decoder_source = None if checkpoint is None else find_decoder_checkpoint(checkpoint)
        if decoder_source is None:
            raise
        decoder = _load(decoder_source)
    # The defaults are looked up by the family of the full name.
    decoder.model_type = model_type
    return decoder


def _resize_spatial(x: torch.Tensor, size: tuple) -> torch.Tensor:
    """Resize the trailing (Y, X) of a (B, C, Z, Y, X) tensor to `size`, leaving Z unchanged."""
    b, c, z, y, x_dim = x.shape
    x = x.permute(0, 2, 1, 3, 4).reshape(b * z, c, y, x_dim)
    x = torch.nn.functional.interpolate(x, size=tuple(size), mode="bilinear", align_corners=False)
    return x.reshape(b, z, c, size[0], size[1]).permute(0, 2, 1, 3, 4)


class ResizeLongestSideWrapper(torch.nn.Module):
    """Run UniSAM2 with resize-longest and bottom/right padding."""

    def __init__(self, model: torch.nn.Module, img_size: int) -> None:
        super().__init__()
        self.model = model
        self.img_size = img_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from micro_sam.v2.transforms.resize import resize_longest_side_and_pad_tensor

        spatial = x.shape[-2:]
        x, resized = resize_longest_side_and_pad_tensor(x, self.img_size)
        out = self.model(x)
        out = out[..., :resized[0], :resized[1]]
        return _resize_spatial(out, spatial)


@contextlib.contextmanager
def _bridge_halo_progress(pbar_update):
    """Bridge `predict_with_halo`'s internal per-block tqdm to an external `pbar_update` callback.

    `predict_with_halo` wraps its thread-pool map in a tqdm (a napari progress bar inside napari)
    that micro-sam cannot otherwise drive, so 3d/tiled auto-segmentation showed no real progress.
    This temporarily swaps that module-level tqdm for a thin iterator that fires `pbar_update` once
    per completed block. It is a no-op fallback if `pbar_update` is None.
    """
    if pbar_update is None:
        yield
        return

    import torch_em.util.prediction as prediction_module
    original_tqdm = prediction_module.tqdm

    class _ProgressBridge:
        def __init__(self, iterable=None, *args, **kwargs):
            self._iterable = iterable

        def __iter__(self):
            for item in self._iterable:
                yield item
                pbar_update(1)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def update(self, n=1):
            pbar_update(n)

        def set_description(self, *args, **kwargs):
            pass

        def close(self):
            pass

    prediction_module.tqdm = _ProgressBridge
    try:
        yield
    finally:
        prediction_module.tqdm = original_tqdm


def _n_blocks(spatial_shape, ndim, block_shape):
    """Number of blocks `predict_with_halo` iterates over, for a determinate progress total."""
    blocked = spatial_shape if ndim == 3 else (1, *spatial_shape)
    return int(np.prod([int(np.ceil(s / b)) for s, b in zip(blocked, block_shape)]))


def _block_shape_and_halo(spatial_shape, ndim, tile_shape, halo):
    """Compute the (z, y, x) block shape and halo for `predict_with_halo`.

    For 3d data a volume is always chunked along z - the default z block when `tile_shape` is None,
    or its own z entry when tiling is given, since a 3d `tile_shape` is always the full (z, y, x),
    never in-plane only. The model is trained on small z crops, so running every slice at once is
    both out-of-distribution and a memory blow-up (the cause of the 3d 'killed' reports). 2d data is
    a single (1, y, x) block.

    Args:
        spatial_shape: The spatial image shape, (Y, X) for 2d or (Z, Y, X) for 3d.
        ndim: The number of spatial dimensions (2 or 3).
        tile_shape: The tile shape, or None for no tiling. Always the full (z, y, x) for 3d data.
        halo: The tile halo, or None for no overlap.

    Returns:
        The (block_shape, block_halo) tuples in (z, y, x) order for `predict_with_halo`.
    """
    is_3d = ndim == 3
    if tile_shape is None and is_3d:
        n_slices = spatial_shape[0]
        z_block = min(DEFAULT_TILE_Z, n_slices)
        block_shape = (z_block, spatial_shape[1], spatial_shape[2])
        block_halo = (DEFAULT_HALO_Z if z_block < n_slices else 0, 0, 0)
    elif tile_shape is None:
        block_shape = (1, *spatial_shape)
        block_halo = (0, 0, 0)
    elif is_3d:
        if len(tile_shape) != 3:
            raise ValueError(f"A 3d tile_shape must have 3 entries (z, y, x), got {len(tile_shape)}.")
        block_shape = tuple(int(v) for v in tile_shape)
        block_halo = (0, 0, 0) if halo is None else tuple(int(v) for v in halo)
    else:
        block_shape = (1, *tile_shape)  # (1, y, x)
        block_halo = (0, *((0, 0) if halo is None else halo))
    return block_shape, block_halo


def _resolve_z_chunk(tile_shape, halo, n_slices: int) -> Tuple[int, int]:
    """Derive the (z_block, z_halo) a 3d decoder-from-embeddings job chunks z with.

    `tile_shape`/`halo` are None (fully automatic) or the full (z, y, x) / (z_halo, y_halo, x_halo);
    only the z entry matters here - the y, x entries are either not tiled, or the tiling already
    lives in the embeddings the job decodes from, so they cannot be changed at decode time.
    """
    if tile_shape is None:
        z_block = min(DEFAULT_TILE_Z, n_slices)
        return z_block, (DEFAULT_HALO_Z if z_block < n_slices else 0)
    if len(tile_shape) != 3:
        raise ValueError(f"A 3d tile_shape must have 3 entries (z, y, x), got {len(tile_shape)}.")
    return int(tile_shape[0]), (0 if halo is None else int(halo[0]))


class _StubEncoder(torch.nn.Module):
    """Encoder replacement that returns precomputed per-slice features in call order.

    For a single feature volume, `features` has shape (Z, C, H, W). Batched decoder inference uses
    (B, Z, C, H, W), in which case each encoder call returns the corresponding slice for all batch
    elements. This reproduces the encoder outputs expected by `UNETR3D.forward` without re-encoding.
    """

    def __init__(self, features: torch.Tensor, img_size: int = 1024) -> None:
        super().__init__()
        self.features = features
        self.img_size = img_size
        self._idx = 0

    def forward(self, x):  # noqa
        if self.features.ndim == 5:
            feature = self.features[:, self._idx]
        else:
            feature = self.features[self._idx:self._idx + 1]
        self._idx += 1
        return [feature]


def _decode_3d_feature_batch(model, features, original_size, device):
    """Decode precomputed feature volumes with shape (B, Z, C, H, W).

    Runs in the device precision (see `micro_sam.v2.util.autocast_dtype`). Predictions stay float32.
    """
    if features.ndim != 5:
        raise ValueError(f"Expected batched features with shape (B, Z, C, H, W), got {features.shape}.")
    device = features.device if device is None else torch.device(device)
    img_size = getattr(model.encoder, "img_size", 1024)
    real_encoder = model.encoder
    model.encoder = _StubEncoder(features, img_size)
    try:
        dummy = torch.zeros((features.shape[0], 3, features.shape[1], *original_size), device=device)
        with autocast(device):
            output = model(dummy)
    finally:
        model.encoder = real_encoder
    # Moved before casting: an fp32 copy on the device would cancel out what fp16 inference saves.
    return output.detach().cpu().float().numpy()


def _decode_3d_feature_block(model, feature, original_size, device):
    """Decode one precomputed feature volume with shape (Z, C, H, W)."""
    return _decode_3d_feature_batch(model, feature.unsqueeze(0), original_size, device)[0]


def _segment_from_predictions(prediction: np.ndarray, mode: str = "sparse", **kwargs) -> np.ndarray:
    """Convert UniSAM2 predictions into an instance segmentation.

    Args:
        prediction: The UniSAM2 predictions, shape (5, *spatial). Channel 0 is the foreground probability,
            channels 1-3 are the directed distances and channel 4 is the object boundary, which the sparse mode
            forwards as 'boundary'.
        mode: The segmentation mode. 'sparse' uses flow-based segmentation (LM data, 2d and 3d),
            'dense' uses multicut-based segmentation (EM data, 2d and 3d).
        kwargs: Additional parameters forwarded to the postprocessing function
            (`flow_instance_segmentation` for 'sparse', `run_multicut` for 'dense'). For 'dense', 'boundary_weight'
            mixes the predicted boundary into the boundary map, see `multicut_boundary_map`.

    Returns:
        The instance segmentation, uint32 array with the spatial shape of the prediction.
    """
    if prediction.shape[0] != UNISAM2_OUTPUT_CHANNELS:
        raise ValueError(
            f"Expected a UniSAM2 prediction with {UNISAM2_OUTPUT_CHANNELS} channels (foreground, three directed "
            f"distances, boundary), got {prediction.shape[0]}."
        )
    foreground = prediction[0]
    if mode == "dense":
        kwargs = dict(kwargs)
        boundary_map = multicut_boundary_map(foreground, prediction[4], kwargs.pop("boundary_weight", None))
        # Multicut uses the in-plane (y, x) distance channels.
        distances = np.stack([prediction[2], prediction[3]])
        # run_multicut takes a volume, so 2d data runs as a single slice, which has no z-edges.
        if boundary_map.ndim == 2:
            seg = run_multicut(boundary_map[None], distances[:, None], **kwargs)[0]
        else:
            seg = run_multicut(boundary_map, distances, **kwargs)
    else:
        seg = flow_instance_segmentation(foreground, prediction[1:4], boundary=prediction[4], **kwargs)
    return seg.astype("uint32")


class UniSAM2InstanceSegmentation(AutoSegBase):
    """Generates an instance segmentation with the UniSAM2 decoder (AIS).

    A concrete `AutoSegBase` (like `AutomaticMaskGenerationSegmenter`), but predicts the segmentation
    with the UniSAM2 decoder instead of grid prompts. All UniSAM2 inference is encapsulated here (the
    only way to run it). Use it as follows:
    ```python
    segmenter = UniSAM2InstanceSegmentation(model)
    segmenter.initialize(image, ndim=2)  # Run the UniSAM2 inference.
    masks = segmenter.generate(mode="sparse", foreground_threshold=0.6)  # Post-process.
    ```

    Args:
        model: The UniSAM2 model (see `get_unisam2_model` / `get_decoder`).
        device: The device the model lives on (used for the non-tiled 2d decoder).
        inference_device: The device intent used as the `devices=None` fallback. Defaults to the
            model device (single GPU); pass None to fan out over all visible GPUs, or a device / list.
    """

    _is_decoder_based = True
    _precompute_embeddings_in_frontend = True

    def __init__(
        self,
        model: torch.nn.Module,
        device: Optional[Union[str, torch.device]] = None,
        inference_device: Devices = USE_MODEL_DEVICE,
    ) -> None:
        self._model = model
        # 'model_type' can be unset on a manually assembled module; the postprocessing defaults need
        # a concrete backbone to look up, so fall back to the single-source default rather than None.
        self._model_type = getattr(model, "model_type", None) or DEFAULT_BASE_MODEL
        self._device = device
        self._inference_device = device if inference_device is USE_MODEL_DEVICE else inference_device
        self._prediction = None
        self._is_initialized = False

    def _inference_devices(self, devices: Devices) -> Devices:
        """Resolve the inference devices, falling back to the configured device intent."""
        return devices if devices is not None else self._inference_device

    def _run_full_inference(
        self, raw, ndim, tile_shape=None, halo=None, pbar_init=None, pbar_update=None,
        batch_size=None, devices: Devices = None, num_prefetch_workers=4, num_write_workers=2,
        normalization=None,
    ):
        """Run queued, batched UniSAM2 encoder and decoder inference.

        Tiled reads and preprocessing, GPU inference, and output writes overlap through the torch-em
        prediction pipeline. If `batch_size` is None, candidate sizes are benchmarked and a
        throughput-efficient batch is selected independently on every CUDA device. `normalization`
        overrides the per-block input normalization, which defaults to the 2nd / 98th percentile.

        `raw` is grayscale, (Y, X) or (Z, Y, X), or has a trailing axis of 3 channels, (Y, X, 3) or (Z, Y, X, 3).
        A grayscale input is repeated into the 3 encoder channels. The channels of a 3-channel input are passed on
        as they are, each normalized on its own, as in training (e.g. TissueNet: membrane, nucleus, zeros).
        """
        from torch_em.util.prediction import predict_with_halo_pipelined
        from micro_sam.v2.normalization import normalize_raw
        from micro_sam.v2.batched_inference import (
            _compute_auto_batch_sizes, _prepare_models, _release_model_replicas, _resolve_devices,
        )

        def _normalize(crop):
            if normalization is None:
                return normalize_raw(crop, axis=(-2, -1))
            return normalization(crop)

        def _preprocess(crop):
            # The crop is channels-first: one grayscale channel, repeated for the encoder, or three channels.
            normalized = _normalize(crop)
            return normalized if normalized.shape[0] == 3 else np.concatenate([normalized] * 3, axis=0)

        def _predict(this_model, inputs):
            # The pipeline writes numpy blocks, which have no bfloat16.
            with autocast(inputs.device):
                return to_float32(this_model(inputs))

        def _predict_probe(this_model, inputs):
            return _predict(this_model, inputs.clamp(0.0, 1.0))

        is_3d = ndim == 3
        if raw.ndim == ndim + 1:
            if raw.shape[-1] != 3:
                raise ValueError(
                    f"Expected a trailing axis of 3 channels for a {ndim}d input with channels, got shape {raw.shape}."
                )
            input_ = np.moveaxis(raw, -1, 0).astype("float32")
        elif raw.ndim == ndim:
            input_ = raw[np.newaxis].astype("float32")
        else:
            raise ValueError(f"Expected a {ndim}d input with an optional trailing channel axis, got shape {raw.shape}.")
        spatial_shape = tuple(input_.shape[1:])
        block_shape, block_halo = _block_shape_and_halo(spatial_shape, ndim, tile_shape, halo)
        n_blocks = _n_blocks(spatial_shape, ndim, block_shape)
        if pbar_init is not None:
            desc = "Automatic segmentation (volume)" if is_3d else "Automatic segmentation"
            pbar_init(n_blocks, desc)

        if is_3d:
            output = np.zeros((UNISAM2_OUTPUT_CHANNELS, *spatial_shape), dtype="float32")
        else:
            input_ = input_[:, np.newaxis]
            output = np.zeros((UNISAM2_OUTPUT_CHANNELS, 1, *spatial_shape), dtype="float32")

        img_size = getattr(getattr(self._model, "encoder", None), "img_size", 1024)
        resize_model = ResizeLongestSideWrapper(self._model, img_size)
        resolved_devices = _resolve_devices(resize_model, self._inference_devices(devices))

        if batch_size is None:
            model_devices = _prepare_models(resize_model, resolved_devices)
            patch_shape = tuple(block + 2 * overlap for block, overlap in zip(block_shape, block_halo))
            try:
                batch_sizes = _compute_auto_batch_sizes(
                    model_devices=model_devices,
                    n_jobs=n_blocks,
                    patch_shape=patch_shape,
                    in_channels=3,
                    # The synthetic input bypasses `_preprocess`, so clamp it into the asserted range.
                    prediction_function=_predict_probe,
                )
                batch_size = min(batch_sizes)
            finally:
                _release_model_replicas(model_devices)
        elif int(batch_size) < 1:
            raise ValueError(f"batch_size must be positive or None, got {batch_size}.")

        with _bridge_halo_progress(pbar_update):
            output = predict_with_halo_pipelined(
                input_=input_,
                model=resize_model,
                block_shape=block_shape,
                halo=block_halo,
                preprocess=_preprocess,
                prediction_function=_predict,
                gpu_ids=resolved_devices,
                output=output,
                with_channels=True,
                batch_size=int(batch_size),
                num_prefetch_workers=num_prefetch_workers,
                num_write_workers=num_write_workers,
                disable_tqdm=pbar_update is not None,
            )
        if not is_3d:
            output = output[:, 0]
        return output

    @torch.no_grad()
    def _run_decoder_2d(self, image_embeddings):
        """Run only the UniSAM2 decoder on precomputed 2d image embeddings (no encoder pass).

        Reuses resize-longest 2d embeddings produced by `precompute_image_embeddings`. Returns the
        predictions stacked along the channel axis, shape (5, Y, X).
        """
        features = np.asarray(image_embeddings["features"])
        # A slice of 3d embeddings keeps a singleton batch axis: (1, 1, C, h, w) rather than (1, C, h, w).
        if features.ndim == 5 and features.shape[1] == 1:
            features = features[:, 0]
        if features.ndim != 4:
            raise ValueError(
                f"Decoder-from-embeddings requires 2d image embeddings (features with ndim 4), got {features.ndim}."
            )
        feature = torch.as_tensor(features, device=self._device).float()
        original_size = tuple(int(s) for s in np.array(image_embeddings["original_size"]).reshape(-1)[:2])

        output = _decode_3d_feature_batch(self._model, feature.unsqueeze(1), original_size, self._device)
        return output[0, :, 0]

    @torch.no_grad()
    def _run_decoder_3d(
        self, image_embeddings, z_block=None, z_halo=None, pbar_init=None, pbar_update=None,
        batch_size=None, devices: Devices = None, num_prefetch_workers=4, num_write_workers=2,
    ):
        """Decode queued z blocks from precomputed 3d embeddings."""
        from micro_sam.v2.batched_inference import _decode_volume_embeddings

        return _decode_volume_embeddings(
            model=self._model,
            image_embeddings=image_embeddings,
            z_block=z_block,
            z_halo=z_halo,
            pbar_init=pbar_init,
            pbar_update=pbar_update,
            batch_size=batch_size,
            devices=self._inference_devices(devices),
            num_prefetch_workers=num_prefetch_workers,
            num_write_workers=num_write_workers,
        )

    @torch.no_grad()
    def initialize(
        self,
        image: np.ndarray,
        ndim: int,
        image_embeddings: Optional[dict] = None,
        i: Optional[int] = None,
        tile_shape: Optional[tuple] = None,
        halo: Optional[tuple] = None,
        pbar_init: Optional[callable] = None,
        pbar_update: Optional[callable] = None,
        batch_size: Optional[int] = 1,
        devices: Devices = None,
        num_prefetch_workers: int = 4,
        num_write_workers: int = 2,
        normalization: Optional[callable] = None,
    ) -> None:
        """Run the UniSAM2 inference and store foreground and distance predictions.

        Args:
            image: The input image, shape (Y, X) for 2d or (Z, Y, X) for 3d, optionally with a trailing axis of
                3 channels that are passed to the encoder as they are (see `_run_full_inference`).
            ndim: The number of spatial dimensions (2 or 3).
            image_embeddings: Optional precomputed image embeddings. If given, only the decoder runs.
            i: Index for the image data. Unused here, kept for interface compatibility.
            tile_shape: Unused for a 2d segmenter. For a 3d one, this segmenter is not itself tiled,
                but a volume is still chunked along z for memory - None for the default z chunk, or
                the full (z, y, x) to set it explicitly (the y, x entries are ignored: there is no
                in-plane tiling here).
            halo: Unused for a 2d segmenter; for a 3d one, matches `tile_shape` - only its z entry is
                used, as the halo of the z chunk above.
            normalization: Overrides the input normalization, which defaults to the 2nd / 98th percentile.
            pbar_init: Callback to initialize an external progress bar.
            pbar_update: Callback to update an external progress bar.
            batch_size: The batch size used when running inference for multiple z-blocks and / or tiles.
                Defaults to one; pass None for throughput-based automatic selection.
            devices: Inference device or devices. None uses all visible GPUs when the model is on CUDA.
            num_prefetch_workers: Number of input reading and preprocessing threads.
            num_write_workers: Number of output writing threads.
        """
        if image_embeddings is not None and ndim == 3:
            n_slices = int(image_embeddings["features"].shape[0])
            z_block, z_halo = _resolve_z_chunk(tile_shape, halo, n_slices)
            self._prediction = self._run_decoder_3d(
                image_embeddings,
                z_block=z_block,
                z_halo=z_halo,
                pbar_init=pbar_init,
                pbar_update=pbar_update,
                batch_size=batch_size,
                devices=devices,
                num_prefetch_workers=num_prefetch_workers,
                num_write_workers=num_write_workers,
            )
        elif image_embeddings is not None:
            if pbar_init is not None:
                pbar_init(1, "Automatic segmentation")
            self._prediction = self._run_decoder_2d(image_embeddings)
            if pbar_update is not None:
                pbar_update(1)
        else:
            self._prediction = self._run_full_inference(
                image,
                ndim,
                pbar_init=pbar_init,
                pbar_update=pbar_update,
                batch_size=batch_size,
                devices=devices,
                num_prefetch_workers=num_prefetch_workers,
                num_write_workers=num_write_workers,
                normalization=normalization,
            )
        self._is_initialized = True

    def generate(self, mode: str = "sparse", **kwargs) -> np.ndarray:
        """Convert the stored predictions into an instance segmentation.

        Args:
            mode: The segmentation mode, 'sparse' (flow) or 'dense' (multicut).
            kwargs: Additional parameters forwarded to the postprocessing.

        Returns:
            The instance segmentation, uint32 array.
        """
        if not self._is_initialized:
            raise RuntimeError("The segmenter has not been initialized. Call 'initialize' first.")
        kwargs.setdefault("model_type", self._model_type)
        return _segment_from_predictions(self._prediction, mode=mode, **kwargs)

    def get_state(self) -> dict:
        """Return the cached decoder predictions so they can be serialized and later restored.

        The state holds the (5, *spatial) foreground, directed-distance and boundary predictions. Restore it
        with `set_state` to skip the expensive decoder inference in `initialize`. It is independent
        of the post-processing parameters (those are applied in `generate`), so it is always reusable.
        """
        if not self._is_initialized:
            raise RuntimeError("Cannot get the state before you initialize the segmenter.")
        return {"prediction": self._prediction}

    def set_state(self, state: dict) -> None:
        """Restore the state produced by `get_state`, marking the segmenter initialized."""
        self._prediction = np.asarray(state["prediction"])
        self._is_initialized = True

    def clear_state(self) -> None:
        """Clear the cached decoder predictions."""
        self._prediction = None
        self._is_initialized = False


class TiledUniSAM2InstanceSegmentation(UniSAM2InstanceSegmentation):
    """Generates a tiled instance segmentation with the UniSAM2 decoder (AIS).

    Like `UniSAM2InstanceSegmentation`, but the model inference is tiled in-plane (xy) with a halo,
    and for a volume also chunked along z (see `initialize`).

    Args:
        model: The UniSAM2 model (see `get_unisam2_model` / `get_decoder`).
        device: The device to run inference on.
    """

    @torch.no_grad()
    def _run_decoder_tiled_2d(
        self, image_embeddings, pbar_init=None, pbar_update=None,
        batch_size=None, devices: Devices = None, num_prefetch_workers=4, num_write_workers=2,
    ):
        """Decode and stitch queued 2d embedding tiles."""
        from micro_sam.v2.batched_inference import _decode_tiled_2d_embeddings

        return _decode_tiled_2d_embeddings(
            model=self._model,
            image_embeddings=image_embeddings,
            pbar_init=pbar_init,
            pbar_update=pbar_update,
            batch_size=batch_size,
            devices=self._inference_devices(devices),
            num_prefetch_workers=num_prefetch_workers,
            num_write_workers=num_write_workers,
        )

    @torch.no_grad()
    def _run_decoder_tiled_3d(
        self, image_embeddings, pbar_init=None, pbar_update=None, z_block=None, z_halo=None,
        batch_size=None, devices: Devices = None, num_prefetch_workers=4, num_write_workers=2,
    ):
        """Decode batches spanning tile columns and z blocks, then stitch them."""
        from micro_sam.v2.batched_inference import _decode_tiled_3d_embeddings

        return _decode_tiled_3d_embeddings(
            model=self._model,
            image_embeddings=image_embeddings,
            pbar_init=pbar_init,
            pbar_update=pbar_update,
            z_block=z_block,
            z_halo=z_halo,
            batch_size=batch_size,
            devices=self._inference_devices(devices),
            num_prefetch_workers=num_prefetch_workers,
            num_write_workers=num_write_workers,
        )

    @torch.no_grad()
    def _run_decoder_tiled_3d_slice(
        self, image_embeddings, i, pbar_init=None, pbar_update=None,
        batch_size=None, devices: Devices = None, num_prefetch_workers=4, num_write_workers=2,
    ):
        """Decode one volume slice across all embedding tiles in batches."""
        from micro_sam.v2.batched_inference import _decode_tiled_3d_slice

        return _decode_tiled_3d_slice(
            model=self._model,
            image_embeddings=image_embeddings,
            index=i,
            pbar_init=pbar_init,
            pbar_update=pbar_update,
            batch_size=batch_size,
            devices=self._inference_devices(devices),
            num_prefetch_workers=num_prefetch_workers,
            num_write_workers=num_write_workers,
        )

    @torch.no_grad()
    def initialize(
        self,
        image: np.ndarray,
        ndim: int,
        tile_shape: Optional[tuple] = None,
        halo: Optional[tuple] = None,
        image_embeddings: Optional[dict] = None,
        i: Optional[int] = None,
        pbar_init: Optional[callable] = None,
        pbar_update: Optional[callable] = None,
        batch_size: Optional[int] = 1,
        devices: Devices = None,
        num_prefetch_workers: int = 4,
        num_write_workers: int = 2,
        normalization: Optional[callable] = None,
    ) -> None:
        """Run tiled UniSAM2 inference and store foreground and distance predictions.

        `tile_shape`/`halo` are in-plane (y, x) for an image. For a volume they are always the full
        (z, y, x) / (z_halo, y_halo, x_halo): a volume is tiled in-plane and chunked along z, and
        `tile_shape`'s z entry sets that chunk (None keeps the library default). When precomputed
        `image_embeddings` are given, only the z entry is used - the in-plane tiling was fixed when
        the embeddings were computed and cannot change at decode time.

        `batch_size=None` benchmarks candidate sizes and selects a throughput-efficient batch
        independently on each selected CUDA device.
        Reads and preprocessing are queued through `num_prefetch_workers`, output writes through
        `num_write_workers`. `normalization` overrides the per-tile input normalization, which
        defaults to the 2nd / 98th percentile.
        """
        decoder_kwargs = {
            "pbar_init": pbar_init,
            "pbar_update": pbar_update,
            "batch_size": batch_size,
            "devices": devices,
            "num_prefetch_workers": num_prefetch_workers,
            "num_write_workers": num_write_workers,
        }
        if image_embeddings is not None and ndim == 2 and "fpn" in image_embeddings and i is not None:
            self._prediction = self._run_decoder_tiled_3d_slice(
                image_embeddings, i, **decoder_kwargs,
            )
        elif image_embeddings is not None and ndim == 3:
            n_slices = int(np.asarray(image_embeddings["features"].attrs["shape"])[0])
            z_block, z_halo = _resolve_z_chunk(tile_shape, halo, n_slices)
            self._prediction = self._run_decoder_tiled_3d(
                image_embeddings, z_block=z_block, z_halo=z_halo, **decoder_kwargs,
            )
        elif image_embeddings is not None and ndim == 2:
            self._prediction = self._run_decoder_tiled_2d(image_embeddings, **decoder_kwargs)
        else:
            self._prediction = self._run_full_inference(
                image,
                ndim,
                tile_shape=tile_shape,
                halo=halo,
                pbar_init=pbar_init,
                pbar_update=pbar_update,
                batch_size=batch_size,
                devices=devices,
                num_prefetch_workers=num_prefetch_workers,
                num_write_workers=num_write_workers,
                normalization=normalization,
            )
        self._is_initialized = True


def get_unisam2_segmentation_generator(
    model: torch.nn.Module,
    is_tiled: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    inference_device: Devices = USE_MODEL_DEVICE,
) -> UniSAM2InstanceSegmentation:
    """Get the UniSAM2 decoder-based (AIS) instance segmentation generator.

    Args:
        model: The UniSAM2 model.
        is_tiled: Whether to use tiled inference.
        device: The device the model lives on.
        inference_device: The `devices=None` fallback (see `UniSAM2InstanceSegmentation`).

    Returns:
        The instance segmentation generator, either `TiledUniSAM2InstanceSegmentation` (if tiled)
        or `UniSAM2InstanceSegmentation`.
    """
    cls = TiledUniSAM2InstanceSegmentation if is_tiled else UniSAM2InstanceSegmentation
    return cls(model, device=device, inference_device=inference_device)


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
        decoder: The UniSAM2 decoder model, required for the 'ais' and 'apg' modes.
        is_tiled: Whether to use the tiled segmenter.
        segmentation_mode: One of 'amg', 'ais' or 'apg'. By default 'ais' is used if a decoder is
            given, otherwise 'amg'.
        device: The device the model lives on ('ais' and 'apg' only).
        inference_device: The `devices=None` fallback ('ais' and 'apg' only, see
            `UniSAM2InstanceSegmentation`).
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
    config = getattr(segmenter, "_generator_config", None)
    if config is None or bool(config["is_tiled"]) == bool(is_tiled):
        return segmenter

    counterpart = getattr(segmenter, "_retiled_counterpart", None)
    if counterpart is None:
        counterpart = get_instance_segmentation_generator(**{**config, "is_tiled": is_tiled})
        segmenter._retiled_counterpart = counterpart
        counterpart._retiled_counterpart = segmenter
    return counterpart


def _build_instance_segmentation_generator(
    model, decoder, is_tiled, segmentation_mode, device, inference_device, ndim, **kwargs
):
    """Build the generator for one engine and tiling; see `get_instance_segmentation_generator`."""
    if segmentation_mode.lower() == "amg":
        if model is None:
            raise ValueError("The 'amg' segmentation mode requires a SAM2 'model'.")
        return get_amg_segmenter(model, is_tiled=is_tiled, **kwargs)
    elif segmentation_mode.lower() == "ais":
        if decoder is None:
            raise ValueError("The 'ais' segmentation mode requires a UniSAM2 'decoder'.")
        return get_unisam2_segmentation_generator(
            decoder, is_tiled=is_tiled, device=device, inference_device=inference_device,
        )
    elif segmentation_mode.lower() == "apg":
        # Imported here because the APG module builds on this one.
        from micro_sam.v2.automatic_prompt_generation import (
            AutomaticPromptGenerator, TiledAutomaticPromptGenerator,
        )
        from micro_sam.v2.util import get_sam2_image_predictor

        if decoder is None:
            raise ValueError("The 'apg' segmentation mode requires a UniSAM2 'decoder'.")
        if model is None:
            raise ValueError(
                "The 'apg' segmentation mode requires a SAM2 'model', which it prompts to turn the "
                "decoder's candidates into masks."
            )
        if ndim == 3:
            # A volume is prompted through the video predictor, which propagates its prompts.
            cls = TiledAutomaticPromptGenerator if is_tiled else AutomaticPromptGenerator
            return cls(decoder, model, device=device, inference_device=inference_device, **kwargs)
        cls = TiledAutomaticPromptGenerator if is_tiled else AutomaticPromptGenerator
        return cls(
            decoder, get_sam2_image_predictor(model), device=device, inference_device=inference_device, **kwargs,
        )
    else:
        raise ValueError(
            f"Invalid segmentation_mode: {segmentation_mode}. Choose 'amg', 'ais' or 'apg'."
        )
