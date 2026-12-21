"""Automated instance segmentation functionality.
The classes implemented here extend the automatic instance segmentation from Segment Anything:
https://computational-cell-analytics.github.io/micro-sam/micro_sam.html
"""

import os
import shutil
import tempfile
import warnings
from copy import deepcopy
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Dict, Literal, List, Optional, Tuple, Union

import zarr
import numpy as np

from skimage.measure import regionprops
from skimage.segmentation import find_boundaries

import torch
from torchvision.ops.boxes import batched_nms, box_area

import segment_anything.utils.amg as amg_utils
from segment_anything.predictor import SamPredictor

import elf.parallel as parallel_impl
from elf.parallel.filters import apply_filter
from elf.wrapper.generic import ThresholdWrapper
from elf.wrapper.base import MultiTransformationWrapper

from torch_em.model import UNETR
from torch_em.util.segmentation import watershed_from_center_and_boundary_distances

from bioimage_cpp.utils import Blocking
from bioimage_cpp import filters as filter_impl

from .. import util
from ..util import AutoSegBase
from .._vendored import batched_mask_to_box, mask_to_rle_pytorch
from .inference import batched_inference, batched_tiled_inference
from .util import get_sam_model, precompute_image_embeddings, set_precomputed

# We may change this to 'apg' in version 1.8.
DEFAULT_SEGMENTATION_MODE_WITH_DECODER = "ais"

#
# Utility Functionality
#


class _FakeInput:
    def __init__(self, shape):
        self.shape = shape

    def __getitem__(self, index):
        block_shape = tuple(ind.stop - ind.start for ind in index)
        return np.zeros(block_shape, dtype="float32")


#
# Classes for automatic instance segmentation
#


class AMGBase(AutoSegBase):
    """Base class for the grid-based (AMG) automatic mask generators."""
    def __init__(self):
        # the state that has to be computed by the 'initialize' method of the child classes
        self._is_initialized = False
        self._crop_list = None
        self._crop_boxes = None
        self._original_size = None

    @property
    def crop_list(self):
        """The list of mask data after initialization.
        """
        return self._crop_list

    @property
    def crop_boxes(self):
        """The list of crop boxes.
        """
        return self._crop_boxes

    @property
    def original_size(self):
        """The original image size.
        """
        return self._original_size

    def _postprocess_batch(
        self,
        data,
        crop_box,
        original_size,
        pred_iou_thresh,
        stability_score_thresh,
        box_nms_thresh,
    ):
        orig_h, orig_w = original_size

        # filter by predicted IoU
        if pred_iou_thresh > 0.0:
            keep_mask = data["iou_preds"] > pred_iou_thresh
            data.filter(keep_mask)

        # filter by stability score
        if stability_score_thresh > 0.0:
            keep_mask = data["stability_score"] >= stability_score_thresh
            data.filter(keep_mask)

        # filter boxes that touch crop boundaries
        keep_mask = ~amg_utils.is_box_near_crop_edge(data["boxes"], crop_box, [0, 0, orig_w, orig_h])
        if not torch.all(keep_mask):
            data.filter(keep_mask)

        # remove duplicates within this crop.
        keep_by_nms = batched_nms(
            data["boxes"].float(),
            data["iou_preds"],
            torch.zeros_like(data["boxes"][:, 0]),  # categories
            iou_threshold=box_nms_thresh,
        )
        data.filter(keep_by_nms)

        # return to the original image frame
        data["boxes"] = amg_utils.uncrop_boxes_xyxy(data["boxes"], crop_box)
        data["crop_boxes"] = torch.tensor([crop_box for _ in range(len(data["rles"]))])
        # the data from embedding based segmentation doesn't have the points
        # so we skip if the corresponding key can't be found
        try:
            data["points"] = amg_utils.uncrop_points(data["points"], crop_box)
        except KeyError:
            pass

        return data

    def _postprocess_small_regions(self, mask_data, min_area, nms_thresh):

        if len(mask_data["rles"]) == 0:
            return mask_data

        # filter small disconnected regions and holes
        new_masks = []
        scores = []
        for rle in mask_data["rles"]:
            mask = amg_utils.rle_to_mask(rle)

            mask, changed = amg_utils.remove_small_regions(mask, min_area, mode="holes")
            unchanged = not changed
            mask, changed = amg_utils.remove_small_regions(mask, min_area, mode="islands")
            unchanged = unchanged and not changed

            new_masks.append(torch.as_tensor(mask, dtype=torch.int).unsqueeze(0))
            # give score=0 to changed masks and score=1 to unchanged masks
            # so NMS will prefer ones that didn't need postprocessing
            scores.append(float(unchanged))

        # recalculate boxes and remove any new duplicates
        masks = torch.cat(new_masks, dim=0)
        boxes = batched_mask_to_box(masks.to(torch.bool))  # Casting this to boolean as we work with one-hot labels.
        keep_by_nms = batched_nms(
            boxes.float(),
            torch.as_tensor(scores, dtype=torch.float),
            torch.zeros_like(boxes[:, 0]),  # categories
            iou_threshold=nms_thresh,
        )

        # only recalculate RLEs for masks that have changed
        for i_mask in keep_by_nms:
            if scores[i_mask] == 0.0:
                mask_torch = masks[i_mask].unsqueeze(0)
                # mask_data["rles"][i_mask] = amg_utils.mask_to_rle_pytorch(mask_torch)[0]
                mask_data["rles"][i_mask] = mask_to_rle_pytorch(mask_torch)[0]
                mask_data["boxes"][i_mask] = boxes[i_mask]  # update res directly
        mask_data.filter(keep_by_nms)

        return mask_data

    def _postprocess_masks(self, mask_data, min_mask_region_area, box_nms_thresh, crop_nms_thresh, output_mode):
        # filter small disconnected regions and holes in masks
        if min_mask_region_area > 0:
            mask_data = self._postprocess_small_regions(
                mask_data,
                min_mask_region_area,
                max(box_nms_thresh, crop_nms_thresh),
            )

        # encode masks
        if output_mode == "coco_rle":
            mask_data["segmentations"] = [amg_utils.coco_encode_rle(rle) for rle in mask_data["rles"]]
        # We require the binary mask output for creating the instance-seg output.
        elif output_mode in ("binary_mask", "instance_segmentation"):
            mask_data["segmentations"] = [amg_utils.rle_to_mask(rle) for rle in mask_data["rles"]]
        elif output_mode == "rle":
            mask_data["segmentations"] = mask_data["rles"]
        else:
            raise ValueError(f"Invalid output mode {output_mode}.")

        # write mask records
        curr_anns = []
        for idx in range(len(mask_data["segmentations"])):
            ann = {
                "segmentation": mask_data["segmentations"][idx],
                "area": amg_utils.area_from_rle(mask_data["rles"][idx]),
                "bbox": amg_utils.box_xyxy_to_xywh(mask_data["boxes"][idx]).tolist(),
                "predicted_iou": mask_data["iou_preds"][idx].item(),
                "stability_score": mask_data["stability_score"][idx].item(),
                "crop_box": amg_utils.box_xyxy_to_xywh(mask_data["crop_boxes"][idx]).tolist(),
            }
            # the data from embedding based segmentation doesn't have the points
            # so we skip if the corresponding key can't be found
            try:
                ann["point_coords"] = [mask_data["points"][idx].tolist()]
            except KeyError:
                pass
            curr_anns.append(ann)

        return curr_anns

    def _to_mask_data(self, masks, iou_preds, crop_box, original_size, points=None):
        orig_h, orig_w = original_size

        # serialize predictions and store in MaskData
        data = amg_utils.MaskData(masks=masks.flatten(0, 1), iou_preds=iou_preds.flatten(0, 1))
        if points is not None:
            data["points"] = torch.as_tensor(points.repeat(masks.shape[1], axis=0), dtype=torch.float)

        del masks

        # calculate the stability scores
        data["stability_score"] = amg_utils.calculate_stability_score(
            data["masks"], self._predictor.model.mask_threshold, self._stability_score_offset
        )

        # threshold masks and calculate boxes
        data["masks"] = data["masks"] > self._predictor.model.mask_threshold
        data["masks"] = data["masks"].type(torch.bool)
        data["boxes"] = batched_mask_to_box(data["masks"])

        # compress to RLE
        data["masks"] = amg_utils.uncrop_masks(data["masks"], crop_box, orig_h, orig_w)
        # data["rles"] = amg_utils.mask_to_rle_pytorch(data["masks"])
        data["rles"] = mask_to_rle_pytorch(data["masks"])
        del data["masks"]

        return data

    def get_state(self) -> Dict[str, Any]:
        """Get the initialized state of the mask generator.

        Returns:
            State of the mask generator.
        """
        if not self.is_initialized:
            raise RuntimeError("The state has not been computed yet. Call initialize first.")

        return {"crop_list": self.crop_list, "crop_boxes": self.crop_boxes, "original_size": self.original_size}

    def set_state(self, state: Dict[str, Any]) -> None:
        """Set the state of the mask generator.

        Args:
            state: The state of the mask generator, e.g. from serialized state.
        """
        self._crop_list = state["crop_list"]
        self._crop_boxes = state["crop_boxes"]
        self._original_size = state["original_size"]
        self._is_initialized = True

    def clear_state(self):
        """Clear the state of the mask generator.
        """
        self._crop_list = None
        self._crop_boxes = None
        self._original_size = None
        self._is_initialized = False


class AutomaticMaskGenerator(AMGBase):
    """Generates an instance segmentation without prompts, using a point grid.

    This class implements the same logic as
    https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/automatic_mask_generator.py
    It decouples the computationally expensive steps of generating masks from the cheap post-processing operation
    to filter these masks to enable grid search and interactively changing the post-processing.

    Use this class as follows:
    ```python
    amg = AutomaticMaskGenerator(predictor)
    amg.initialize(image)  # Initialize the masks, this takes care of all expensive computations.
    masks = amg.generate(pred_iou_thresh=0.8)  # Generate the masks. This is fast and enables testing parameters
    ```

    Args:
        predictor: The segment anything predictor.
        points_per_side: The number of points to be sampled along one side of the image.
            If None, `point_grids` must provide explicit point sampling. By default, set to '32'.
        points_per_batch: The number of points run simultaneously by the model.
            Higher numbers may be faster but use more GPU memory.
            By default, selects '64' for all devices except 'mps' (selects '16' for performance reasons).
        crop_n_layers: If >0, the mask prediction will be run again on crops of the image.
            By default, set to '0'.
        crop_overlap_ratio: Sets the degree to which crops overlap. By default, set to '512 / 1500'.
        crop_n_points_downscale_factor: How the number of points is downsampled when predicting with crops.
            By default, set to '1'.
        point_grids: A list over explicit grids of points used for sampling masks.
            Normalized to [0, 1] with respect to the image coordinate system.
        stability_score_offset: The amount to shift the cutoff when calculating the stability score.
            By default, set to '1.0'.
    """
    def __init__(
        self,
        predictor: SamPredictor,
        points_per_side: Optional[int] = 32,
        points_per_batch: Optional[int] = None,
        crop_n_layers: int = 0,
        crop_overlap_ratio: float = 512 / 1500,
        crop_n_points_downscale_factor: int = 1,
        point_grids: Optional[List[np.ndarray]] = None,
        stability_score_offset: float = 1.0,
    ):
        super().__init__()

        if points_per_side is not None:
            self.point_grids = amg_utils.build_all_layer_point_grids(
                points_per_side, crop_n_layers, crop_n_points_downscale_factor,
            )
        elif point_grids is not None:
            self.point_grids = point_grids
        else:
            raise ValueError("Can't have both points_per_side and point_grid be None or not None.")

        self._predictor = predictor
        self._points_per_side = points_per_side

        # we set the points per batch to 16 for mps for performance reasons
        # and otherwise keep them at the default of 64
        if points_per_batch is None:
            points_per_batch = 16 if util.device_type(predictor.device) == "mps" else 64
        self._points_per_batch = points_per_batch

        self._crop_n_layers = crop_n_layers
        self._crop_overlap_ratio = crop_overlap_ratio
        self._crop_n_points_downscale_factor = crop_n_points_downscale_factor
        self._stability_score_offset = stability_score_offset

    def _process_batch(self, points, im_size, crop_box, original_size):
        # run model on this batch
        transformed_points = self._predictor.transform.apply_coords(points, im_size)
        in_points = torch.as_tensor(transformed_points, device=self._predictor.device, dtype=torch.float)
        in_labels = torch.ones(in_points.shape[0], dtype=torch.int, device=in_points.device)
        masks, iou_preds, _ = self._predictor.predict_torch(
            point_coords=in_points[:, None, :],
            point_labels=in_labels[:, None],
            multimask_output=True,
            return_logits=True,
        )
        data = self._to_mask_data(masks, iou_preds, crop_box, original_size, points=points)
        del masks
        return data

    def _process_crop(self, image, crop_box, crop_layer_idx, precomputed_embeddings, pbar_init=None, pbar_update=None):
        # Crop the image and calculate embeddings.
        x0, y0, x1, y1 = crop_box
        cropped_im = image[y0:y1, x0:x1, :]
        cropped_im_size = cropped_im.shape[:2]

        if not precomputed_embeddings:
            self._predictor.set_image(cropped_im)

        # Get the points for this crop.
        points_scale = np.array(cropped_im_size)[None, ::-1]
        points_for_image = self.point_grids[crop_layer_idx] * points_scale

        # Generate masks for this crop in batches.
        data = amg_utils.MaskData()
        n_batches = len(points_for_image) // self._points_per_batch +\
            int(len(points_for_image) % self._points_per_batch != 0)
        if pbar_init is not None:
            pbar_init(n_batches, "Predict masks for point grid prompts")

        for (points,) in amg_utils.batch_iterator(self._points_per_batch, points_for_image):
            batch_data = self._process_batch(points, cropped_im_size, crop_box, self.original_size)
            data.cat(batch_data)
            del batch_data
            if pbar_update is not None:
                pbar_update(1)

        if not precomputed_embeddings:
            self._predictor.reset_image()

        return data

    @torch.no_grad()
    def initialize(
        self,
        image: np.ndarray,
        image_embeddings: Optional[util.ImageEmbeddings] = None,
        i: Optional[int] = None,
        verbose: bool = False,
        pbar_init: Optional[callable] = None,
        pbar_update: Optional[callable] = None,
    ) -> None:
        """Initialize image embeddings and masks for an image.

        Args:
            image: The input image, volume or timeseries.
            image_embeddings: Optional precomputed image embeddings.
                See `precompute_image_embeddings` for details.
            i: Index for the image data. Required if `image` has three spatial dimensions
                or a time dimension and two spatial dimensions.
            verbose: Whether to print computation progress. By default, set to 'False'.
            pbar_init: Callback to initialize an external progress bar. Must accept number of steps and description.
                Can be used together with pbar_update to handle napari progress bar in other thread.
                To enable using this function within a threadworker.
            pbar_update: Callback to update an external progress bar.
        """
        original_size = image.shape[:2]
        self._original_size = original_size

        crop_boxes, layer_idxs = amg_utils.generate_crop_boxes(
            original_size, self._crop_n_layers, self._crop_overlap_ratio
        )

        # We can set fixed image embeddings if we only have a single crop box (the default setting).
        # Otherwise we have to recompute the embeddings for each crop and can't precompute.
        if len(crop_boxes) == 1:
            if image_embeddings is None:
                image_embeddings = precompute_image_embeddings(self._predictor, image)
            set_precomputed(self._predictor, image_embeddings, i=i)
            precomputed_embeddings = True
        else:
            precomputed_embeddings = False

        # we need to cast to the image representation that is compatible with SAM
        image = util._to_image(image)

        _, pbar_init, pbar_update, pbar_close = util.handle_pbar(verbose, pbar_init, pbar_update)

        crop_list = []
        for crop_box, layer_idx in zip(crop_boxes, layer_idxs):
            crop_data = self._process_crop(
                image, crop_box, layer_idx,
                precomputed_embeddings=precomputed_embeddings,
                pbar_init=pbar_init, pbar_update=pbar_update,
            )
            crop_list.append(crop_data)
        pbar_close()

        self._is_initialized = True
        self._crop_list = crop_list
        self._crop_boxes = crop_boxes

    @torch.no_grad()
    def generate(
        self,
        pred_iou_thresh: float = 0.88,
        stability_score_thresh: float = 0.95,
        box_nms_thresh: float = 0.7,
        crop_nms_thresh: float = 0.7,
        min_mask_region_area: int = 0,
        output_mode: str = "instance_segmentation",
        with_background: bool = True,
    ) -> Union[List[Dict[str, Any]], np.ndarray]:
        """Generate instance segmentation for the currently initialized image.

        Args:
            pred_iou_thresh: Filter threshold in [0, 1], using the mask quality predicted by the model.
                By default, set to '0.88'.
            stability_score_thresh: Filter threshold in [0, 1], using the stability of the mask
                under changes to the cutoff used to binarize the model prediction. By default, set to '0.95'.
            box_nms_thresh: The IoU threshold used by nonmax suppression to filter duplicate masks.
                By default, set to '0.7'.
            crop_nms_thresh: The IoU threshold used by nonmax suppression to filter duplicate masks between crops.
                By default, set to '0.7'.
            min_mask_region_area: Minimal size for the predicted masks. By default, set to '0'.
            output_mode: The form masks are returned in. Possible values are:
                - 'binary_mask': Return a list of dictionaries with masks encoded as binary masks.
                - 'coco_rle': Return a list of dictionaries with run-length encoded masks in MS COCO format.
                - 'instance_segmentation': Return masks merged into an instance segmentation in a single array.
                - 'rle': Return a list of dictionaries with run-length encoded masks.
                By default, set to 'instance_segmentation'.
            with_background: Whether to remove the largest object, which often covers the background.

        Returns:
            The segmentation masks.
        """
        if not self.is_initialized:
            raise RuntimeError("AutomaticMaskGenerator has not been initialized. Call initialize first.")
        # There are no crops if a mask excludes all tiles, see `TiledAutomaticMaskGenerator.initialize`.
        if len(self.crop_list) == 0:
            return np.zeros(self.original_size, dtype="uint32") if output_mode == "instance_segmentation" else []

        data = amg_utils.MaskData()
        for data_, crop_box in zip(self.crop_list, self.crop_boxes):
            crop_data = self._postprocess_batch(
                data=deepcopy(data_),
                crop_box=crop_box, original_size=self.original_size,
                pred_iou_thresh=pred_iou_thresh,
                stability_score_thresh=stability_score_thresh,
                box_nms_thresh=box_nms_thresh
            )
            data.cat(crop_data)

        if len(self.crop_boxes) > 1 and len(data["crop_boxes"]) > 0:
            # Prefer masks from smaller crops
            scores = 1 / box_area(data["crop_boxes"])
            scores = scores.to(data["boxes"].device)
            keep_by_nms = batched_nms(
                data["boxes"].float(),
                scores,
                torch.zeros_like(data["boxes"][:, 0]),  # categories
                iou_threshold=crop_nms_thresh,
            )
            data.filter(keep_by_nms)

        data.to_numpy()
        masks = self._postprocess_masks(data, min_mask_region_area, box_nms_thresh, crop_nms_thresh, output_mode)
        if output_mode == "instance_segmentation":
            shape = next(iter(masks))["segmentation"].shape if len(masks) > 0 else self.original_size
            masks = util.mask_data_to_segmentation(
                masks, shape=shape, with_background=with_background, merge_exclusively=False
            )
        return masks


# Helper function for tiled embedding computation and checking consistent state.
def _process_tiled_embeddings(predictor, image, image_embeddings, tile_shape, halo, verbose, batch_size, mask, i):
    if image_embeddings is None:
        if tile_shape is None or halo is None:
            raise ValueError("To compute tiled embeddings the parameters tile_shape and halo have to be passed.")
        image_embeddings = precompute_image_embeddings(
            predictor, image, tile_shape=tile_shape, halo=halo, verbose=verbose, batch_size=batch_size, mask=mask,
        )

    # Use tile shape and halo from the precomputed embeddings if not given.
    # Otherwise check that they are consistent.
    feats = image_embeddings["features"]
    tile_shape_, halo_ = tuple(feats.attrs["tile_shape"]), tuple(feats.attrs["halo"])
    if tile_shape is None:
        tile_shape = tile_shape_
    elif tile_shape != tile_shape_:
        raise ValueError(
            f"Inconsistent tile_shape parameter {tile_shape} with precomputed embeedings: {tile_shape_}."
        )
    if halo is None:
        halo = halo_
    elif halo != halo_:
        raise ValueError(f"Inconsistent halo parameter {halo} with precomputed embeedings: {halo_}.")

    tiles_in_mask = feats.attrs.get("tiles_in_mask", None)
    if tiles_in_mask is not None and i is not None:
        tiles_in_mask = tiles_in_mask[str(i)]

    return image_embeddings, tile_shape, halo, tiles_in_mask


class TiledAutomaticMaskGenerator(AutomaticMaskGenerator):
    """Generates an instance segmentation without prompts, using a point grid.

    Implements the same functionality as `AutomaticMaskGenerator` but for tiled embeddings.

    Args:
        predictor: The Segment Anything predictor.
        points_per_side: The number of points to be sampled along one side of the image.
            If None, `point_grids` must provide explicit point sampling. By default, set to '32'.
        points_per_batch: The number of points run simultaneously by the model.
            Higher numbers may be faster but use more GPU memory. By default, set to '64'.
        point_grids: A list over explicit grids of points used for sampling masks.
            Normalized to [0, 1] with respect to the image coordinate system.
        stability_score_offset: The amount to shift the cutoff when calculating the stability score.
            By default, set to '1.0'.
    """

    # We only expose the arguments that make sense for the tiled mask generator.
    # Anything related to crops doesn't make sense, because we re-use that functionality
    # for tiling, so these parameters wouldn't have any effect.
    def __init__(
        self,
        predictor: SamPredictor,
        points_per_side: Optional[int] = 32,
        points_per_batch: int = 64,
        point_grids: Optional[List[np.ndarray]] = None,
        stability_score_offset: float = 1.0,
    ) -> None:
        super().__init__(
            predictor=predictor,
            points_per_side=points_per_side,
            points_per_batch=points_per_batch,
            point_grids=point_grids,
            stability_score_offset=stability_score_offset,
        )

    @torch.no_grad()
    def initialize(
        self,
        image: np.ndarray,
        image_embeddings: Optional[util.ImageEmbeddings] = None,
        i: Optional[int] = None,
        tile_shape: Optional[Tuple[int, int]] = None,
        halo: Optional[Tuple[int, int]] = None,
        verbose: bool = False,
        pbar_init: Optional[callable] = None,
        pbar_update: Optional[callable] = None,
        batch_size: int = 1,
        mask: Optional[np.typing.ArrayLike] = None,
    ) -> None:
        """Initialize image embeddings and masks for an image.

        Args:
            image: The input image, volume or timeseries.
            image_embeddings: Optional precomputed image embeddings.
                See `precompute_image_embeddings` for details.
            i: Index for the image data. Required if `image` has three spatial dimensions
                or a time dimension and two spatial dimensions.
            tile_shape: The tile shape for embedding prediction.
            halo: The overlap of between tiles.
            verbose: Whether to print computation progress. By default, set to 'False'.
            pbar_init: Callback to initialize an external progress bar. Must accept number of steps and description.
                Can be used together with pbar_update to handle napari progress bar in other thread.
                To enable using this function within a threadworker.
            pbar_update: Callback to update an external progress bar.
            batch_size: The batch size for image embedding prediction. By default, set to '1'.
            mask: An optional mask to define areas that are ignored in the segmentation.
        """
        original_size = image.shape[:2]
        self._original_size = original_size

        self._image_embeddings, tile_shape, halo, tiles_in_mask = _process_tiled_embeddings(
            self._predictor, image, image_embeddings, tile_shape, halo,
            verbose=verbose, batch_size=batch_size, mask=mask, i=i,
        )

        tiling = Blocking([0, 0], original_size, tile_shape)
        if tiles_in_mask is None:
            n_tiles = tiling.number_of_blocks
            tile_ids = range(n_tiles)
        else:
            n_tiles = len(tiles_in_mask)
            tile_ids = tiles_in_mask

        # The crop box is always the full local tile.
        tiles = [tiling.get_block_with_halo(tile_id, list(halo)).outer_block for tile_id in tile_ids]
        crop_boxes = [[tile.begin[1], tile.begin[0], tile.end[1], tile.end[0]] for tile in tiles]

        _, pbar_init, pbar_update, pbar_close = util.handle_pbar(verbose, pbar_init, pbar_update)
        pbar_init(n_tiles, "Compute masks for tile")

        # We need to cast to the image representation that is compatible with SAM.
        image = util._to_image(image)

        mask_data = []
        for idx, tile_id in enumerate(tile_ids):
            # set the pre-computed embeddings for this tile
            features = self._image_embeddings["features"][str(tile_id)]
            tile_embeddings = {
                "features": features,
                "input_size": features.attrs["input_size"],
                "original_size": features.attrs["original_size"],
            }
            set_precomputed(self._predictor, tile_embeddings, i)

            # Compute the mask data for this tile and append it
            this_mask_data = self._process_crop(
                image, crop_box=crop_boxes[idx], crop_layer_idx=0, precomputed_embeddings=True
            )
            mask_data.append(this_mask_data)
            pbar_update(1)
        pbar_close()

        # set the initialized data
        self._is_initialized = True
        self._crop_list = mask_data
        self._crop_boxes = crop_boxes


#
# Instance segmentation functionality based on fine-tuned decoder
#


class DecoderAdapter(torch.nn.Module):
    """Adapter to contain the UNETR decoder in a single module.

    To apply the decoder on top of pre-computed embeddings for the segmentation functionality.
    See also: https://github.com/constantinpape/torch-em/blob/main/torch_em/model/unetr.py
    """
    def __init__(self, unetr: torch.nn.Module):
        super().__init__()

        self.base = unetr.base
        self.out_conv = unetr.out_conv
        self.deconv_out = unetr.deconv_out
        self.decoder_head = unetr.decoder_head
        self.final_activation = unetr.final_activation
        self.postprocess_masks = unetr.postprocess_masks

        self.decoder = unetr.decoder
        self.deconv1 = unetr.deconv1
        self.deconv2 = unetr.deconv2
        self.deconv3 = unetr.deconv3
        self.deconv4 = unetr.deconv4

    def _forward_impl(self, input_):
        z12 = input_

        z9 = self.deconv1(z12)
        z6 = self.deconv2(z9)
        z3 = self.deconv3(z6)
        z0 = self.deconv4(z3)

        updated_from_encoder = [z9, z6, z3]

        x = self.base(z12)
        x = self.decoder(x, encoder_inputs=updated_from_encoder)
        x = self.deconv_out(x)

        x = torch.cat([x, z0], dim=1)
        x = self.decoder_head(x)

        x = self.out_conv(x)
        if self.final_activation is not None:
            x = self.final_activation(x)
        return x

    def forward(self, input_, input_shape, original_shape):
        x = self._forward_impl(input_)
        x = self.postprocess_masks(x, input_shape, original_shape)
        return x


def get_unetr(
    image_encoder: torch.nn.Module,
    decoder_state: Optional[OrderedDict[str, torch.Tensor]] = None,
    device: Optional[Union[str, torch.device]] = None,
    out_channels: int = 3,
    flexible_load_checkpoint: bool = False,
    final_activation: Optional[str] = "Sigmoid",
) -> torch.nn.Module:
    """Get UNETR model for automatic instance segmentation.

    Args:
        image_encoder: The image encoder of the SAM model.
            This is used as encoder by the UNETR too.
        decoder_state: Optional decoder state to initialize the weights of the UNETR decoder.
        device: The device. By default, automatically chooses the best available device.
        out_channels: The number of output channels. By default, set to '3'.
        flexible_load_checkpoint: Whether to allow reinitialization of parameters
            which could not be found in the provided decoder state. By default, set to 'False'.
        final_activation: The activation applied to the network output. By default uses a Sigmoid activation.

    Returns:
        The UNETR model.
    """
    device = util.get_device(device)

    if decoder_state is None:
        use_conv_transpose = False  # By default, we use interpolation for upsampling.
    else:
        # From the provided pretrained 'decoder_state', we check whether it uses transposed convolutions.
        # NOTE: Explanation to the logic below -
        # - We do this by looking for parameter names that contain '.block.' within the "decoder.samplers"
        #   submodules. This naming convention indicates that transposed convolutions are used,
        #   wrapped inside a custom block module.
        # - Otherwise '.conv.' appears. It indicates a standard `Conv2d` applied after interpolation for upsampling.
        use_conv_transpose = any(".block." in k for k in decoder_state.keys() if k.startswith("decoder.samplers"))

    unetr = UNETR(
        backbone="sam",
        encoder=image_encoder,
        out_channels=out_channels,
        use_sam_stats=True,
        final_activation=final_activation,
        use_skip_connection=False,
        resize_input=True,
        use_conv_transpose=use_conv_transpose,
    )

    if decoder_state is not None:
        unetr_state_dict = unetr.state_dict()
        for k, v in unetr_state_dict.items():
            if not k.startswith("encoder"):
                # Whether allow reinitalization of params, if not found or mismatched.
                if flexible_load_checkpoint:
                    if k in decoder_state:  # First check whether the key is available in the provided decoder state.
                        if v.shape != decoder_state[k].shape:  # Then check if the sizes mismatch.
                            warnings.warn(f"Shape of '{k}' did not match. Hence, we reinitialize it.")
                            unetr_state_dict[k] = v
                        else:
                            unetr_state_dict[k] = decoder_state[k]
                    else:  # Otherwise, allow it to initialize it.
                        warnings.warn(f"Could not find '{k}' in the pretrained state dict. Hence, we reinitialize it.")
                        unetr_state_dict[k] = v

                else:  # Be strict on finding the parameter in the decoder state.
                    if k not in decoder_state:
                        raise RuntimeError(f"The parameters for '{k}' could not be found or has a size mismatch.")
                    unetr_state_dict[k] = decoder_state[k]

        unetr.load_state_dict(unetr_state_dict)

    unetr.to(device)
    return unetr


def get_decoder(
    image_encoder: torch.nn.Module,
    decoder_state: OrderedDict[str, torch.Tensor],
    device: Optional[Union[str, torch.device]] = None,
) -> DecoderAdapter:
    """Get decoder to predict outputs for automatic instance segmentation

    Args:
        image_encoder: The image encoder of the SAM model.
        decoder_state: State to initialize the weights of the UNETR decoder.
        device: The device. By default, automatically chooses the best available device.

    Returns:
        The decoder for instance segmentation.
    """
    unetr = get_unetr(image_encoder, decoder_state, device)
    return DecoderAdapter(unetr)


def has_instance_decoder(state: Dict[str, Any]) -> bool:
    """Check whether a model state contains a decoder for instance segmentation.

    Args:
        state: The model state, as returned by `get_sam_model` with `return_state=True`.

    Returns:
        Whether the state has a decoder with the three output channels for instance segmentation.
    """
    # Other decoders exist, e.g. the one of `vit_b_medical_imaging` has two output channels.
    return "decoder_state" in state and state["decoder_state"]["out_conv.weight"].shape[0] == 3


def get_predictor_and_decoder(
    model_type: str,
    checkpoint_path: Optional[Union[str, os.PathLike]] = None,
    device: Optional[Union[str, torch.device]] = None,
    peft_kwargs: Optional[Dict] = None,
) -> Tuple[SamPredictor, DecoderAdapter]:
    """Load the SAM model (predictor) and instance segmentation decoder.

    This requires a checkpoint that contains the state for both predictor
    and decoder.

    Args:
        model_type: The type of the image encoder used in the SAM model.
        checkpoint_path: Path to the checkpoint from which to load the data.
        device: The device. By default, automatically chooses the best available device.
        peft_kwargs: Keyword arguments for the PEFT wrapper class.

    Returns:
        The SAM predictor.
        The decoder for instance segmentation.
    """
    device = util.get_device(device)
    predictor, state = get_sam_model(
        model_type=model_type,
        checkpoint_path=checkpoint_path,
        device=device,
        return_state=True,
        peft_kwargs=peft_kwargs,
    )

    if "decoder_state" not in state:
        raise ValueError(
            f"The checkpoint at '{checkpoint_path}' or the chosen model '{model_type}' does not contain a decoder state"
        )

    decoder = get_decoder(predictor.model.image_encoder, state["decoder_state"], device)
    return predictor, decoder


@contextmanager
def _array_or_zarr(shape, dtype, chunks, use_zarr=False):
    if not use_zarr:
        yield np.zeros(shape, dtype=dtype)
        return

    tmpdir = tempfile.mkdtemp(prefix="tmp-zarr-")
    try:
        store_path = os.path.join(tmpdir, "tmp.zarr")
        root = zarr.open_group(store_path, mode="w")
        arr = root.create_dataset(name="data", shape=shape, dtype=dtype, chunks=chunks)
        yield arr

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _watershed_from_center_and_boundary_distances_parallel(
    center_distances,
    boundary_distances,
    foreground_map,
    center_distance_threshold,
    boundary_distance_threshold,
    foreground_threshold,
    distance_smoothing,
    min_size,
    tile_shape,
    halo,
    n_threads,
    verbose=False,
    optimize_memory=False,
    segmentation=None,
):
    center_distances = apply_filter(
        center_distances, "gaussianSmoothing", sigma=distance_smoothing,
        block_shape=tile_shape, n_threads=n_threads
    )
    boundary_distances = apply_filter(
        boundary_distances, "gaussianSmoothing", sigma=distance_smoothing,
        block_shape=tile_shape, n_threads=n_threads
    )

    fg_mask = ThresholdWrapper(foreground_map, foreground_threshold, operator=np.greater)

    marker_map = MultiTransformationWrapper(
        np.logical_and,
        ThresholdWrapper(center_distances, center_distance_threshold, operator=np.less),
        ThresholdWrapper(boundary_distances, boundary_distance_threshold, operator=np.less),
    )
    marker_map = MultiTransformationWrapper(np.logical_and, marker_map, fg_mask)

    with _array_or_zarr(marker_map.shape, dtype="uint64", chunks=tile_shape, use_zarr=optimize_memory) as markers:
        markers = parallel_impl.label(
            marker_map, out=markers, block_shape=tile_shape, n_threads=n_threads, verbose=verbose,
        )

        if segmentation is None:
            segmentation = np.zeros(markers.shape, dtype="uint64")
        segmentation = parallel_impl.seeded_watershed(
            boundary_distances, seeds=markers, out=segmentation, block_shape=tile_shape,
            halo=halo, n_threads=n_threads, verbose=verbose, mask=fg_mask,
        )

    if min_size > 0:
        segmentation = parallel_impl.size_filter(
            segmentation, out=segmentation, min_size=min_size,
            block_shape=tile_shape, n_threads=n_threads, verbose=verbose
        )

    return segmentation


def _apply_smoothing(foreground, foreground_smoothing, tile_shape, n_threads):
    if tile_shape is None:
        foreground = filter_impl.gaussian_smoothing(foreground, sigma=foreground_smoothing)
    else:
        foreground = apply_filter(
            foreground, "gaussianSmoothing", sigma=foreground_smoothing,
            block_shape=tile_shape, n_threads=n_threads
        )
    return foreground


class InstanceSegmentationWithDecoder(AutoSegBase):
    """Generates an instance segmentation without prompts, using a decoder.

    A concrete `AutoSegBase` (like `AutomaticMaskGenerator`), but predicts the segmentation with a
    decoder instead of grid prompts.

    Use this class as follows:
    ```python
    segmenter = InstanceSegmentationWithDecoder(predictor, decoder)
    segmenter.initialize(image)  # Predict the image embeddings and decoder outputs.
    masks = segmenter.generate(center_distance_threshold=0.75)  # Generate the instance segmentation.
    ```

    Args:
        predictor: The segment anything predictor.
        decoder: The decoder to predict intermediate representations for instance segmentation.
    """
    def __init__(self, predictor: SamPredictor, decoder: torch.nn.Module) -> None:
        self._predictor = predictor
        self._decoder = decoder

        # The decoder outputs.
        self._foreground = None
        self._center_distances = None
        self._boundary_distances = None

        self._is_initialized = False

    @torch.no_grad()
    def initialize(
        self,
        image: np.ndarray,
        image_embeddings: Optional[util.ImageEmbeddings] = None,
        i: Optional[int] = None,
        verbose: bool = False,
        pbar_init: Optional[callable] = None,
        pbar_update: Optional[callable] = None,
        ndim: int = 2,
    ) -> None:
        """Initialize image embeddings and decoder predictions for an image.

        Args:
            image: The input image, volume or timeseries.
            image_embeddings: Optional precomputed image embeddings.
                See `precompute_image_embeddings` for details.
            i: Index for the image data. Required if `image` has three spatial dimensions
                or a time dimension and two spatial dimensions.
            verbose: Whether to be verbose. By default, set to 'False'.
            pbar_init: Callback to initialize an external progress bar. Must accept number of steps and description.
                Can be used together with pbar_update to handle napari progress bar in other thread.
                To enable using this function within a threadworker.
            pbar_update: Callback to update an external progress bar.
            ndim: The dimensionality of the data. If not given will be deduced from the input data. By default, 2.
        """
        _, pbar_init, pbar_update, pbar_close = util.handle_pbar(verbose, pbar_init, pbar_update)
        pbar_init(1, "Initialize instance segmentation with decoder")

        if image_embeddings is None:
            image_embeddings = precompute_image_embeddings(
                predictor=self._predictor, input_=image, ndim=ndim, verbose=verbose
            )

        # Get the image embeddings from the predictor.
        self._predictor = set_precomputed(self._predictor, image_embeddings, i=i)
        embeddings = self._predictor.features
        input_shape = tuple(self._predictor.input_size)
        original_shape = tuple(self._predictor.original_size)

        # Run prediction with the UNETR decoder.
        output = self._decoder(embeddings, input_shape, original_shape).cpu().numpy().squeeze(0)
        assert output.shape[0] == 3, f"{output.shape}"
        pbar_update(1)
        pbar_close()

        # Set the state.
        self._foreground = output[0]
        self._center_distances = output[1]
        self._boundary_distances = output[2]
        self._i = i
        self._is_initialized = True

    def _to_masks(self, segmentation, output_mode):
        if output_mode != "binary_mask":
            raise ValueError(
                f"Output mode {output_mode} is not supported. Choose one of 'instance_segmentation', 'binary_masks'"
            )

        props = regionprops(segmentation)
        ndim = segmentation.ndim
        assert ndim in (2, 3)

        shape = segmentation.shape
        if ndim == 2:
            crop_box = [0, shape[1], 0, shape[0]]
        else:
            crop_box = [0, shape[2], 0, shape[1], 0, shape[0]]

        # go from skimage bbox in format [y0, x0, y1, x1] to SAM format [x0, w, y0, h]
        def to_bbox_2d(bbox):
            y0, x0 = bbox[0], bbox[1]
            w = bbox[3] - x0
            h = bbox[2] - y0
            return [x0, w, y0, h]

        def to_bbox_3d(bbox):
            z0, y0, x0 = bbox[0], bbox[1], bbox[2]
            w = bbox[5] - x0
            h = bbox[4] - y0
            d = bbox[3] - z0
            return [x0, w, y0, h, z0, d]

        to_bbox = to_bbox_2d if ndim == 2 else to_bbox_3d
        masks = [
            {
                "segmentation": segmentation == prop.label,
                "area": prop.area,
                "bbox": to_bbox(prop.bbox),
                "crop_box": crop_box,
                "seg_id": prop.label,
            } for prop in props
        ]
        return masks

    def generate(
        self,
        center_distance_threshold: float = 0.5,
        boundary_distance_threshold: float = 0.5,
        foreground_threshold: float = 0.5,
        foreground_smoothing: float = 1.0,
        distance_smoothing: float = 1.6,
        min_size: int = 0,
        output_mode: str = "instance_segmentation",
        tile_shape: Optional[Tuple[int, int]] = None,
        halo: Optional[Tuple[int, int]] = None,
        n_threads: Optional[int] = None,
        optimize_memory: bool = False,
        segmentation: Optional[np.ndarray] = None,
    ) -> Union[List[Dict[str, Any]], np.ndarray]:
        """Generate instance segmentation for the currently initialized image.

        Args:
            center_distance_threshold: Center distance predictions below this value will be
                used to find seeds (intersected with thresholded boundary distance predictions).
                By default, set to '0.5'.
            boundary_distance_threshold: Boundary distance predictions below this value will be
                used to find seeds (intersected with thresholded center distance predictions).
                By default, set to '0.5'.
            foreground_threshold: Foreground predictions above this value will be used as foreground mask.
                By default, set to '0.5'.
            foreground_smoothing: Sigma value for smoothing the foreground predictions, to avoid
                checkerboard artifacts in the prediction. By default, set to '1.0'.
            distance_smoothing: Sigma value for smoothing the distance predictions.
            min_size: Minimal object size in the segmentation result. By default, set to '0'.
            output_mode: The form masks are returned in. Possible values are:
                - 'binary_mask': Return a list of dictionaries with masks encoded as binary masks.
                - 'instance_segmentation': Return masks merged into an instance segmentation in a single array.
                By default, set to 'instance_segmentation'.
            tile_shape: Tile shape for parallelizing the instance segmentation post-processing.
                This parameter is independent from the tile shape for computing the embeddings.
                If not given then post-processing will not be parallelized.
            halo: Halo for parallel post-processing. See also `tile_shape`.
            n_threads: Number of threads for parallel post-processing. See also `tile_shape`.
            optimize_memory: Whether to optimize the memory consumption by allocating intermediate files.
            segmentation: Optional pre-allocated segmentation.

        Returns:
            The segmentation masks.
        """
        if not self.is_initialized:
            raise RuntimeError("InstanceSegmentationWithDecoder has not been initialized. Call initialize first.")

        if foreground_smoothing > 0:
            foreground = _apply_smoothing(self._foreground, foreground_smoothing, tile_shape, n_threads)
        else:
            foreground = self._foreground

        if tile_shape is None:
            segmentation = watershed_from_center_and_boundary_distances(
                center_distances=self._center_distances,
                boundary_distances=self._boundary_distances,
                foreground_map=foreground,
                center_distance_threshold=center_distance_threshold,
                boundary_distance_threshold=boundary_distance_threshold,
                foreground_threshold=foreground_threshold,
                distance_smoothing=distance_smoothing,
                min_size=min_size,
            )
        else:
            if halo is None:
                raise ValueError("You must pass a value for halo if tile_shape is given.")

            # Shards are not thread-safe for parallel writing! So if we have shards we have to use them for tiling.
            # This is ok in terms efficiency as GPU tiles are small; shards should still be manegable for the watershed.
            if isinstance(segmentation, zarr.Array) and getattr(segmentation, "shards", None) is not None:
                tile_shape = segmentation.shards

            segmentation = _watershed_from_center_and_boundary_distances_parallel(
                center_distances=self._center_distances,
                boundary_distances=self._boundary_distances,
                foreground_map=foreground,
                center_distance_threshold=center_distance_threshold,
                boundary_distance_threshold=boundary_distance_threshold,
                foreground_threshold=foreground_threshold,
                distance_smoothing=distance_smoothing,
                min_size=min_size,
                tile_shape=tile_shape,
                halo=halo,
                n_threads=n_threads,
                verbose=False,
                optimize_memory=optimize_memory,
                segmentation=segmentation,
            )

        if output_mode != "instance_segmentation":
            segmentation = self._to_masks(segmentation, output_mode)
        return segmentation

    def get_state(self) -> Dict[str, Any]:
        """Get the initialized state of the instance segmenter.

        Returns:
            Instance segmentation state.
        """
        if not self.is_initialized:
            raise RuntimeError("The state has not been computed yet. Call initialize first.")

        return {
            "foreground": self._foreground,
            "center_distances": self._center_distances,
            "boundary_distances": self._boundary_distances,
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        """Set the state of the instance segmenter.

        Args:
            state: The instance segmentation state
        """
        self._foreground = state["foreground"]
        self._center_distances = state["center_distances"]
        self._boundary_distances = state["boundary_distances"]
        self._is_initialized = True

    def clear_state(self):
        """Clear the state of the instance segmenter.
        """
        self._foreground = None
        self._center_distances = None
        self._boundary_distances = None
        self._is_initialized = False


class TiledInstanceSegmentationWithDecoder(InstanceSegmentationWithDecoder):
    """Same as `InstanceSegmentationWithDecoder` but for tiled image embeddings.
    """

    # Apply the decoder in a batched fashion, and then perform the resizing independently per output.
    # This is necessary, because the individual tiles may have different tile shapes due to border tiles.
    def _predict_decoder(self, batched_embeddings, input_shapes, original_shapes):
        batched_embeddings = torch.cat(batched_embeddings)
        output = self._decoder._forward_impl(batched_embeddings)

        batched_output = []
        for x, input_shape, original_shape in zip(output, input_shapes, original_shapes):
            x = self._decoder.postprocess_masks(x.unsqueeze(0), input_shape, original_shape).squeeze(0)
            batched_output.append(x.cpu().numpy())
        return batched_output

    @torch.no_grad()
    def initialize(
        self,
        image: np.ndarray,
        image_embeddings: Optional[util.ImageEmbeddings] = None,
        i: Optional[int] = None,
        tile_shape: Optional[Tuple[int, int]] = None,
        halo: Optional[Tuple[int, int]] = None,
        verbose: bool = False,
        pbar_init: Optional[callable] = None,
        pbar_update: Optional[callable] = None,
        batch_size: int = 1,
        mask: Optional[np.typing.ArrayLike] = None,
    ) -> None:
        """Initialize image embeddings and decoder predictions for an image.

        Args:
            image: The input image, volume or timeseries.
            image_embeddings: Optional precomputed image embeddings.
                See `precompute_image_embeddings` for details.
            i: Index for the image data. Required if `image` has three spatial dimensions
                or a time dimension and two spatial dimensions.
            tile_shape: Shape of the tiles for precomputing image embeddings.
            halo: Overlap of the tiles for tiled precomputation of image embeddings.
            verbose: Dummy input to be compatible with other function signatures. By default, set to 'False'.
            pbar_init: Callback to initialize an external progress bar. Must accept number of steps and description.
                Can be used together with pbar_update to handle napari progress bar in other thread.
                To enable using this function within a threadworker.
            pbar_update: Callback to update an external progress bar.
            batch_size: The batch size for image embedding computation and segmentation decoder prediction.
            mask: An optional mask to define areas that are ignored in the segmentation.
        """
        original_size = image.shape[:2]
        self._image_embeddings, tile_shape, halo, tiles_in_mask = _process_tiled_embeddings(
            self._predictor, image, image_embeddings, tile_shape, halo,
            verbose=verbose, batch_size=batch_size, mask=mask, i=i,
        )
        tiling = Blocking([0, 0], original_size, tile_shape)

        _, pbar_init, pbar_update, pbar_close = util.handle_pbar(verbose, pbar_init, pbar_update)

        foreground = np.zeros(original_size, dtype="float32")
        center_distances = np.zeros(original_size, dtype="float32")
        boundary_distances = np.zeros(original_size, dtype="float32")

        msg = "Initialize tiled instance segmentation with decoder"
        if tiles_in_mask is None:
            n_tiles = tiling.number_of_blocks
            all_tile_ids = list(range(n_tiles))
        else:
            n_tiles = len(tiles_in_mask)
            all_tile_ids = tiles_in_mask
            msg += " and mask"

        n_batches = int(np.ceil(n_tiles / batch_size))
        pbar_init(n_tiles, msg)
        tile_ids_for_batches = np.array_split(all_tile_ids, n_batches) if n_batches > 0 else []

        for tile_ids in tile_ids_for_batches:
            batched_embeddings, input_shapes, original_shapes = [], [], []
            for tile_id in tile_ids:
                # Get the image embeddings from the predictor for this tile.
                self._predictor = set_precomputed(self._predictor, self._image_embeddings, i=i, tile_id=tile_id)

                batched_embeddings.append(self._predictor.features)
                input_shapes.append(tuple(self._predictor.input_size))
                original_shapes.append(tuple(self._predictor.original_size))

            batched_output = self._predict_decoder(batched_embeddings, input_shapes, original_shapes)

            for output_id, tile_id in enumerate(tile_ids):
                output = batched_output[output_id]
                assert output.shape[0] == 3

                # Set the predictions in the output for this tile.
                block = tiling.get_block_with_halo(tile_id, halo=list(halo))
                local_bb = tuple(
                    slice(beg, end) for beg, end in zip(block.inner_block_local.begin, block.inner_block_local.end)
                )
                inner_bb = tuple(slice(beg, end) for beg, end in zip(block.inner_block.begin, block.inner_block.end))

                foreground[inner_bb] = output[0][local_bb]
                center_distances[inner_bb] = output[1][local_bb]
                boundary_distances[inner_bb] = output[2][local_bb]
                pbar_update(1)

        pbar_close()

        # Set the state.
        self._i = i
        self._foreground = foreground
        self._center_distances = center_distances
        self._boundary_distances = boundary_distances
        self._is_initialized = True


def _get_centers(segmentation, avoid_image_border=True):
    # Not sure if 'find_boundaries' has to be paralellized.
    # Compute the distance transform to object bounaries.
    boundaries = find_boundaries(segmentation, mode="outer") == 0
    # Avoid centroids on the border.
    if avoid_image_border:
        boundaries[0, :] = False
        boundaries[:, 0] = False
        boundaries[-1, :] = False
        boundaries[:, -1] = False
    block_shape = (512, 512)
    halo = (16, 16)
    distances = parallel_impl.distance_transform(boundaries, halo=halo, block_shape=block_shape)

    # Get the maximum coordinate of the distance transform for each id.
    props = regionprops(segmentation)
    centers = []
    for prop in props:
        seg_id = prop.label
        # Get the bounding box and mask for this segmentation id.
        bounding_box = np.s_[prop.bbox[0]:prop.bbox[2], prop.bbox[1]:prop.bbox[3]]
        mask = segmentation[bounding_box] == seg_id
        # Restrict the distances to the bounding box.
        dist = distances[bounding_box].copy()
        # Set the distances outside of the mask to 0.
        dist[~mask] = 0
        # Find the center coordinate (= distance maximum).
        center = np.argmax(dist)
        center = np.unravel_index(center, dist.shape)
        # Bring the center coordinate back to the full coordinate system.
        center = tuple(ce + bb.start for ce, bb in zip(center, bounding_box))
        centers.append(center)

    return np.array(centers)


def _derive_point_prompts(
    foreground: np.ndarray,
    center_distances: np.ndarray,
    boundary_distances: np.ndarray,
    foreground_threshold: float = 0.5,
    center_distance_threshold: float = 0.5,
    boundary_distance_threshold: float = 0.5,
):
    bg_mask = foreground < foreground_threshold
    hmap_cc = np.logical_and(
        center_distances < center_distance_threshold, boundary_distances < boundary_distance_threshold,
    )
    hmap_cc[bg_mask] = 0
    cc = np.zeros_like(hmap_cc, dtype="uint32")
    cc = parallel_impl.label(hmap_cc, out=cc, block_shape=(512, 512))
    prompts = _get_centers(cc)
    if len(prompts) == 0:
        return None

    points = prompts[:, None, ::-1]
    labels = np.ones((len(prompts), 1))
    return {"points": points, "point_labels": labels}


def _derive_box_prompts(predictions, box_extension):
    shape = predictions[0]["segmentation"].shape
    bboxes = [pred["bbox"] for pred in predictions]
    prompts = [[
        max(x - w * box_extension, 0),
        max(y - h * box_extension, 0),
        min(x + (1 + box_extension) * w, shape[1]),
        min(y + (1 + box_extension) * h, shape[0]),
    ] for (x, y, w, h) in bboxes]
    return {"boxes": np.array(prompts)}


# How the APG masks left after NMS are merged. Several prompts usually land on one object, and the NMS
# keeps near duplicates of its masks, so a later duplicate only gets the pixels the earlier one left
# free: slivers and rings that would otherwise become objects of their own. Every mask keeps only its
# largest free piece, and is dropped when more than a fifth of it is already claimed. +0.005 mSA on
# average over ten 2d light microscopy test sets, never worse on one; anything from 0.1 to 0.3
# measured the same.
APG_MERGE_KWARGS = {"keep_largest_component": True, "max_overlap": 0.2}


class AutomaticPromptGenerator(InstanceSegmentationWithDecoder):
    """Generates an instance segmentation automatically, using automatically generated prompts from a decoder.

    This class is used in the same way as `InstanceSegmentationWithDecoder` and `AutomaticMaskGenerator`

    Args:
        predictor: The segment anything predictor.
        decoder: The derive prompts for automatic instance segmentation.
    """
    def generate(
        self,
        min_size: int = 25,
        center_distance_threshold: float = 0.5,
        boundary_distance_threshold: float = 0.5,
        foreground_threshold: float = 0.5,
        multimasking: bool = False,
        batch_size: int = 32,
        nms_threshold: float = 0.9,
        intersection_over_min: bool = False,
        output_mode: str = "instance_segmentation",
        mask_threshold: Optional[Union[float, str]] = None,
        refine_with_box_prompts: bool = False,
        prompt_function: Optional[callable] = None,
    ) -> Union[List[Dict[str, Any]], np.ndarray]:
        """Generate the instance segmentation for the currently initialized image.

        The instance segmentation is generated by deriving prompts from the foreground and
        distance predictions of the segmentation decoder by thresholding these predictions,
        intersecting them, computing connected components, and then using the component's
        centers as point prompts. The masks are then filtered via NMS and merged into a segmentation.

        Args:
            min_size: Minimal object size in the segmentation result. By default, set to '25'.
            center_distance_threshold: The threshold for the center distance predictions.
            boundary_distance_threshold: The threshold for the boundary distance predictions.
            multimasking: Whether to use multi-mask prediction for turning the prompts into masks.
            batch_size: The batch size for parallelizing the prediction based on prompts.
            nms_threshold: The threshold for non-maximum suppression (NMS).
            intersection_over_min: Whether to use the minimum area of the two objects or the
                intersection over union area (default) in NMS.
            output_mode: The form masks are returned in. Possible values are:
                - 'binary_mask': Return a list of dictionaries with masks encoded as binary masks.
                - 'instance_segmentation': Return masks merged into an instance segmentation in a single array.
                By default, set to 'instance_segmentation'.
            mask_threshold: The threshold for turning logits into masks in `micro_sam.v1.inference.batched_inference`.`
            refine_with_box_prompts: Whether to refine the mask outputs with another round of box promtps
                derived from the segmentations after point prompts.
            prompt_function: A custom function for deriving prompts from the segmentation decoder predictions.
                If given, the default prompt derivation procedure is not used. Must have the following signature:
                ```
                    def prompt_function(foreground, center_distances, boundary_distances, **kwargs)
                ```
                where `foreground`, `center_distances`, and `boundary_distances` are the respective
                predictions from the segmentation decoder. It must returns a dictionary containing
                either point, box, or mask prompts in a format compatible with
                `micro_sam.v1.inference.batched_inference`.

        Returns:
            The instance segmentation masks.
        """
        if not self.is_initialized:
            raise RuntimeError("AutomaticPromptGenerator has not been initialized. Call initialize first.")
        foreground, center_distances, boundary_distances =\
            self._foreground, self._center_distances, self._boundary_distances

        # 1.) Derive promtps from the decoder predictions.
        prompt_function = _derive_point_prompts if prompt_function is None else prompt_function
        prompts = prompt_function(
            foreground=foreground,
            center_distances=center_distances,
            boundary_distances=boundary_distances,
            foreground_threshold=foreground_threshold,
            center_distance_threshold=center_distance_threshold,
            boundary_distance_threshold=boundary_distance_threshold,
        )

        # 2.) Apply the predictor to the prompts.
        if prompts is None:  # No prompts were derived, we can't do much further and return empty masks.
            return np.zeros(foreground.shape, dtype="uint32") if output_mode == "instance_segmentation" else []
        else:
            predictions = batched_inference(
                self._predictor,
                image=None,
                batch_size=batch_size,
                return_instance_segmentation=False,
                multimasking=multimasking,
                mask_threshold=mask_threshold,
                i=getattr(self, "_i", None),
                **prompts,
            )

        # 3.) Refine the segmentation with box prompts.
        if refine_with_box_prompts:
            box_extension = 0.01  # expose as hyperparam?
            prompts = _derive_box_prompts(predictions, box_extension)
            predictions = batched_inference(
                self._predictor,
                image=None,
                batch_size=batch_size,
                return_instance_segmentation=False,
                multimasking=multimasking,
                mask_threshold=mask_threshold,
                i=getattr(self, "_i", None),
                **prompts,
            )

        # 4.) Apply non-max suppression to the masks.
        segmentation = util.apply_nms(
            predictions, min_size=min_size, nms_thresh=nms_threshold, intersection_over_min=intersection_over_min,
            **APG_MERGE_KWARGS,
        )
        if output_mode != "instance_segmentation":
            segmentation = self._to_masks(segmentation, output_mode)
        return segmentation


class TiledAutomaticPromptGenerator(TiledInstanceSegmentationWithDecoder):
    """Same as `AutomaticPromptGenerator` but for tiled image embeddings.
    """
    def generate(
        self,
        min_size: int = 25,
        center_distance_threshold: float = 0.5,
        boundary_distance_threshold: float = 0.5,
        foreground_threshold: float = 0.5,
        multimasking: bool = False,
        batch_size: int = 32,
        nms_threshold: float = 0.9,
        intersection_over_min: bool = False,
        output_mode: str = "instance_segmentation",
        mask_threshold: Optional[Union[float, str]] = None,
        refine_with_box_prompts: bool = False,
        prompt_function: Optional[callable] = None,
        optimize_memory: bool = False,
    ) -> List[Dict[str, Any]]:
        """Generate tiling-based instance segmentation for the currently initialized image.

        Args:
            min_size: Minimal object size in the segmentation result. By default, set to '25'.
            center_distance_threshold: The threshold for the center distance predictions.
            boundary_distance_threshold: The threshold for the boundary distance predictions.
            multimasking: Whether to use multi-mask prediction for turning the prompts into masks.
            batch_size: The batch size for parallelizing the prediction based on prompts.
            nms_threshold: The threshold for non-maximum suppression (NMS).
            intersection_over_min: Whether to use the minimum area of the two objects or the
                intersection over union area (default) in NMS.
            output_mode: The form masks are returned in. Possible values are:
                - 'binary_mask': Return a list of dictionaries with masks encoded as binary masks.
                - 'instance_segmentation': Return masks merged into an instance segmentation in a single array.
                By default, set to 'instance_segmentation'.
            mask_threshold: The threshold for turining logits into masks in `micro_sam.v1.inference.batched_inference`.`
            refine_with_box_prompts: Whether to refine the mask outputs with another round of box promtps
                derived from the segmentations after point prompts. Currently not supported for tiled segmentation.
            prompt_function: A custom function for deriving prompts from the segmentation decoder predictions.
                If given, the default prompt derivation procedure is not used. Must have the following signature:
                ```
                    def prompt_function(foreground, center_distances, boundary_distances, **kwargs)
                ```
                where `foreground`, `center_distances`, and `boundary_distances` are the respective
                predictions from the segmentation decoder. It must returns a dictionary containing
                either point, box, or mask prompts in a format compatible with
                `micro_sam.v1.inference.batched_inference`.
            optimize_memory: Whether to optimize the memory consumption by merging the per-slice
                segmentation results immediatly with NMS, rather than running a NMS for all results.
                This may lead to a slightly different segmentation result and is only compatible with
                `refine_with_box_prompts=False` and `output_mode="instance_segmentation"`.

        Returns:
            The instance segmentation masks.
        """
        if not self.is_initialized:
            raise RuntimeError("TiledAutomaticPromptGenerator has not been initialized. Call initialize first.")
        if optimize_memory and (output_mode != "instance_segmentation" or refine_with_box_prompts):
            raise ValueError("Invalid settings")
        foreground, center_distances, boundary_distances =\
            self._foreground, self._center_distances, self._boundary_distances

        # 1.) Derive promtps from the decoder predictions.
        prompt_function = _derive_point_prompts if prompt_function is None else prompt_function
        prompts = prompt_function(
            foreground,
            center_distances,
            boundary_distances,
            foreground_threshold=foreground_threshold,
            center_distance_threshold=center_distance_threshold,
            boundary_distance_threshold=boundary_distance_threshold,
        )

        # 2.) Apply the predictor to the prompts.
        shape = foreground.shape
        if prompts is None:  # No prompts were derived, we can't do much further and return empty masks.
            return np.zeros(shape, dtype="uint32") if output_mode == "instance_segmentation" else []
        else:
            if optimize_memory:
                prompts.update(dict(
                    min_size=min_size, nms_thresh=nms_threshold, intersection_over_min=intersection_over_min,
                    **APG_MERGE_KWARGS,
                ))
            predictions = batched_tiled_inference(
                self._predictor,
                image=None,
                batch_size=batch_size,
                image_embeddings=self._image_embeddings,
                return_instance_segmentation=False,
                multimasking=multimasking,
                mask_threshold=mask_threshold,
                optimize_memory=optimize_memory,
                i=getattr(self, "_i", None),
                **prompts
            )
        # Optimize memory directly returns an instance segmentation and does not
        # allow for any further refinements.
        if optimize_memory:
            return predictions

        # 3.) Refine the segmentation with box prompts.
        if refine_with_box_prompts:
            # TODO
            raise NotImplementedError

        # 4.) Apply non-max suppression to the masks.
        segmentation = util.apply_nms(
            predictions, shape=shape, min_size=min_size, nms_thresh=nms_threshold,
            intersection_over_min=intersection_over_min, **APG_MERGE_KWARGS,
        )
        if output_mode != "instance_segmentation":
            segmentation = self._to_masks(segmentation, output_mode)
        return segmentation

    # Set state and get state are not implemented yet, as this generator relies on having the image embeddings
    # in the state. However, they should not be serialized here and we have to address this a bit differently.
    def get_state(self):
        """@private
        """
        raise NotImplementedError

    def set_state(self, state):
        """@private
        """
        raise NotImplementedError


def get_instance_segmentation_generator(
    predictor: SamPredictor,
    is_tiled: bool,
    decoder: Optional[torch.nn.Module] = None,
    segmentation_mode: Optional[Literal["amg", "ais", "apg"]] = None,
    **kwargs,
) -> AutoSegBase:
    f"""Get the automatic mask generator.

    Args:
        predictor: The segment anything predictor.
        is_tiled: Whether tiled embeddings are used.
        decoder: Decoder to predict instacne segmmentation.
        segmentation_mode: The segmentation mode. One of 'amg', 'ais', or 'apg'.
            By default, '{DEFAULT_SEGMENTATION_MODE_WITH_DECODER}' is used if a decoder is passed,
            otherwise 'amg' is used.
        kwargs: The keyword arguments of the segmentation genetator class.

    Returns:
        The segmentation generator instance.
    """
    # Choose the segmentation decoder default depending on whether we have a decoder.
    if segmentation_mode is None:
        segmentation_mode = "amg" if decoder is None else DEFAULT_SEGMENTATION_MODE_WITH_DECODER

    if segmentation_mode.lower() == "amg":
        segmenter_class = TiledAutomaticMaskGenerator if is_tiled else AutomaticMaskGenerator
        segmenter = segmenter_class(predictor, **kwargs)
    elif segmentation_mode.lower() == "ais":
        assert decoder is not None
        segmenter_class = TiledInstanceSegmentationWithDecoder if is_tiled else InstanceSegmentationWithDecoder
        segmenter = segmenter_class(predictor, decoder, **kwargs)
    elif segmentation_mode.lower() == "apg":
        assert decoder is not None
        segmenter_class = TiledAutomaticPromptGenerator if is_tiled else AutomaticPromptGenerator
        segmenter = segmenter_class(predictor, decoder, **kwargs)
    else:
        raise ValueError(f"Invalid segmentation_mode: {segmentation_mode}. Choose one of 'amg', 'ais', or 'apg'.")

    return segmenter
