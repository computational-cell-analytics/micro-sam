import gc
import queue
import ctypes
import hashlib
import platform
import threading
import contextlib
from copy import copy
from concurrent import futures
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple, Union

import numpy as np

import torch

from micro_sam.v2.util import Devices
from micro_sam.util import device_type
from micro_sam.v2.batched_inference import tile_with_halo
from micro_sam.v1.prompt_based_segmentation import _process_box, _compute_logits_from_mask
from micro_sam.v2.transforms.resize import (
    resize_longest_side_and_pad_spatial_numpy, ResizeLongestSideTransforms, TileSize,
)


@dataclass(frozen=True)
class _PromptOperation:
    """One successful mutation of a SAM2 video-predictor prompt state.

    The active prompt maps below are sufficient for deduplication, but not for reconstruction:
    SAM2 uses the preceding decoder logits when a point set is replaced, and batching points changes
    the decoder result. Replaying these operations verbatim preserves both pieces of state.
    """

    kind: str
    frame_id: int
    object_id: int
    clear_old_points: bool = True
    points: Optional[np.ndarray] = None  # (y, x), before conversion to SAM2's (x, y).
    point_labels: Optional[np.ndarray] = None
    box: Optional[np.ndarray] = None  # (y0, x0, y1, x1), before SAM2 box processing.
    mask_signature: Optional[str] = None
    mask: Optional[np.ndarray] = None  # Prepared in SAM2's padded square frame.

    def copied(self):
        """Return a snapshot whose arrays cannot be changed through caller-owned inputs."""
        return _PromptOperation(
            kind=self.kind, frame_id=self.frame_id, object_id=self.object_id,
            clear_old_points=self.clear_old_points,
            points=None if self.points is None else self.points.copy(),
            point_labels=None if self.point_labels is None else self.point_labels.copy(),
            box=None if self.box is None else self.box.copy(),
            mask_signature=self.mask_signature,
            mask=None if self.mask is None else self.mask.copy(),
        )


def _trim_cpu_heap():
    """Return freed CPU heap to the OS on glibc-based Linux. It does nothing elsewhere.

    'gc.collect' drops the Python references and frees the tensors, but glibc keeps the freed pages
    in its arenas rather than returning them to the OS, so RSS stays high on native CPU systems (the
    low-RAM target). 'malloc_trim' releases that free heap, so clearing the embedding cache actually
    lowers RSS.
    """
    if platform.system() != "Linux":
        return
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _device_context(device):
    """Make a worker thread's default CUDA device the one its tile's state lives on."""
    device = torch.device(device)
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


def map_jobs_over_devices(devices, jobs: List, function: Callable, update_progress=None) -> List:
    """Run independent jobs over one worker per device, each taking the next job once it is free.

    The results come back in the order the jobs were given, never the order the devices finished in,
    because a caller that merges them may break ties by position.

    Args:
        devices: The devices to spread the jobs over, one worker each.
        jobs: The jobs, passed to `function` one at a time.
        function: Called as `function(worker_id, job)`, with the index of the device it runs on.
        update_progress: Optional callback, called with 1 after every finished job.

    Returns:
        One result per job, in the order the jobs were given.
    """
    jobs = list(jobs)
    if not jobs:
        return []

    results = [None] * len(jobs)
    n_workers = min(len(devices), len(jobs))
    if n_workers < 2:
        for index, job in enumerate(jobs):
            results[index] = function(0, job)
            if update_progress is not None:
                update_progress(1)
        return results

    pending = queue.Queue()
    for index, job in enumerate(jobs):
        pending.put((index, job))

    def run_worker(worker_id):
        with _device_context(devices[worker_id]):
            while True:
                try:
                    index, job = pending.get_nowait()
                except queue.Empty:
                    break
                results[index] = function(worker_id, job)
                if update_progress is not None:
                    update_progress(1)

    with futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        for task in [pool.submit(run_worker, worker_id) for worker_id in range(n_workers)]:
            task.result()
    return results


def _free_device_memory():
    """Return freed tensor memory to the allocator / OS after clearing cached embeddings.

    Covers GPU (empty the CUDA / MPS caching allocator) and native CPU systems (trim the glibc heap
    so RSS actually drops, not just the Python-level references).
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    _trim_cpu_heap()


def _crop_to_original_shape(mask, shape):
    """Crop a SAM2 video-predictor mask back to the original slice shape.

    The video predictor pads non-square frames to a square of side max(H, W) (padding appended at the
    bottom/right) and returns masks at that padded size. The image content occupies the top-left
    [0:H, 0:W] region, so cropping recovers the original (H, W) mask. For square volumes this is a no-op.
    """
    return mask[:shape[0], :shape[1]]


def _tile_index_for(tiling, halo, y, x):
    """Return the id of the tile whose inner (halo-free) block contains the point (y, x)."""
    for tile_id in range(tiling.number_of_blocks):
        inner = tiling.get_block_with_halo(tile_id, list(halo)).inner_block
        if inner.begin[0] <= y < inner.end[0] and inner.begin[1] <= x < inner.end[1]:
            return tile_id
    return 0


def _inner_block_slices(tiling, halo, tile_id):
    """Return the (local, global) inner-block slices for placing a tile result into the full array."""
    block = tiling.get_block_with_halo(tile_id, list(halo))
    local = tuple(slice(b, e) for b, e in zip(block.inner_block_local.begin, block.inner_block_local.end))
    glob = tuple(slice(b, e) for b, e in zip(block.inner_block.begin, block.inner_block.end))
    return local, glob


def _box_to_tiles(tiling, halo, box):
    """Assign a box to every tile whose inner block it overlaps, clipped to the tile's outer block.

    A single box can span several tiles (e.g. at a 4-tile junction); each tile segments the box's
    portion that falls in it and the results are unioned. The box and the returned clipped boxes are
    in (y0, x0, y1, x1) order.

    Returns:
        Mapping from tile id to the clipped box (in global coordinates).
    """
    y0, x0, y1, x1 = box
    assignments = {}
    for tile_id in range(tiling.number_of_blocks):
        block = tiling.get_block_with_halo(tile_id, list(halo))
        inner, outer = block.inner_block, block.outer_block
        # Skip tiles whose inner (halo-free) block the box does not overlap.
        if y1 <= inner.begin[0] or y0 >= inner.end[0] or x1 <= inner.begin[1] or x0 >= inner.end[1]:
            continue
        assignments[tile_id] = np.array([
            max(y0, outer.begin[0]), max(x0, outer.begin[1]),
            min(y1, outer.end[0]), min(x1, outer.end[1]),
        ])
    return assignments


def _crop_mask_to_tile(tiling, halo, tile_id, mask):
    """Crop a full-plane 2d mask to a tile's outer (halo-included) block, so it stays aligned with
    the tile's sub-volume."""
    return np.asarray(mask)[tile_with_halo(tiling, halo, tile_id)]


def _points_in_block(points, block):
    """Return which (y, x) points lie in a block, given as its slices. A point counts by its nearest pixel."""
    rounded = np.round(np.asarray(points, dtype="float32").reshape(-1, 2)).astype(int)
    return np.all([(rounded[:, axis] >= s.start) & (rounded[:, axis] < s.stop) for axis, s in enumerate(block)], axis=0)


def _get_view_shape(shape, tile_shape=None, halo=None):
    """Return the in-plane shape that the model sees at once: the image, or a tile with its halo."""
    if tile_shape is None:
        return tuple(shape)
    # Each tile is padded to its full size, see `micro_sam.v2.batched_inference.padded_tile`.
    return tuple(t + 2 * h for t, h in zip(tile_shape, halo))


def assign_negative_points(negatives, positives, boxes, view_shape, relative_radius=0.1) -> List[np.ndarray]:
    """Assign each negative point to the objects of a batched segmentation that it corrects.

    Each positive point and each box is one object. A negative point far from an object corrupts its mask, so a
    negative point goes only to the nearest object and to the objects within a radius. The nearest object alone is
    not enough: a mask that leaks into another object needs the negative point next to the prompt of that object.
    The distance to a box is zero inside of it.

    Args:
        negatives: The negative points, in (y, x) order.
        positives: The positive points, in (y, x) order.
        boxes: The boxes, in (y0, x0, y1, x1) order.
        view_shape: The in-plane shape that the model sees at once, see `_get_view_shape`.
        relative_radius: The radius as a fraction of the longest side of 'view_shape'.

    Returns:
        The negative points of each object. The positive points come first, then the boxes.
    """
    negatives = np.asarray(negatives, dtype="float64").reshape(-1, 2)
    positives = np.asarray(positives, dtype="float64").reshape(-1, 2)
    boxes = np.asarray(boxes, dtype="float64").reshape(-1, 4)
    # A point is a box without extent.
    extents = np.concatenate([np.tile(positives, 2), boxes])
    if len(extents) == 0 or len(negatives) == 0:
        return [np.zeros((0, 2)) for _ in extents]

    offsets = np.maximum(extents[:, None, :2] - negatives[None], negatives[None] - extents[:, None, 2:])
    distances = np.linalg.norm(np.maximum(offsets, 0), axis=-1)
    radius = relative_radius * max(view_shape)
    is_assigned = np.isclose(distances, distances.min(axis=0)) | (distances <= radius)
    return [negatives[keep] for keep in is_assigned]


def _paste_inner_block(out, tiling, halo, tile_id, seg, only_background=False):
    """Paste the inner block of a tile result into 'out'.

    The leading axes of 'out' and 'seg' must match.

    Args:
        out: The full label array. Its last two axes are the in-plane axes.
        tiling: The in-plane tiling.
        halo: The in-plane halo.
        tile_id: The tile of 'seg'.
        seg: The labels of the tile over its outer block.
        only_background: Whether to write only the background pixels of 'out'.
    """
    local, glob = _inner_block_slices(tiling, halo, tile_id)
    lead = (slice(None),) * (out.ndim - 2)
    region, target = seg[lead + local], out[lead + glob]
    write = region != 0
    if only_background:
        write &= target == 0
    target[write] = region[write]


def _find_hand_offs(tiling, halo, tile_id, seg, done, object_id=None, all_slices=False, min_size=50):
    """Find the objects of a tile result that reach into the inner block of a neighbouring tile.

    The halo of a tile overlaps the inner blocks of its neighbours. If the tile predicts an object in that
    overlap, the object goes to the neighbour. The neighbour segments it from its own view.

    Args:
        tiling: The in-plane tiling.
        halo: The in-plane halo.
        tile_id: The tile of 'seg'.
        seg: The labels of the tile over its outer block, (Z, H, W). Z is 1 in 2d.
        done: The (object id, tile id) pairs that already have a result. The function adds the returned hand-offs.
        object_id: The object id of a boolean 'seg'.
        all_slices: Whether to hand off the object on every slice with an overlap, or only on the slice with the
            largest overlap.
        min_size: The minimal size of the overlap on a slice, in pixels. A smaller overlap is not handed off.

    Returns:
        A list of (neighbour, object id, slices, points). The slices index into 'seg'. For each slice, the point
        is the (y, x) pixel of the overlap that is deepest inside the object, local to the outer block of the
        neighbour.
    """
    from bioimage_cpp.distance import distance_transform

    outer = tile_with_halo(tiling, halo, tile_id)
    begin, end = [s.start for s in outer], [s.stop for s in outer]
    hand_offs = []
    for neighbour in tiling.get_block_ids_overlapping_bounding_box(begin, end):
        if neighbour == tile_id:
            continue
        inner = tiling.get_block_with_halo(neighbour, list(halo)).inner_block
        overlap = tuple(
            slice(max(b, int(ib)) - b, min(e, int(ie)) - b) for b, e, ib, ie in zip(begin, end, inner.begin, inner.end)
        )
        if any(s.start >= s.stop for s in overlap):
            continue

        neighbour_outer = tile_with_halo(tiling, halo, neighbour)
        offset = np.array([b - o.start for b, o in zip(begin, neighbour_outer)])

        labels_in_overlap = seg[(slice(None),) + overlap]
        for label in np.unique(labels_in_overlap):
            label_id = int(object_id if seg.dtype == bool else label)
            if label == 0 or (label_id, neighbour) in done:
                continue
            areas = (labels_in_overlap == label).sum(axis=(1, 2))
            zs = np.flatnonzero(areas >= min_size) if all_slices else [int(np.argmax(areas))]
            if len(zs) == 0 or areas[zs[0]] < min_size:
                continue
            points = []
            for z in zs:
                object_mask = seg[z] == label
                # Pad, so that the edge of the outer block counts as the object boundary.
                distances = distance_transform(np.pad(object_mask, 1))[1:-1, 1:-1]
                in_overlap = np.zeros_like(object_mask)
                in_overlap[overlap] = object_mask[overlap]
                distances[~in_overlap] = -1
                points.append(np.array(np.unravel_index(np.argmax(distances), distances.shape)) + offset)
            done.add((label_id, neighbour))
            hand_offs.append((neighbour, label_id, [int(z) for z in zs], points))
    return hand_offs


def _map_hand_offs(
    tiling, halo, sources, done, devices, function, all_slices=False, min_size=50, before_round=None,
):
    """Run the hand-offs of the tile results in rounds, until no object reaches a new tile.

    Args:
        tiling: The in-plane tiling.
        halo: The in-plane halo.
        sources: The (tile id, labels over the outer block (Z, H, W), first slice, object id) of the
            prompted tiles. The object id is None for labels that are the object ids.
        done: The (object id, tile id) pairs that already have a result.
        devices: The devices to run the hand-offs on, see `map_jobs_over_devices`.
        function: Called as `function(worker_id, hand_off)` with a hand-off of `_find_hand_offs` whose slices
            are global. It returns None, or the result of the hand-off as (first slice, boolean (Z, H, W)).
        all_slices: Whether to hand off the objects on every slice with an overlap, see `_find_hand_offs`.
        min_size: The minimal size of the overlap, see `_find_hand_offs`.
        before_round: Optional callback, called with the hand-offs of a round before the round runs.

    Returns:
        The (tile id, object id, first slice, boolean (Z, H, W)) results of the hand-offs.
    """
    def run(worker_id, hand_off):
        with _device_context(devices[worker_id]):
            return function(worker_id, hand_off)

    results = []
    while sources:
        hand_offs = [
            (neighbour, label_id, [z + first for z in zs], points)
            for tile_id, seg, first, object_id in sources
            for neighbour, label_id, zs, points in _find_hand_offs(
                tiling, halo, tile_id, seg, done, object_id=object_id, all_slices=all_slices, min_size=min_size,
            )
        ]
        if before_round is not None and hand_offs:
            before_round(hand_offs)
        sources = []
        for (tile_id, object_id, *_), result in zip(hand_offs, map_jobs_over_devices(devices, hand_offs, run)):
            if result is None or not result[1].any():
                continue
            first, stack = result
            results.append((tile_id, object_id, first, stack))
            sources.append((tile_id, stack, first, object_id))
    return results


def _clone_image_predictor(predictor, model: torch.nn.Module):
    """Copy an image predictor onto a replica model, with per-image state cleared."""
    from micro_sam.v2.util import configure_image_predictor

    replica = copy(predictor)
    replica.__dict__.pop("_micro_sam_predictor_devices", None)  # do not share the source cache
    replica.model = model
    replica.reset_predictor()
    return configure_image_predictor(replica)


def _get_image_predictor_devices(predictor, devices: Devices) -> List[Tuple]:
    """Create and cache one image-predictor replica per selected device."""
    from micro_sam.v2.batched_inference import _prepare_models, _resolve_devices

    resolved_devices = _resolve_devices(predictor.model, devices)
    cache_key = tuple(str(device) for device in resolved_devices)
    cached = getattr(predictor, "_micro_sam_predictor_devices", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]

    predictor_devices = [
        (predictor if model is predictor.model else _clone_image_predictor(predictor, model), device)
        for model, device in _prepare_models(predictor.model, resolved_devices)
    ]
    predictor._micro_sam_predictor_devices = (cache_key, predictor_devices)
    return predictor_devices


def promptable_segmentation_2d(
    predictor,
    image: Optional[np.ndarray] = None,
    points: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    boxes: Optional[np.ndarray] = None,
    masks: Optional[np.ndarray] = None,
    batched: Optional[bool] = None,
):
    """@private"""
    from micro_sam.v2.util import configure_image_predictor
    configure_image_predictor(predictor)

    if image is not None:
        if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
            # Channel-last RGB; 'to_image' handles grayscale and channel-last inputs.
            image = image.transpose(1, 2, 0)

        from micro_sam.v2.normalization import to_image
        from micro_sam.v2.util import encode_image, model_norm_percentiles
        encode_image(predictor, to_image(image, model_norm_percentiles(predictor)))

    have_points = points is not None and len(points) > 0
    have_boxes = boxes is not None and len(boxes) > 0
    if have_points:
        assert len(points) == len(labels)

    if not have_points and not have_boxes:
        return

    # Batched multi-object segmentation: each positive point and each box defines a separate object.
    if batched:
        points = np.asarray(points) if have_points else np.zeros((0, 2))
        labels = np.asarray(labels) if have_points else np.zeros((0,), dtype=int)
        boxes = boxes if have_boxes else []
        positives = points[labels == 1]
        negatives = assign_negative_points(points[labels != 1], positives, boxes, predictor._orig_hw[0])
        return _batched_promptable_segmentation_2d(predictor, positives, negatives, boxes, masks)

    # SAM2 concatenates boxes and points along the prompt axis, so boxes cannot share a point batch.
    if have_points and have_boxes and len(boxes) > 1:
        print("Point prompts can only be combined with a single box/shape prompt. Skipping segmentation.")
        return None

    # A polygon or ellipse yields a filled mask, which SAM2 takes as a low-res logit prompt.
    if masks is not None and any(m is not None for m in masks):
        return _promptable_segmentation_2d_with_masks(predictor, points, labels, boxes, masks)

    kwargs = {}
    if have_points:
        kwargs["point_coords"] = points[:, ::-1].copy()  # Contiguous, which torch wants.
        kwargs["point_labels"] = labels
    if have_boxes:
        shape = predictor._orig_hw[0]
        kwargs["box"] = np.array([_process_box(b, shape) for b in boxes])

    masks, scores, logits = predictor.predict(
        multimask_output=False,  # NOTE: Hard-coded to 'False' atm.
        **kwargs
    )

    n_points = len(points) if have_points else 0
    n_boxes = len(boxes) if have_boxes else 0

    if n_points > 1 or n_boxes > 1:  # Has more than one object, expected instance segmentation.
        out = np.zeros(masks.shape[-2:])
        for i, curr_mask in enumerate(masks, start=1):
            out[curr_mask.squeeze() > 0] = i
    else:
        out = masks.squeeze()

    # HACK: Hard-code the expected data type for labels for napari labels layer: uint8
    out = out.astype("uint8")

    return out


def _mask_prompt(predictor, mask):
    """Compute the low-res logit prompt of a mask for the image that is set on the predictor.

    The embeddings of a tile come from the tile padded to its full size, see
    `micro_sam.v2.transforms.resize.TileSize`. The mask of a tile covers the tile inside of the image,
    so it is put into the padded tile first.
    """
    size = predictor._orig_hw[0]
    if isinstance(size, TileSize):
        mask = np.pad(np.asarray(mask), size.padding)
    return _compute_logits_from_mask(mask)


def _promptable_segmentation_2d_with_masks(predictor, points, labels, boxes, masks):
    """Single-image promptable segmentation that uses polygon/ellipse mask prompts.

    A napari polygon or ellipse yields both a bounding box and a filled mask (from
    'shape_layer_to_prompts'); the mask is passed to SAM2 as a low-res logit prompt ('mask_input')
    alongside its box, mirroring the SAM v1 behaviour. Objects are segmented one at a time (as in v1)
    so a mask prompt only conditions its own object.
    """
    shape = predictor._orig_hw[0]
    have_points = points is not None and len(points) > 0
    have_boxes = boxes is not None and len(boxes) > 0

    def _predict_one(box=None, mask=None, extra_points=None, extra_labels=None):
        kwargs = {"multimask_output": False}
        if box is not None:
            kwargs["box"] = np.array([_process_box(box, shape)])
        if mask is not None:
            kwargs["mask_input"] = _mask_prompt(predictor, mask)
        if extra_points is not None and len(extra_points) > 0:
            kwargs["point_coords"] = extra_points[:, ::-1].copy()
            kwargs["point_labels"] = extra_labels
        out_masks, _, _ = predictor.predict(**kwargs)
        return out_masks.squeeze()

    # Points with a single shape; the caller has already rejected more than one box.
    if have_points and have_boxes:
        seg = _predict_one(box=boxes[0], mask=masks[0], extra_points=points, extra_labels=labels)
        return (seg > 0).astype("uint8")

    # One object per shape (each box, with its mask if it is a polygon/ellipse).
    out = np.zeros(tuple(shape), dtype="uint8")
    for seg_id, (box, mask) in enumerate(zip(boxes, masks), 1):
        seg = _predict_one(box=box, mask=mask)
        out[seg > 0] = seg_id
    return out


def _batched_promptable_segmentation_2d(predictor, positives, negatives, boxes, masks=None):
    """Batched 2D segmentation where each positive point and each box defines a separate object.

    'negatives' holds the negative points of each object, see 'assign_negative_points'. A box that comes
    from a polygon/ellipse (its entry in 'masks' is not None) also carries a soft mask-logit cue.
    """
    shape = predictor._orig_hw[0]
    n_points, n_objects = len(positives), len(positives) + len(boxes)
    if n_objects == 0:
        return None

    # SAM2 needs the same number of points for each object of a batch, and a batch shares one 'mask_input'.
    batches = {}
    for index in range(n_objects):
        is_box = index >= n_points
        has_mask = is_box and masks is not None and masks[index - n_points] is not None
        batches.setdefault((is_box, len(negatives[index]), index if has_mask else None), []).append(index)

    seg = np.zeros(tuple(shape), dtype="uint32")
    for (is_box, n_negatives, mask_index), indices in batches.items():
        kwargs = {"multimask_output": False}
        point_coords = np.stack([np.asarray(negatives[i]).reshape(-1, 2) for i in indices])
        point_labels = np.zeros((len(indices), n_negatives), dtype=int)
        if is_box:
            kwargs["box"] = np.array([_process_box(boxes[i - n_points], shape) for i in indices])
            if mask_index is not None:
                kwargs["mask_input"] = _mask_prompt(predictor, np.asarray(masks[mask_index - n_points]))
        else:
            point_coords = np.concatenate([np.stack([positives[i] for i in indices])[:, None], point_coords], axis=1)
            point_labels = np.concatenate([np.ones((len(indices), 1), dtype=int), point_labels], axis=1)
        if point_coords.shape[1] > 0:
            # Reverse the last axis to convert (row, col) to the (x, y) convention SAM2 expects.
            kwargs["point_coords"] = point_coords[..., ::-1].copy()
            kwargs["point_labels"] = point_labels

        out_masks, _, _ = predictor.predict(**kwargs)
        # A single object is returned as (C, H, W).
        out_masks = np.asarray(out_masks).reshape(len(indices), -1, *shape)
        for index, out_mask in zip(indices, out_masks):
            # Higher object IDs win overlaps regardless of batch order.
            np.maximum(seg, index + 1, out=seg, where=out_mask[0] > 0)
    return seg


def tiled_promptable_segmentation_2d(
    predictor,
    image_embeddings: dict,
    points: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    boxes: Optional[np.ndarray] = None,
    masks: Optional[np.ndarray] = None,
    batched: Optional[bool] = None,
    devices: Devices = None,
    extend_over_tiles: bool = True,
    min_hand_off_size: int = 50,
):
    """Tiled 2d promptable segmentation for the SAM2 image predictor.

    Routes the prompts to the tile-column they fall in, sets that tile's precomputed embeddings on
    the predictor (via `set_precomputed`), runs `promptable_segmentation_2d` on the tile, and
    stitches the per-tile mask into the full image. Points are in (y, x) order, as passed by the
    annotator. Same return convention as `promptable_segmentation_2d`.

    In batched mode, each positive point and each box is one object with a global id, in the same order as
    without tiling.

    A negative point goes to every prompted tile whose outer block holds it. In batched mode, it corrects only
    the objects near to it, see `assign_negative_points`.

    With 'extend_over_tiles', a tile can predict an object in the inner block of a neighbouring tile. Then the
    neighbour segments the object again from a positive point in the overlap, and so on until the object ends.
    Without it, the tile borders cut the objects. 'min_hand_off_size' is the minimal size of the object in the
    inner block of the neighbour, in pixels.

    Independent active tiles run concurrently on persistent predictor replicas. By default all
    visible CUDA devices are used; pass `devices` to select or restrict them.
    """
    from bioimage_cpp.utils import Blocking

    from micro_sam.v2.util import configure_image_predictor, set_precomputed

    feats = image_embeddings["features"]
    shape = tuple(int(s) for s in feats.attrs["shape"])
    tile_shape = tuple(int(s) for s in feats.attrs["tile_shape"])
    halo = tuple(int(s) for s in feats.attrs["halo"])
    tiling = Blocking([0, 0], list(shape), list(tile_shape))

    have_points = points is not None and len(points) > 0
    have_boxes = boxes is not None and len(boxes) > 0
    if not have_points and not have_boxes:
        return None

    points = np.asarray(points).reshape(-1, 2) if have_points else np.zeros((0, 2))
    labels = np.asarray(labels) if have_points else np.zeros((0,), dtype=int)
    negatives = points[labels != 1]

    # Grouped by tile, so an object is segmented in every tile that holds one of its prompts.
    # Points are (y, x), boxes (y0, x0, y1, x1), and a mask is cropped to the tile's outer block.
    # In batched mode, each positive point and then each box is one object with its own global id.
    positives = points[labels == 1]
    tile_points, tile_point_ids, tile_boxes, tile_masks, tile_box_ids = {}, {}, {}, {}, {}
    for point_id, point in enumerate(positives, start=1):
        tid = _tile_index_for(tiling, halo, int(round(point[0])), int(round(point[1])))
        tile_points.setdefault(tid, []).append(point)
        tile_point_ids.setdefault(tid, []).append(point_id)
    if have_boxes:
        for bidx, box in enumerate(boxes):
            box = np.asarray(box)
            box_mask = masks[bidx] if masks is not None else None
            box_id = len(positives) + bidx + 1 if batched else bidx + 1
            # A box can span several tiles. Segment its clipped portion in each.
            for tid, clipped in _box_to_tiles(tiling, halo, box).items():
                tile_boxes.setdefault(tid, []).append(clipped)
                tile_box_ids.setdefault(tid, []).append(box_id)
                tile_masks.setdefault(tid, []).append(
                    None if box_mask is None else _crop_mask_to_tile(tiling, halo, tid, box_mask)
                )

    # Assign the negative points in the image and not per tile, because the nearest object can be in another tile.
    object_negatives = assign_negative_points(
        negatives, positives, boxes if have_boxes else [], _get_view_shape(shape, tile_shape, halo)
    ) if batched else None

    def negatives_in(tile_id, object_id=None, inner_only=False):
        """Return the negative points in the outer (or inner) block of a tile, local to its outer block."""
        outer = tile_with_halo(tiling, halo, tile_id)
        region = _inner_block_slices(tiling, halo, tile_id)[1] if inner_only else outer
        candidates = negatives if object_id is None else object_negatives[object_id - 1]
        return candidates[_points_in_block(candidates, region)] - np.array([s.start for s in outer])

    tile_jobs = []
    for tile_id in sorted(set(tile_points) | set(tile_boxes)):
        tboxes = tile_boxes.get(tile_id, [])
        y0, x0 = (s.start for s in tile_with_halo(tiling, halo, tile_id))
        tpoints = np.asarray(tile_points.get(tile_id, [])).reshape(-1, 2) - np.array([y0, x0])
        local_boxes = [b - np.array([y0, x0, y0, x0]) for b in tboxes]
        if batched:
            tile_ids = tile_point_ids.get(tile_id, []) + tile_box_ids.get(tile_id, [])
            tnegatives = [negatives_in(tile_id, object_id) for object_id in tile_ids]
        else:
            # SAM2 rejects points with several boxes, so such a tile gets only the negative points of its inner block.
            tnegatives = negatives_in(tile_id, inner_only=len(tboxes) > 1)
        tile_jobs.append((tile_id, tpoints, tnegatives, local_boxes, tile_masks.get(tile_id)))

    predictor_devices = _get_image_predictor_devices(predictor, devices)
    inference_devices = [device for _, device in predictor_devices]

    def run_prompts(worker_id, job):
        tile_id, local_positives, local_negatives, local_boxes, local_masks = job
        local_predictor, _ = predictor_devices[worker_id]
        set_precomputed(local_predictor, image_embeddings, tile_id=tile_id)
        if batched:
            configure_image_predictor(local_predictor)
            tile_seg = _batched_promptable_segmentation_2d(
                local_predictor, local_positives, local_negatives, local_boxes, local_masks
            )
        else:
            local_labels = np.array([1] * len(local_positives) + [0] * len(local_negatives), dtype=int)
            tile_seg = promptable_segmentation_2d(
                local_predictor, points=np.concatenate([local_positives, local_negatives]), labels=local_labels,
                boxes=local_boxes, masks=local_masks,
            )
        if tile_seg is None:
            return None
        tile_seg = np.asarray(tile_seg, dtype="uint32")
        # The tile counts its objects from 1, so map them back to the global ids.
        if batched:
            tile_ids = tile_point_ids.get(tile_id, []) + tile_box_ids.get(tile_id, [])
            tile_seg = np.array([0] + tile_ids, dtype="uint32")[tile_seg]
        elif tile_id in tile_box_ids:
            tile_seg = np.array([0] + tile_box_ids[tile_id], dtype="uint32")[tile_seg]
        return tile_seg

    def run_hand_off(worker_id, hand_off):
        tile_id, object_id, _, (point,) = hand_off
        local_predictor, _ = predictor_devices[worker_id]
        set_precomputed(local_predictor, image_embeddings, tile_id=tile_id)
        tile_negatives = negatives_in(tile_id, object_id if batched else None)
        seg = promptable_segmentation_2d(
            local_predictor, points=np.concatenate([point[None], tile_negatives]),
            labels=np.concatenate([[1], np.zeros(len(tile_negatives), dtype=int)]),
        )
        return 0, seg[None] > 0

    out = np.zeros(shape, dtype="uint32")
    # Each tile writes only its inner block. A neighbour segments the part of an object in its own inner block.
    sources, done = [], set()
    for (tile_id, *_), tile_seg in zip(tile_jobs, map_jobs_over_devices(inference_devices, tile_jobs, run_prompts)):
        if tile_seg is None:
            continue
        _paste_inner_block(out, tiling, halo, tile_id, tile_seg)
        sources.append((tile_id, tile_seg[None], 0, None))
        done.update((int(object_id), tile_id) for object_id in np.unique(tile_seg) if object_id != 0)
    if not sources:
        return None

    if extend_over_tiles:
        hand_offs = _map_hand_offs(
            tiling, halo, sources, done, inference_devices, run_hand_off, min_size=min_hand_off_size,
        )
        for tile_id, object_id, _, stack in hand_offs:
            # The objects prompted in this tile take priority over a handed-off one.
            _paste_inner_block(out, tiling, halo, tile_id, stack[0].astype("uint32") * object_id, only_background=True)

    return out


class PromptableSegmentation3D:
    """Promptable segmentation class for volumetric data.
    """
    # On the class, so that an instance built without '__init__' still reads it.
    release_stale_mask_memory = False

    def __init__(
        self, predictor, volume, volume_embeddings, device=None,
        offload_state_to_cpu=None, max_cached_frames=None, release_stale_mask_memory=False,
    ):
        from micro_sam.v2.util import _get_device
        self.predictor = predictor
        self.volume = volume
        self.volume_embeddings = volume_embeddings
        # 'device=None' uses the predictor's auto-detected device.
        self.device = device
        # Bounds device memory on cuda. Off on mps: unified memory saves nothing, and SAM2's
        # non-blocking transfer back races there, which gives intermittent garbage masks.
        is_mps = device_type(_get_device(device)) == "mps"
        self.offload_state_to_cpu = (not is_mps) if offload_state_to_cpu is None else offload_state_to_cpu
        # A pass walks every slice, so a feature cache shorter than the volume is never hit.
        self.max_cached_frames = max_cached_frames
        # Saves device memory, but only for a caller that resets the tracking before prompting again.
        self.release_stale_mask_memory = release_stale_mask_memory

        if self.volume.ndim not in (3, 4):
            raise AssertionError(f"The volume must be (Z, Y, X) or (Z, Y, X, C), got shape {self.volume.shape}")

        self.init_predictor()

        # What the SAM2 state already holds, so a re-run pushes only the newly placed prompts.
        self._pushed_points = {}  # (object_id, frame_id) -> set of (y, x, label)
        self._pushed_boxes = {}  # (object_id, frame_id) -> set of box corner tuples
        self._pushed_masks = {}  # (object_id, frame_id) -> mask digest -> prepared mask
        # Successful predictor calls in their original order and batching. The active maps above
        # deliberately omit prompts that SAM2 replaced; the history retains their decoder effects.
        self._prompt_history = []
        # Signature of the prompt set of the previous round, see 'sync_prompt_state'.
        self._prompt_signatures = set()
        self._image_style_trafo = None  # Built lazily for the per-slice mask refinement.

    def init_predictor(self):
        self.inference_state = self.predictor.init_state(
            volume=self.volume, volume_embeddings=self.volume_embeddings, device=self.device,
            offload_state_to_cpu=self.offload_state_to_cpu, max_cached_frames=self.max_cached_frames,
        )

    def _clear_pushed_prompts(self):
        # The dedup bookkeeping describes the SAM2 state, so it must never outlive it.
        self._pushed_points = {}
        self._pushed_boxes = {}
        self._pushed_masks = {}
        self._prompt_history = []
        self._prompt_signatures = set()

    def _prompted_keys(self):
        """The (object_id, frame_id) keys of all prompts in the current state."""
        return (*self._pushed_points, *self._pushed_boxes, *self._pushed_masks)

    def _anchor_per_object(self):
        """The earliest slice each object is conditioned on, keyed by its object id."""
        anchors = {}
        for object_id, frame_id in self._prompted_keys():
            anchors[object_id] = min(anchors.get(object_id, frame_id), frame_id)
        return anchors

    def _correction_keys(self):
        """Return the (object_id, frame_id) keys with only negative points, for objects with positive prompts."""
        cued = {*self._pushed_boxes, *self._pushed_masks}
        cued.update(key for key, points in self._pushed_points.items() if any(label == 1 for *_, label in points))
        cued_objects = {object_id for object_id, _ in cued}
        return {key for key in self._pushed_points if key not in cued and key[0] in cued_objects}

    def _plan_propagation(self):
        """Return the objects of each propagation pass and the keys of the corrections that need a second pass.

        SAM2 segments a slice that it did not track yet from the prompts of this slice alone, without the memory
        of the other slices. Negative points alone then give an empty mask, which also removes the object from
        the slices around it. So this function propagates the positive prompts before it adds such a correction.
        """
        groups = {}
        for object_id, frame_id in self._anchor_per_object().items():
            groups.setdefault(frame_id, []).append(object_id)

        corrections = self._correction_keys()
        # Several groups always start from a fresh state. One group keeps the slices that it tracked before.
        if corrections and len(groups) == 1:
            object_index = self.inference_state["obj_id_to_idx"]
            tracked = self.inference_state["frames_tracked_per_obj"]
            if all(frame_id in tracked[object_index[object_id]] for object_id, frame_id in corrections):
                corrections = set()
        return list(groups.values()), corrections

    def _replay_prompts(self, snapshot, object_ids, skip_keys=()):
        """Replay these objects' successful predictor operations onto a fresh state, except those in 'skip_keys'.

        The snapshot is taken before the first replay, because resetting the state also clears the
        history this reads, and a later group's prompts would be gone by then. Preserving operation
        order, point batching and replacement flags is necessary because SAM2 feeds the previous
        decoder logits into the next point/box operation.
        """
        self.reset_predictor()
        skip_output = getattr(self.predictor, "skip_prompt_output", None)
        with (skip_output() if skip_output is not None else contextlib.nullcontext()):
            for operation in snapshot:
                if operation.object_id in object_ids and (operation.object_id, operation.frame_id) not in skip_keys:
                    self._apply_prompt_operation(operation)

    def _apply_prompt_operation(self, operation):
        """Apply and record one predictor operation, updating active state only after it succeeds."""
        operation = operation.copied()
        key = (operation.object_id, operation.frame_id)

        if operation.kind == "points_or_box":
            if operation.box is not None and not operation.clear_old_points:
                raise ValueError("SAM2 requires 'clear_old_points=True' whenever a box is given.")
            kwargs = {}
            if operation.points is not None and len(operation.points):
                if operation.point_labels is None or len(operation.points) != len(operation.point_labels):
                    raise AssertionError("The number of points and labels do not match.")
                # SAM2 expects (x, y). This unconditional copy also removes negative strides for a
                # single point, whose reversed view numpy can otherwise still call contiguous.
                kwargs["points"] = np.array(operation.points[:, ::-1], dtype="float32")
                kwargs["labels"] = np.array(operation.point_labels, dtype="int32")
            if operation.box is not None:
                kwargs["box"] = np.array([_process_box(operation.box, self.volume.shape[1:3])])
            if not kwargs:
                return

            self.predictor.add_new_points_or_box(
                inference_state=self.inference_state,
                frame_idx=operation.frame_id,
                obj_id=operation.object_id,
                clear_old_points=operation.clear_old_points,
                **kwargs,
            )

            # Mirror SAM2's mutually exclusive active input maps. A replacement discards the active
            # point/box set, but its earlier decoder effect remains in '_prompt_history'.
            if operation.clear_old_points:
                self._pushed_points.pop(key, None)
                self._pushed_boxes.pop(key, None)
            self._pushed_masks.pop(key, None)
            if operation.points is not None and len(operation.points):
                seen = self._pushed_points.setdefault(key, set())
                for (y, x), label in zip(operation.points, operation.point_labels):
                    seen.add((int(round(float(y))), int(round(float(x))), int(label)))
            if operation.box is not None:
                signature = tuple(np.round(operation.box).astype(int).tolist())
                self._pushed_boxes.setdefault(key, set()).add(signature)

        elif operation.kind == "mask":
            if operation.mask is None or operation.mask_signature is None:
                raise ValueError("A mask operation requires a prepared mask and its signature.")
            self.predictor.add_new_mask(
                inference_state=self.inference_state,
                frame_idx=operation.frame_id,
                obj_id=operation.object_id,
                mask=operation.mask,
            )
            self._pushed_points.pop(key, None)
            self._pushed_boxes.pop(key, None)
            self._pushed_masks[key] = {operation.mask_signature: operation.mask.copy()}
        else:
            raise ValueError(f"Unknown prompt operation kind '{operation.kind}'.")

        self._prompt_history.append(operation)

    def sync_prompt_state(self, signatures):
        """Discard the persistent state when prompts were removed or changed since the last round.

        The dedup in 'add_*_prompts' only detects added prompts. Additive refinement (the current
        prompts are a superset of the previous ones) therefore keeps the state and pushes just the
        new prompts, while a removal, relabel or move replays everything from scratch.

        Args:
            signatures: Hashable descriptors of every prompt currently in the annotation layers.
        """
        signatures = set(signatures)
        if not self._prompt_signatures.issubset(signatures):
            self.reset_predictor()
        self._prompt_signatures = signatures

    def release(self):
        """Drop the tracked objects and the cached slice features, keeping the allocator's cache.

        What a caller that builds another state of the same size on this device right afterwards
        needs: the blocks go back to the caching allocator, which hands them to the next state.
        Emptying that cache instead would make every rebuild pay for a fresh allocation.
        """
        self.predictor.reset_state(self.inference_state)
        self._clear_pushed_prompts()
        # 'reset_state' clears the tracking outputs, not the cached features or the encoding they share.
        self.inference_state["cached_features"] = {}
        self.inference_state.pop("shared_pos_enc", None)

    def reset_predictor(self):
        self.release()
        _free_device_memory()

    def reset_tracking(self):
        """Clear the tracked objects, keeping the features of the volume they were tracked on.

        What a further propagation pass over the same volume needs, and all it needs: those features
        are a function of the volume's embeddings, not of the objects. `reset_predictor` drops them
        as well and hands the memory back to the allocator, which together cost more than the passes
        themselves once there are many. The cache stays bounded by MAX_CACHED_FRAMES either way.
        """
        self.predictor.reset_state(self.inference_state)
        self._clear_pushed_prompts()

    def get_progress_total(self, z_range=None):
        """Return the number of slice propagation steps for the requested z range.

        Objects conditioned on different slices take one propagation pass each. A correction on a slice that
        SAM2 did not track yet takes a second pass, see 'propagate_prompts'.
        """
        slices = int(self.volume.shape[0]) if z_range is None else int(z_range[1] - z_range[0] + 1)
        groups, corrections = self._plan_propagation()
        corrected_objects = {object_id for object_id, _ in corrections}
        n_corrected = sum(not corrected_objects.isdisjoint(object_ids) for object_ids in groups)
        return slices * max(1, len(groups) + n_corrected)

    def _broadcast(self, value, n):
        """Broadcast a scalar frame/object id to a length-'n' list (or validate a length-1 or -'n'
        sequence). Guards against the earlier bug where a single frame id zipped against several
        points silently dropped all but the first point."""
        if isinstance(value, (list, tuple, np.ndarray)):
            values = [int(v) for v in value]
            if len(values) == 1:
                values = values * n
            if len(values) != n:
                raise ValueError(f"Expected 1 or {n} ids, got {len(values)}.")
            return values
        return [int(value)] * n

    def add_point_prompts(
        self,
        frame_ids: Union[int, List[int]],
        points: np.ndarray,
        point_labels: np.ndarray,
        object_id: Optional[Union[List[int], int]] = None,
        multiple_objects: bool = False,  # Enables multi-object segmentation.
    ):
        """Add point prompts (in (y, x) order) to the persistent SAM2 state, one object at a time.

        Several points can be added in a single call. A point already pushed in an earlier call (same
        object, frame, rounded position and label) is skipped, so re-running with the full prompt set
        only pushes newly placed points. New points are appended ('clear_old_points=False') so they
        correct the running segmentation instead of replacing it.
        """
        if multiple_objects and object_id is not None:
            raise ValueError("Cannot enable multi-object segmentation and also pass a fixed object id.")
        if points is None or len(points) == 0:
            return

        points = np.asarray(points)
        point_labels = np.asarray(point_labels)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("'points' must have shape (N, 2).")
        if len(points) != len(point_labels):
            raise AssertionError("The number of points and labels do not match.")

        n = len(points)
        frame_ids = self._broadcast(frame_ids, n)
        object_ids = self._broadcast(1 if object_id is None else object_id, n)

        # The per-prompt masks are not read here, and consolidating them costs more than the prompt.
        skip_output = getattr(self.predictor, "skip_prompt_output", None)
        with (skip_output() if skip_output is not None else contextlib.nullcontext()):
            for frame_id, (y, x), label, obj_id in zip(frame_ids, points, point_labels, object_ids):
                signature = (int(round(float(y))), int(round(float(x))), int(label))
                if signature in self._pushed_points.get((obj_id, frame_id), set()):
                    continue
                self._apply_prompt_operation(
                    _PromptOperation(
                        kind="points_or_box", frame_id=frame_id, object_id=obj_id,
                        clear_old_points=False,
                        points=np.array([[y, x]], dtype="float32"),
                        point_labels=np.array([label], dtype="int32"),
                    )
                )

    def add_prompt_set(
        self,
        frame_id: int,
        points: Optional[np.ndarray] = None,
        point_labels: Optional[np.ndarray] = None,
        box: Optional[np.ndarray] = None,
        object_id: int = 1,
        clear_old_points: bool = True,
    ):
        """Condition one object on a whole prompt set at once, in a single SAM2 call.

        'add_point_prompts' pushes one point at a time, and 'add_box_prompts' pushes a box and then
        replays the points it had to clear. That is what an annotator placing corrections needs: each
        push returns the running segmentation, and re-running only sends what is new. A caller that
        has the whole set up front pays for it, because every push re-runs the mask decoder on the
        conditioning frame - eight of them for a box and seven points. SAM2 takes the set in one
        call instead, with the box as the first two coordinates, which is also the order it wants.

        The prompts are recorded in the same bookkeeping the incremental methods use, so the anchor
        of each object and a replay onto a fresh state still see them.

        Args:
            frame_id: The slice to condition.
            points: The points, (N, 2) in (y, x) order. None conditions on the box alone.
            point_labels: One label per point: 1 positive, 0 negative.
            box: An optional box, in (y0, x0, y1, x1) order.
            object_id: The object being conditioned.
            clear_old_points: Whether the push replaces what this object already carries on the
                frame. SAM2 requires it whenever a box is given. False appends, which is how a
                points-only push is added after a box.
        """
        has_points = points is not None and len(points) > 0
        if not has_points and box is None:
            return
        frame_id, object_id = int(frame_id), int(object_id)
        if box is not None and not clear_old_points:
            # Validate before touching bookkeeping or invoking SAM2, whose implementation rejects
            # this combination as well.
            raise ValueError("SAM2 requires 'clear_old_points=True' whenever a box is given.")

        normalized_points, normalized_labels = None, None
        if has_points:
            points = np.asarray(points, dtype="float32").reshape(-1, 2)
            if point_labels is None:
                raise ValueError("'point_labels' is required when points are given.")
            point_labels = np.asarray(point_labels, dtype="int32").reshape(-1)
            if len(points) != len(point_labels):
                raise AssertionError("The number of points and labels do not match.")
            normalized_points, normalized_labels = points, point_labels
        normalized_box = None if box is None else np.asarray(box, dtype="float32").reshape(4)

        # The preview mask is discarded, as in the incremental methods.
        skip_output = getattr(self.predictor, "skip_prompt_output", None)
        with (skip_output() if skip_output is not None else contextlib.nullcontext()):
            self._apply_prompt_operation(
                _PromptOperation(
                    kind="points_or_box", frame_id=frame_id, object_id=object_id,
                    clear_old_points=bool(clear_old_points),
                    points=normalized_points, point_labels=normalized_labels, box=normalized_box,
                )
            )

    def add_box_prompts(
        self,
        frame_ids: Union[int, List[int]],
        boxes: Optional[np.ndarray] = None,
        object_id: Optional[Union[int, List[int]]] = None,
    ):
        """Add box prompts (in (y0, x0, y1, x1) order) to the persistent SAM2 state.

        A box is pushed at most once per (object, frame); re-running with the same box is a no-op.
        SAM2 requires the box before any point on the same object/frame, so a box clears existing
        points ('clear_old_points=True'); we re-add any already-pushed points afterwards so a box and
        its correction points combine regardless of the order they were drawn in.
        """
        if boxes is None or len(boxes) == 0:
            return

        boxes = [np.asarray(b) for b in boxes]
        n = len(boxes)
        frame_ids = self._broadcast(frame_ids, n)
        object_ids = self._broadcast(1 if object_id is None else object_id, n)

        # As in 'add_point_prompts': the preview mask each push returns is discarded here, and
        # consolidating it costs a pass over every object of the state.
        skip_output = getattr(self.predictor, "skip_prompt_output", None)
        with (skip_output() if skip_output is not None else contextlib.nullcontext()):
            for frame_id, box, obj_id in zip(frame_ids, boxes, object_ids):
                key = (obj_id, frame_id)
                signature = tuple(np.round(box).astype(int).tolist())
                if signature in self._pushed_boxes.get(key, set()):
                    continue
                existing_points = sorted(self._pushed_points.get(key, set()))
                self._apply_prompt_operation(
                    _PromptOperation(
                        kind="points_or_box", frame_id=frame_id, object_id=obj_id,
                        clear_old_points=True, box=np.asarray(box, dtype="float32").reshape(4),
                    )
                )
                for y, x, label in existing_points:
                    self._apply_prompt_operation(
                        _PromptOperation(
                            kind="points_or_box", frame_id=frame_id, object_id=obj_id,
                            clear_old_points=False,
                            points=np.array([[y, x]], dtype="float32"),
                            point_labels=np.array([label], dtype="int32"),
                        )
                    )

    def _prepare_mask(self, mask):
        """Bring a full-resolution 2d boolean mask into the padded-square frame the video predictor
        sees, so SAM2's own (direct) resize inside 'add_new_mask' is a no-op and the mask stays
        aligned with the resize-longest-side + pad the frames use."""
        mask = np.asarray(mask).astype(bool)
        target = self.predictor.image_size
        if mask.shape[-2:] == (target, target):
            return mask
        prepared, _ = resize_longest_side_and_pad_spatial_numpy(mask, target, is_label=True)
        return prepared.astype(bool)

    def add_mask_prompts(
        self,
        frame_ids: Union[int, List[int]],
        masks: Optional[List[np.ndarray]] = None,
        object_id: Optional[Union[int, List[int]]] = None,
        refine: bool = True,
    ):
        """Add mask prompts (full-resolution 2d boolean masks) to the persistent SAM2 state.

        A napari polygon or ellipse is filled into a mask (from 'shape_layer_to_prompts'). We first
        refine the drawn shape into the object on its seed frame (box + soft mask-logit cue, as in
        the per-slice path), then seed propagation with the refined mask - so the seed slice matches
        the per-slice result instead of reproducing the raw outline. SAM2's video predictor conditions
        a frame on either a mask or points/box (not both), so a mask prompt does not combine with
        points on the same object/frame. A mask already pushed (same object, frame, content) is
        skipped so re-runs only add newly drawn masks.

        Args:
            frame_ids: The slice each mask conditions, one per mask or one for all of them.
            masks: The masks, at the volume's full resolution.
            object_id: The object each mask belongs to, one per mask or one for all of them.
            refine: Whether to refine each mask into the object on its frame first. True for a shape
                somebody drew; False for a mask that is already a prediction for this frame, which a
                second refinement would only pull away from what it was accepted as.
        """
        if masks is None or len(masks) == 0:
            return

        masks = [np.asarray(m) for m in masks]
        n = len(masks)
        frame_ids = self._broadcast(frame_ids, n)
        object_ids = self._broadcast(1 if object_id is None else object_id, n)

        # As in 'add_point_prompts': the preview mask each push returns is discarded here, and
        # consolidating it costs a pass over every object of the state.
        skip_output = getattr(self.predictor, "skip_prompt_output", None)
        with (skip_output() if skip_output is not None else contextlib.nullcontext()):
            for frame_id, mask, obj_id in zip(frame_ids, masks, object_ids):
                key = (obj_id, frame_id)
                # A stable digest, so the signature does not change between processes.
                signature = hashlib.sha1(np.ascontiguousarray(mask).tobytes()).hexdigest()
                if signature in self._pushed_masks.get(key, {}):
                    continue

                # Refined on the seed frame first, so the propagation starts from the object rather
                # than from the drawn shape. The box is the filled mask's extent.
                ys, xs = np.nonzero(mask)
                if len(ys) == 0:
                    continue
                if refine:
                    box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype="float32")  # (x0,y0,x1,y1)
                    mask = self._image_style_predict(frame_id, box=box, mask=mask)

                prepared = self._prepare_mask(mask)
                self._apply_prompt_operation(
                    _PromptOperation(
                        kind="mask", frame_id=frame_id, object_id=obj_id,
                        mask_signature=signature, mask=prepared,
                    )
                )

    def _propagate_in_direction(
        self,
        reverse,
        update_progress=None,
        early_stop_patience=None,
        z_range=None,
        seen_frames=None,
        mask_threshold=0.0,
        return_logits=False,
        verbose=True,
    ):
        """Run SAM2 propagation in one temporal direction, optionally stopping early.

        Each step of the SAM2 video predictor runs the full memory attention and mask decoder
        for one frame, which is the dominant cost of volumetric segmentation (especially on CPU).
        Early stopping reads the masks we already compute and breaks out of the propagation once
        the object has clearly left the volume, so we do not keep running the network on frames
        that no longer contain the object.

        Args:
            reverse: Propagate backwards in time (towards lower slice indices) if True.
            update_progress: Optional callback invoked with the number of newly processed frames.
            early_stop_patience: If given, stop this direction after this many consecutive frames
                in which every tracked object's mask is empty (i.e. the object has left the volume).
                Only slices past the outermost prompted slice in this direction count, so propagation
                always reaches every prompted slice. 'None' disables early stopping and propagates
                to the end of the volume.
            z_range: If given, an inclusive '(z_min, z_max)' bound on the slice indices propagation
                may cover. Propagation stops at the range edge in this direction. 'None' propagates
                to the end of the volume.
            seen_frames: Optional set of already-counted frame indices, shared across both directions,
                so a frame processed in both (the conditioning frame) advances 'update_progress' once.
            mask_threshold: The logit threshold that binarizes the masks. Early stopping uses it too.
            return_logits: Return the float32 mask logits instead of the boolean masks.
            verbose: Whether to show a terminal progress bar over the frames.

        Returns:
            Mapping from frame index to per-object boolean masks (or logits), in the order frames were yielded.
        """
        video_segments = {}
        consecutive_empty = 0
        if early_stop_patience is not None:
            prompted_frames = [frame_id for _, frame_id in self._prompted_keys()]
            if reverse:
                outermost_prompt = min(prompted_frames, default=float("inf"))
            else:
                outermost_prompt = max(prompted_frames, default=-1)
        for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(
            self.inference_state, reverse=reverse, release_stale_mask_memory=self.release_stale_mask_memory,
            verbose=verbose,
        ):
            # Hard z-range bound: stop once propagation would leave the user-selected slice range.
            if z_range is not None and not (z_range[0] <= out_frame_idx <= z_range[1]):
                break

            # One transfer for the whole frame, rather than a host round trip per object.
            if return_logits:
                logits = out_mask_logits.float().cpu().numpy()
                binary = logits > mask_threshold
            else:
                binary = (out_mask_logits > mask_threshold).cpu().numpy()
            frame_output = logits if return_logits else binary
            video_segments[out_frame_idx] = {obj_id: frame_output[i] for i, obj_id in enumerate(out_obj_ids)}
            # Counted once across both directions, which both yield the conditioning frame.
            if update_progress is not None and (seen_frames is None or out_frame_idx not in seen_frames):
                update_progress(1)
            if seen_frames is not None:
                seen_frames.add(out_frame_idx)

            # A run of empty frames, not one: SAM2 can drop a mask momentarily and recover it.
            if early_stop_patience is not None and (
                out_frame_idx < outermost_prompt if reverse else out_frame_idx > outermost_prompt
            ):
                frame_is_empty = not binary.any()
                consecutive_empty = consecutive_empty + 1 if frame_is_empty else 0
                if consecutive_empty >= early_stop_patience:
                    break

            # The edge slice is stored, so stop before the predictor pays for a discarded frame.
            if z_range is not None and out_frame_idx == (z_range[0] if reverse else z_range[1]):
                break

        return video_segments

    def propagate_prompts(
        self, update_progress=None, early_stop_patience=None, z_range=None, mask_threshold=0.0,
        return_logits=False, verbose=None,
    ):
        """Propagate the pushed prompts through the volume, one pass per conditioned slice.

        SAM2 propagates every object of a state from the earliest slice any of them is conditioned on,
        and skips the backward pass entirely when that slice is 0. Objects anchored later would be
        tracked - and have those results written into their memory - before they are conditioned, and
        would never be propagated backwards at all. So objects that share an anchor are propagated
        together and the rest get a state of their own.

        A slice with only negative points is a correction. If SAM2 did not track this slice yet, this function
        propagates the other prompts first. Then it adds the correction and propagates the prompts again.

        SAM2 builds its memory from the sigmoid of the logits, not from the thresholded masks. So
        thresholding the returned logits at 't' gives the masks of 'mask_threshold=t', except on the
        slices that early stopping skipped. SAM2 sets all logits of a slice to -1024 where it predicts
        that the object is absent, so a negative threshold does not recover such slices.

        Args:
            update_progress: Optional callback invoked with the number of newly processed slices.
            early_stop_patience: Stop a direction after this many consecutive empty slices past the
                outermost prompted slice. 'None' propagates to the end of the volume.
            z_range: An optional inclusive '(z_min, z_max)' bound on the propagated slices.
            mask_threshold: The logit threshold that binarizes the masks. Early stopping uses it too.
            return_logits: Return the float32 mask logits instead of the boolean masks. This keeps
                4 bytes per pixel, object and slice, so use it only for a few objects.
            verbose: Whether to show a terminal progress bar over the frames. By default ('None'), the bar
                shows only without an 'update_progress' callback. A caller with a callback shows its own progress.

        Returns:
            Mapping from slice index to {object id: mask (1, H, W)}. The video predictor pads non-square
            slices to a square, so crop each mask to '[:, :H, :W]' of the original slice shape.
        """
        if verbose is None:
            verbose = update_progress is None
        propagate_kwargs = dict(
            update_progress=update_progress, early_stop_patience=early_stop_patience, z_range=z_range,
            mask_threshold=mask_threshold, return_logits=return_logits, verbose=verbose,
        )
        groups, corrections = self._plan_propagation()
        if len(groups) <= 1 and not corrections:
            return self._propagate_both_directions(**propagate_kwargs)

        # The active maps intentionally omit replaced prompts. Reconstruct from successful calls so
        # point batches, replacement boundaries and the previous-logit chain stay unchanged.
        snapshot = tuple(operation.copied() for operation in self._prompt_history)
        prompt_signatures = set(self._prompt_signatures)
        video_segments = {}
        for object_ids in groups:
            self._replay_prompts(snapshot, set(object_ids), skip_keys=corrections)
            group_segments = self._propagate_both_directions(**propagate_kwargs)
            # A correction on a slice that the propagation did not reach has no object to correct.
            group_corrections = [
                operation for operation in snapshot if operation.object_id in object_ids
                and (operation.object_id, operation.frame_id) in corrections and operation.frame_id in group_segments
            ]
            for operation in group_corrections:
                self._apply_prompt_operation(operation)
            if group_corrections:
                group_segments = self._propagate_both_directions(**propagate_kwargs)
            for frame, per_object in group_segments.items():
                video_segments.setdefault(frame, {}).update(per_object)

        # One group keeps its tracked state, so that the next prompts correct it.
        if len(groups) > 1:
            self._replay_prompts(snapshot, set().union(*groups))
        self._prompt_signatures = prompt_signatures
        return video_segments

    def _propagate_both_directions(self, **propagate_kwargs):
        # Shared across both directions, so the conditioning frame is counted once.
        seen_frames = set()
        forward_video_segments = self._propagate_in_direction(
            reverse=False, seen_frames=seen_frames, **propagate_kwargs
        )

        reverse_video_segments = {}
        if len(forward_video_segments) < self.volume.shape[0]:  # Only if the forward pass fell short.
            reverse_video_segments = self._propagate_in_direction(
                reverse=True, seen_frames=seen_frames, **propagate_kwargs
            )
            # Reversed, so it stitches onto the forward propagation.
            reverse_video_segments = dict(reversed(list(reverse_video_segments.items())))

        video_segments = {**reverse_video_segments, **forward_video_segments}
        return video_segments

    def _image_features_for_frame(self, frame_idx):
        """Build (image_embed, high_res_feats) for one slice from its precomputed features.

        Mirrors 'SAM2ImagePredictor.set_image', including the no-memory embedding that marks a
        memory-free image prediction. Couples to SAM2 predictor internals ('_get_image_feature',
        'no_mem_embed'), consistent with how the video-predictor subclass already uses them.
        """
        predictor = self.predictor
        _, _, vision_feats, _, feat_sizes = predictor._get_image_feature(self.inference_state, int(frame_idx), 1)
        if predictor.directly_add_no_mem_embed:
            vision_feats[-1] = vision_feats[-1] + predictor.no_mem_embed
        feats = [
            feat.permute(1, 2, 0).view(1, -1, *fs) for feat, fs in zip(vision_feats[::-1], feat_sizes[::-1])
        ][::-1]
        return feats[-1], feats[:-1]

    def _image_style_predict(self, frame_idx, box=None, mask=None, points=None, labels=None):
        """Image-predictor-style single-slice prediction using this slice's precomputed features.

        Runs the SAM2 prompt encoder + mask decoder with a box + soft mask-logit cue (and any
        correction points), so the decoder refines the prompt into the object. This reproduces the
        2d behaviour, unlike the video predictor's 'add_new_mask', which hard-conditions on the drawn
        mask and returns it unchanged. Returns a full-resolution boolean segmentation for the slice.
        """
        predictor = self.predictor
        device = self.inference_state["device"]
        orig_hw = tuple(int(s) for s in self.volume.shape[1:3])
        image_size = predictor.image_size

        if self._image_style_trafo is None:
            self._image_style_trafo = ResizeLongestSideTransforms(resolution=image_size, mask_threshold=0.0)
        image_embed, high_res_feats = self._image_features_for_frame(frame_idx)

        # Collect the box (labels 2, 3) and the correction points, in (x, y) of the original frame.
        coords, labs = [], []
        if box is not None:
            box = np.asarray(box, dtype="float32").reshape(2, 2)
            coords.append(torch.as_tensor(box, dtype=torch.float, device=device))
            labs.append(torch.tensor([2, 3], dtype=torch.int, device=device))
        if points is not None and len(points) > 0:
            pts = np.asarray(points, dtype="float32")
            coords.append(torch.as_tensor(pts, dtype=torch.float, device=device))
            labs.append(torch.as_tensor(np.asarray(labels), dtype=torch.int, device=device))
        concat_points = None
        if coords:
            scaled = self._image_style_trafo.transform_coords(torch.cat(coords), normalize=True, orig_hw=orig_hw)
            concat_points = (scaled[None], torch.cat(labs)[None])

        # Soft low-res mask logits (1, 256, 256) from the filled shape, matching the frame's resize+pad.
        mask_input = None
        if mask is not None:
            logits = _compute_logits_from_mask(np.asarray(mask))
            mask_input = torch.as_tensor(logits, dtype=torch.float, device=device)[None]

        sparse, dense = predictor.sam_prompt_encoder(points=concat_points, boxes=None, masks=mask_input)
        low_res_masks, _, _, _ = predictor.sam_mask_decoder(
            image_embeddings=image_embed,
            image_pe=predictor.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
            repeat_image=False,
            high_res_features=high_res_feats,
        )

        seg = self._image_style_trafo.postprocess_masks(low_res_masks, orig_hw)
        return (seg.squeeze() > 0.0).cpu().numpy().astype("uint32")

    def _refine_slice_from_mask(self, frame_idx, boxes=None, masks=None, points=None, labels=None):
        """Per-slice refinement entry: pair the filled mask with its own box (the shape layer's
        'boxes'/'masks' are index-aligned) and refine it into the object via '_image_style_predict'."""
        idx = next(i for i, m in enumerate(masks) if m is not None)
        box = boxes[idx] if boxes is not None and idx < len(boxes) else None
        return self._image_style_predict(frame_idx, box=box, mask=masks[idx], points=points, labels=labels)

    def segment_slice(
        self,
        frame_idx: int,
        points: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        boxes: Optional[List] = None,
        masks: Optional[List] = None,
        object_id: int = 1,
    ):
        """Segment a single slice using SAM2 video predictor.

        Args:
            frame_idx: Slice index to segment.
            points: Point prompts (N, 2) array.
            labels: Point labels (N,) array.
            boxes: List of box prompts.
            masks: List of mask prompts (can be None).
            object_id: Object ID to use for the segmentation (default: 1).

        Returns:
            Segmentation mask for the slice (2D array), or None if no valid prompts provided.
        """
        have_points = points is not None and len(points) > 0
        have_boxes = boxes is not None and len(boxes) > 0
        have_masks = masks is not None and any(m is not None for m in masks)

        if not have_points and not have_boxes and not have_masks:
            return None

        try:
            if have_masks:
                # Refined the way the 2d predictor does, rather than through 'add_new_mask', which
                # hard-conditions on the drawn shape and returns it verbatim.
                seg = self._refine_slice_from_mask(
                    frame_idx, boxes=boxes, masks=masks,
                    points=points if have_points else None, labels=labels if have_points else None,
                )
            else:
                box = boxes[0] if have_boxes else None
                _, out_obj_ids, out_mask_logits = self.predictor.add_new_points_or_box(
                    inference_state=self.inference_state,
                    frame_idx=frame_idx,
                    obj_id=object_id,
                    points=points if have_points else None,
                    labels=labels if have_points else None,
                    box=box,
                )

                mask_logits = out_mask_logits[0]  # (num_objects, 1, H, W), so this is the first object.
                seg = (mask_logits.squeeze() > 0.0).cpu().numpy()

                # Crop back to the original slice shape (the video predictor pads non-square frames).
                seg = _crop_to_original_shape(seg, self.volume.shape[1:3]).astype("uint32")

        finally:
            # Clear this object's prompts and their bookkeeping, so the next round starts fresh.
            self.predictor.reset_state(self.inference_state)
            self._clear_pushed_prompts()

        return seg

    def predict(
        self, update_progress=None, early_stop_patience=None, z_range=None, mask_threshold=0.0, extend_progress=None,
    ):
        """Propagate the pushed prompts and paint the objects into one label volume.

        Where objects overlap, the object with the higher id wins.

        Args:
            update_progress: Optional callback invoked with the number of newly processed slices.
            early_stop_patience: Stop a direction after this many consecutive empty slices past the
                outermost prompted slice. 'None' propagates to the end of the volume.
            z_range: An optional inclusive '(z_min, z_max)' bound on the propagated slices.
            mask_threshold: The logit threshold that binarizes the masks.
            extend_progress: Not used. `get_progress_total` gives all steps. The parameter keeps the interface
                of `TiledPromptableSegmentation3D.predict`.

        Returns:
            The label volume, with the shape of the input volume.
        """
        video_segments = self.propagate_prompts(
            update_progress=update_progress, early_stop_patience=early_stop_patience, z_range=z_range,
            mask_threshold=mask_threshold,
        )

        # Indexed by slice id, so the frames early stopping skipped stay background rather than
        # shifting the rest out of alignment.
        shape = self.volume.shape[1:3]
        segmentation = np.zeros((self.volume.shape[0],) + tuple(shape), dtype="uint64")
        for slice_idx, instances in video_segments.items():
            per_slice_seg = segmentation[slice_idx]
            for instance_idx, instance_mask in instances.items():
                mask = _crop_to_original_shape(instance_mask.squeeze(), shape)
                per_slice_seg[mask] = instance_idx

        return segmentation


class _PaddedTileSegmenter:
    """A `PromptableSegmentation3D` for one tile, in the coordinates of the tile inside of the image.

    The embeddings of a tile come from the tile padded to its full size, see
    `micro_sam.v2.transforms.resize.TileSize`. The wrapped segmenter works on the padded tile. This class shifts
    the prompts to the padded tile and crops the results to the tile inside of the image. The code that uses the
    segmenter of a tile then needs no padding.

    Args:
        segmenter: The segmenter of the padded tile.
        size: The size of the tile inside of the image, with its padding.
    """

    def __init__(self, segmenter, size: TileSize):
        self._segmenter = segmenter
        self._size = size

    def __getattr__(self, name):
        return getattr(self._segmenter, name)

    def _shift(self, coordinates, order):
        """Shift points or boxes to the padded tile. 'order' is 'yx' or 'xy'."""
        if coordinates is None or len(coordinates) == 0:
            return coordinates
        offset = self._size.offset if order == "yx" else self._size.offset[::-1]
        coordinates = np.asarray(coordinates, dtype="float32")
        return coordinates + np.tile(np.asarray(offset, dtype="float32"), coordinates.shape[-1] // 2)

    def _shift_boxes(self, boxes, order):
        return None if boxes is None else [self._shift(box, order) for box in boxes]

    def _pad(self, mask):
        return None if mask is None else np.pad(np.asarray(mask), self._size.padding)

    def _pad_masks(self, masks):
        return None if masks is None else [self._pad(mask) for mask in masks]

    def _cropped(self, array):
        """Crop a result of the padded tile, with the in-plane axes last, to the tile inside of the image."""
        return None if array is None else array[(Ellipsis,) + self._size.crop]

    def add_point_prompts(self, frame_ids, points, point_labels, object_id=None, multiple_objects=False):
        return self._segmenter.add_point_prompts(
            frame_ids, self._shift(points, "yx"), point_labels, object_id=object_id, multiple_objects=multiple_objects,
        )

    def add_prompt_set(self, frame_id, points=None, point_labels=None, box=None, **kwargs):
        return self._segmenter.add_prompt_set(
            frame_id, points=self._shift(points, "yx"), point_labels=point_labels, box=self._shift(box, "yx"), **kwargs,
        )

    def add_box_prompts(self, frame_ids, boxes=None, object_id=None):
        return self._segmenter.add_box_prompts(frame_ids, boxes=self._shift_boxes(boxes, "yx"), object_id=object_id)

    def add_mask_prompts(self, frame_ids, masks=None, object_id=None, refine=True):
        return self._segmenter.add_mask_prompts(
            frame_ids, masks=self._pad_masks(masks), object_id=object_id, refine=refine,
        )

    def propagate_prompts(self, *args, **kwargs):
        video_segments = self._segmenter.propagate_prompts(*args, **kwargs)
        return {
            frame: {object_id: self._cropped(mask) for object_id, mask in per_object.items()}
            for frame, per_object in video_segments.items()
        }

    def _image_style_predict(self, frame_idx, box=None, mask=None, points=None, labels=None):
        return self._cropped(self._segmenter._image_style_predict(
            frame_idx, box=self._shift(box, "xy"), mask=self._pad(mask), points=self._shift(points, "xy"),
            labels=labels,
        ))

    def segment_slice(self, frame_idx, points=None, labels=None, boxes=None, masks=None, object_id=1):
        return self._cropped(self._segmenter.segment_slice(
            frame_idx, points=self._shift(points, "xy"), labels=labels, boxes=self._shift_boxes(boxes, "xy"),
            masks=self._pad_masks(masks), object_id=object_id,
        ))

    def predict(self, *args, **kwargs):
        return self._cropped(self._segmenter.predict(*args, **kwargs))


class ReplicatedPromptableSegmentation3D:
    """One `PromptableSegmentation3D` per inference device over the same volume, for independent passes.

    Automatic prompt generation propagates a volume in passes that share nothing but the volume and
    its embeddings: each conditions its own objects on one slice and tracks them to both ends. So a
    pass goes to whichever device is free, with one video-predictor state per device rather than one
    in total. `TiledPromptableSegmentation3D` spreads tiles for the same reason; this spreads the
    passes of a volume that is not tiled, where one state covers the whole volume.

    Device memory is the cost: a state per device instead of a state in total. Pass a single device
    to give that back.

    Args:
        predictor: The SAM2 video predictor.
        volume: The input volume, shape (Z, Y, X).
        volume_embeddings: The precomputed 3d embeddings.
        devices: Devices the passes are spread over. By default all visible CUDA devices are used
            when the predictor is on CUDA. Pass a single device to pin the propagation to it.
    """

    def __init__(self, predictor, volume, volume_embeddings, devices: Devices = None, **kwargs):
        from micro_sam.v2.batched_inference import _prepare_models, _resolve_devices

        self._predictor_devices = _prepare_models(predictor, _resolve_devices(predictor, devices))
        self.volume = volume
        self.volume_embeddings = volume_embeddings
        self._kwargs = kwargs
        # Built lazily, so a run with fewer passes than devices never pays for a state it cannot use.
        self._segmenters = {}

    def _get_segmenter(self, worker_id):
        if worker_id not in self._segmenters:
            predictor, device = self._predictor_devices[worker_id]
            self._segmenters[worker_id] = PromptableSegmentation3D(
                predictor, self.volume, self.volume_embeddings, device=device, **self._kwargs
            )
        return self._segmenters[worker_id]

    @property
    def predictor_devices(self):
        """The (predictor, device) replica per inference device, for a caller that needs its own."""
        return self._predictor_devices

    def map_passes(self, jobs: List, function: Callable, update_progress=None) -> List:
        """Run one job per pass, one worker per device, each taking the next job once it is free.

        `function` is called as `function(segmenter, job)` with the worker's own state, so a job may
        prompt and propagate it freely. The results keep the order the jobs were given in, which the
        merge needs: it breaks score ties by record order.
        """
        devices = [device for _, device in self._predictor_devices]
        return map_jobs_over_devices(
            devices, jobs, lambda worker_id, job: function(self._get_segmenter(worker_id), job),
            update_progress=update_progress,
        )

    def reset_predictor(self):
        """Free every worker's video-predictor state."""
        for segmenter in self._segmenters.values():
            segmenter.reset_predictor()
        self._segmenters = {}


class TiledPromptableSegmentation3D:
    """Tiled promptable segmentation for volumetric data.

    Routes each prompt to the in-plane tile-column it falls in, runs a per-tile
    `PromptableSegmentation3D` on the tile's sub-volume (reusing the precomputed tiled embeddings),
    and stitches the per-tile results into the full volume. Exposes the same interface as
    `PromptableSegmentation3D`, so it is a drop-in replacement when the embeddings are tiled.

    Args:
        predictor: The SAM2 video predictor.
        volume: The input volume, shape (Z, Y, X).
        volume_embeddings: The precomputed tiled 3d embeddings (with per-tile `features`/`pos_enc`/
            `fpn` groups and `shape`/`tile_shape`/`halo` attrs). See `precompute_image_embeddings`.
        devices: Devices used for independent tile columns. By default all visible CUDA devices
            are used when the predictor is on CUDA. Pass a single device to pin inference to it.
        extend_over_tiles: Whether to continue an object in a neighbouring tile. A tile can predict an object in the
            inner block of a neighbouring tile. Then the neighbour segments the object again from a positive point
            in the overlap, and so on until the object ends. Otherwise, the tile borders cut the objects.
        propagate_hand_offs: Whether a neighbouring tile propagates a continued object through the volume. If
            False, the neighbour segments the object with the mask decoder on each slice of the overlap. The
            propagation is slower. But it also finds the object where it is further than the halo from the source
            tile, for example if the object bends in z.
        min_hand_off_size: The minimal size of an object in the inner block of a neighbouring tile on a slice, in
            pixels. A smaller part is not continued in the neighbour.
    """

    def __init__(
        self, predictor, volume, volume_embeddings, devices: Devices = None,
        extend_over_tiles: bool = True,
        propagate_hand_offs: bool = True, min_hand_off_size: int = 50, **kwargs,
    ):
        from bioimage_cpp.utils import Blocking
        from micro_sam.v2.batched_inference import _prepare_models, _resolve_devices

        resolved_devices = _resolve_devices(predictor, devices)
        self._predictor_devices = _prepare_models(predictor, resolved_devices)

        self.predictor = predictor
        self.volume = volume
        self.volume_embeddings = volume_embeddings
        self._kwargs = kwargs

        feats = volume_embeddings["features"]
        self.shape = tuple(int(s) for s in feats.attrs["shape"])
        self.tile_shape = tuple(int(s) for s in feats.attrs["tile_shape"])
        self.halo = tuple(int(s) for s in feats.attrs["halo"])
        self.tiling = Blocking([0, 0], list(self.shape[1:]), list(self.tile_shape))

        # State per (tile, worker), built lazily for the tiles that actually receive prompts. Keyed by
        # the worker as well, so 'map_tile_jobs' can put a tile's passes on several devices at once.
        self._segmenters = {}
        # Device assigned to each active tile, see '_worker_id'.
        self._tile_workers = {}
        # The worker a thread is running as, which overrides the per-tile assignment while it is set.
        self._active_worker = threading.local()
        # Signature of the prompt set of the previous round, see 'sync_prompt_state'.
        self._prompt_signatures = set()

        self.extend_over_tiles = extend_over_tiles
        self.propagate_hand_offs = propagate_hand_offs
        self.min_hand_off_size = min_hand_off_size
        # States for the continued objects, kept apart so that they never become active tiles.
        self._hand_off_segmenters = {}
        # The negative point prompts as (object id, frame, y, x), see '_push_negative_points'.
        self._negative_points = set()

    def init_predictor(self):
        # Per-tile inference states are created lazily in '_get_segmenter'.
        pass

    def sync_prompt_state(self, signatures):
        """Discard the per-tile states when prompts were removed or changed since the last round.

        See `PromptableSegmentation3D.sync_prompt_state`. The prompt set is compared once for the
        whole volume, because a moved prompt can change which tile it belongs to.

        Args:
            signatures: Hashable descriptors of every prompt currently in the annotation layers.
        """
        signatures = set(signatures)
        if not self._prompt_signatures.issubset(signatures):
            self.reset_predictor()
        self._prompt_signatures = signatures

    def reset_predictor(self):
        # Each holds an inference state and an embedding cache; they are rebuilt lazily.
        for segmenter in (*self._segmenters.values(), *self._hand_off_segmenters.values()):
            segmenter.reset_predictor()
        self._segmenters = {}
        self._hand_off_segmenters = {}
        self._tile_workers = {}
        self._prompt_signatures = set()
        self._negative_points = set()
        _free_device_memory()

    def get_progress_total(self, z_range=None):
        """Return tile-slice propagation steps for the currently active tiles."""
        return sum(segmenter.get_progress_total(z_range) for segmenter in self._segmenters.values())

    def _worker_id(self, tile_id):
        """Return the device a tile is bound to, assigned round-robin when the tile is first used.

        The tile state (inference state + embedding cache) lives on one device, so the affinity is
        kept for the tile's lifetime. Assigning by 'tile_id % n_devices' instead would leave devices
        idle, because the active tile ids are sparse (e.g. the tiles 0, 2, 4 share one residue).

        A thread running as a worker uses that worker's device instead, so two workers can hold the
        same tile without either reaching into the other's state.
        """
        bound = getattr(self._active_worker, "index", None)
        if bound is not None:
            return bound
        if tile_id not in self._tile_workers:
            self._tile_workers[tile_id] = len(self._tile_workers) % len(self._predictor_devices)
        return self._tile_workers[tile_id]

    @contextlib.contextmanager
    def _as_worker(self, worker_id):
        """Run this thread as one worker: its device, and its own state for whatever tile it touches."""
        self._active_worker.index = worker_id
        try:
            with _device_context(self._predictor_devices[worker_id][1]):
                yield
        finally:
            self._active_worker.index = None

    def _build_segmenter(self, tile_id, worker_id):
        """Create a `PromptableSegmentation3D` for one tile column on the device of one worker."""
        from micro_sam.v2.util import _load_list_datasets, tile_size

        feats = self.volume_embeddings["features"]
        tile_dataset = feats[str(tile_id)]
        # The embeddings come from the padded tile, so the segmenter works on the padded tile.
        # It reads the shape of its volume only, so this array holds no data.
        size = tile_size(tile_dataset)
        tile_shape = (self.volume.shape[0], *size.padded)
        sub_volume = np.broadcast_to(np.uint8(0), tile_shape + tuple(self.volume.shape[3:]))
        # Lazy, so the tile-column is streamed a frame at a time rather than materialised.
        tile_embeddings = {
            "features": tile_dataset,
            "pos_enc": _load_list_datasets(self.volume_embeddings["pos_enc"], str(tile_id), lazy_loading=True),
            "fpn": _load_list_datasets(self.volume_embeddings["fpn"], str(tile_id), lazy_loading=True),
            "input_size": tile_dataset.attrs["input_size"],
            "original_size": list(size.padded),
        }
        predictor, device = self._predictor_devices[worker_id]
        segmenter = PromptableSegmentation3D(predictor, sub_volume, tile_embeddings, device=device, **self._kwargs)
        return _PaddedTileSegmenter(segmenter, size)

    def _get_segmenter(self, tile_id):
        key = (tile_id, self._worker_id(tile_id))
        if key not in self._segmenters:
            self._segmenters[key] = self._build_segmenter(*key)
        return self._segmenters[key]

    def _get_hand_off_segmenter(self, tile_id, worker_id):
        key = (tile_id, worker_id)
        if key not in self._hand_off_segmenters:
            self._hand_off_segmenters[key] = self._build_segmenter(*key)
        return self._hand_off_segmenters[key]

    def _release_hand_off_segmenters(self):
        """Free the states of the continued objects, so that only the prompted tiles stay in memory."""
        for segmenter in self._hand_off_segmenters.values():
            segmenter.release()
        self._hand_off_segmenters = {}

    def _hand_off_prompts(self, tile_id, point, negatives):
        """Return the (x, y) points and labels of a hand-off: its point and the negative points in the tile.

        Args:
            tile_id: The tile that gets the object.
            point: The (y, x) point of the hand-off, local to the outer block of the tile.
            negatives: The (y, x) negative points of the slice, in global coordinates.
        """
        outer = tile_with_halo(self.tiling, self.halo, tile_id)
        negatives = np.asarray(negatives, dtype="float32").reshape(-1, 2)
        negatives = negatives[_points_in_block(negatives, outer)] - np.array([s.start for s in outer])
        points = np.concatenate([np.asarray(point, dtype="float32")[None], negatives])[:, ::-1]
        labels = np.concatenate([[1], np.zeros(len(negatives), dtype=int)])
        return points, labels

    def _map_hand_offs(self, sources, done, function, all_slices=False, before_round=None):
        """Run the hand-offs on the devices of this segmenter, see the module function `_map_hand_offs`."""
        devices = [device for _, device in self._predictor_devices]
        return _map_hand_offs(
            self.tiling, self.halo, sources, done, devices, function, all_slices=all_slices,
            min_size=self.min_hand_off_size, before_round=before_round,
        )

    def map_tiles(
        self, tile_ids: List[int], function: Callable, update_progress: Optional[Callable[[int], None]] = None,
    ) -> List[Tuple]:
        """Run one job per tile, one worker per device, each pulling the next tile once it is free.

        A tile that already holds a state keeps the device that state lives on. An unassigned tile is
        bound to whichever worker picks it up, so tiles with very different costs (as in automatic
        prompt generation, where a tile costs what its candidates cost) balance over the devices
        instead of being dealt out round-robin before their cost is known.
        """
        tile_ids = list(tile_ids)
        if not tile_ids:
            return []

        preassigned = {}
        unassigned = queue.Queue()
        for tile_id in tile_ids:
            if tile_id in self._tile_workers:
                preassigned.setdefault(self._tile_workers[tile_id], []).append(tile_id)
            else:
                unassigned.put(tile_id)

        def run_worker(worker_id, worker_update=None):
            def call(tile_id):
                return function(tile_id) if worker_update is None else function(tile_id, worker_update)

            results = []
            with self._as_worker(worker_id):
                for tile_id in preassigned.get(worker_id, []):
                    results.append((tile_id, call(tile_id)))
                while True:
                    try:
                        tile_id = unassigned.get_nowait()
                    except queue.Empty:
                        break
                    self._tile_workers[tile_id] = worker_id
                    results.append((tile_id, call(tile_id)))
            return results

        if len(self._predictor_devices) < 2:
            return sorted(run_worker(0, update_progress), key=lambda result: result[0])

        progress_queue = queue.Queue()

        def forward_progress():
            increment = 0
            while True:
                try:
                    increment += int(progress_queue.get_nowait())
                except queue.Empty:
                    break
            if increment:
                update_progress(increment)

        results = []
        n_workers = len(self._predictor_devices)
        with futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            worker_update = progress_queue.put if update_progress is not None else None
            tasks = [pool.submit(run_worker, worker_id, worker_update) for worker_id in range(n_workers)]
            pending = set(tasks)
            while pending:
                done, pending = futures.wait(pending, timeout=0.05, return_when=futures.FIRST_COMPLETED)
                forward_progress()
                for task in done:
                    results.extend(task.result())
        forward_progress()
        return sorted(results, key=lambda result: result[0])

    @property
    def predictor_devices(self):
        """The (predictor, device) replica per inference device, for a caller that needs its own."""
        return self._predictor_devices

    @property
    def active_tiles(self) -> List[int]:
        """The tiles that currently hold a state, in ascending order."""
        return sorted({tile_id for tile_id, _ in self._segmenters})

    def map_tile_jobs(self, jobs: List, function: Callable, update_progress=None) -> List:
        """Run jobs that each name a tile, one worker per device, each on its own state for that tile.

        Unlike `map_tiles`, several jobs of one tile can run at once: a job prompts the state of its
        tile *on its worker's device*, so a single tile whose work dwarfs the others spreads over the
        devices instead of pinning them to one. The extra states are what it costs, and a job that
        moves to a new device re-reads that tile's features, so give a job enough work to pay for it.

        `function` is called as `function(job)`, and `update_progress` from the worker rather than
        from the caller's thread - unlike `map_tiles`, whose callback the GUI drives.
        """
        devices = [device for _, device in self._predictor_devices]

        def run(worker_id, job):
            with self._as_worker(worker_id):
                return function(job)

        return map_jobs_over_devices(devices, jobs, run, update_progress=update_progress)

    def reset_tile_tracking(self, tile_id: int) -> None:
        """Reset one tile's tracked objects, keeping its cached encoding. A no-op before its first use."""
        segmenter = self._segmenters.get((tile_id, self._worker_id(tile_id)))
        if segmenter is not None:
            segmenter.reset_tracking()

    def propagate_tile(self, tile_id: int, update_progress=None, early_stop_patience=None, z_range=None):
        """Propagate one tile's prompts, returning its own segments and its outer (halo-included) block.

        Never merges across tiles, unlike `predict`, which stitches by object identity: it is for a
        caller whose object ids are tile-local, e.g. automatic prompt generation, where a candidate
        belongs to exactly one tile and its id would otherwise collide with another tile's.
        """
        video_segments = self._get_segmenter(tile_id).propagate_prompts(
            update_progress=update_progress, early_stop_patience=early_stop_patience, z_range=z_range,
        )
        return video_segments, tile_with_halo(self.tiling, self.halo, tile_id)

    def release_tile(self, tile_id: int) -> None:
        """Free one tile's video-predictor state, leaving the other tiles' states alive.

        Keeps the CUDA cache rather than emptying it: the next state on this device is the same size,
        so the allocator reuses the blocks, and a collection from every worker after every job costs
        more than it frees - it holds the interpreter lock while the other devices wait for work.
        """
        segmenter = self._segmenters.pop((tile_id, self._worker_id(tile_id)), None)
        self._tile_workers.pop(tile_id, None)
        if segmenter is not None:
            segmenter.release()

    def segment_slice(self, frame_idx, points=None, labels=None, boxes=None, masks=None, object_id=1):
        """Segment a single slice. Points are (x, y), boxes (x0, y0, x1, y1), as passed by the annotator.

        Groups the prompts by the tile they fall in, segments every tile with a positive cue, and
        unions the per-tile masks - so an object spanning tiles is segmented on both sides. A negative
        point goes to every prompted tile whose outer block holds it. For the objects that reach into a
        neighbouring tile, see 'extend_over_tiles'.
        """
        have_points = points is not None and len(points) > 0
        have_boxes = boxes is not None and len(boxes) > 0
        have_masks = masks is not None and any(m is not None for m in masks)
        if not have_points and not have_boxes and not have_masks:
            return None

        points = np.asarray(points).reshape(-1, 2) if have_points else np.zeros((0, 2))
        labels = np.asarray(labels) if have_points else np.zeros((0,), dtype=int)
        negatives = points[labels != 1][:, ::-1]  # (y, x), global.

        tile_points, tile_labels, tile_boxes, tile_masks = {}, {}, {}, {}
        for point, label in zip(points[labels == 1], labels[labels == 1]):
            # (y, x) from (x, y).
            tid = _tile_index_for(self.tiling, self.halo, int(round(point[1])), int(round(point[0])))
            tile_points.setdefault(tid, []).append(point)
            tile_labels.setdefault(tid, []).append(label)
        if have_boxes:
            for bidx, box in enumerate(boxes):
                box = np.asarray(box)  # (x0, y0, x1, y1)
                box_yx = np.array([box[1], box[0], box[3], box[2]])
                box_mask = masks[bidx] if masks is not None else None
                for tid, clipped in _box_to_tiles(self.tiling, self.halo, box_yx).items():
                    tile_boxes.setdefault(tid, []).append(np.array([clipped[1], clipped[0], clipped[3], clipped[2]]))
                    tile_masks.setdefault(tid, []).append(
                        None if box_mask is None else _crop_mask_to_tile(self.tiling, self.halo, tid, box_mask)
                    )
        elif have_masks:
            for mask in masks:
                if mask is None:
                    continue
                mask = np.asarray(mask)
                ys, xs = np.nonzero(mask)
                if len(ys) == 0:
                    continue
                box_yx = np.array([ys.min(), xs.min(), ys.max() + 1, xs.max() + 1])
                for tid in _box_to_tiles(self.tiling, self.halo, box_yx):
                    if not mask[_inner_block_slices(self.tiling, self.halo, tid)[1]].any():
                        continue
                    tile_masks.setdefault(tid, []).append(_crop_mask_to_tile(self.tiling, self.halo, tid, mask))

        tile_jobs = {}
        for tile_id in sorted(set(tile_points) | set(tile_boxes) | set(tile_masks)):
            outer = tile_with_halo(self.tiling, self.halo, tile_id)
            y0, x0 = (s.start for s in outer)
            in_tile = _points_in_block(negatives, outer)
            tpoints = np.concatenate(
                [np.asarray(tile_points.get(tile_id, [])).reshape(-1, 2), negatives[in_tile][:, ::-1]]
            )
            tlabels = np.concatenate(
                [np.asarray(tile_labels.get(tile_id, []), dtype=int), np.zeros(int(in_tile.sum()), dtype=int)]
            )
            tboxes = tile_boxes.get(tile_id, [])
            local_points = (tpoints - np.array([x0, y0])) if len(tpoints) else None
            local_boxes = [b - np.array([x0, y0, x0, y0]) for b in tboxes] if tboxes else None
            local_masks = tile_masks.get(tile_id)
            tile_jobs[tile_id] = (
                local_points,
                tlabels if len(tlabels) else None,
                local_boxes,
                local_masks,
            )

        def segment_tile(tile_id):
            local_points, local_labels, local_boxes, local_masks = tile_jobs[tile_id]
            return self._get_segmenter(tile_id).segment_slice(
                frame_idx, points=local_points, labels=local_labels,
                boxes=local_boxes, masks=local_masks, object_id=object_id,
            )

        out = np.zeros(self.shape[1:], dtype="uint32")
        sources = []
        for tile_id, tile_seg in self.map_tiles(sorted(tile_jobs), segment_tile):
            if tile_seg is None:
                continue
            _paste_inner_block(out, self.tiling, self.halo, tile_id, tile_seg)
            sources.append((tile_id, tile_seg[None], 0, None))
        if not sources:
            return None
        if not self.extend_over_tiles:
            return out

        def run_hand_off(worker_id, hand_off):
            tile_id, _, _, (point,) = hand_off
            hand_off_points, hand_off_labels = self._hand_off_prompts(tile_id, point, negatives)
            seg = self._get_hand_off_segmenter(tile_id, worker_id)._image_style_predict(
                frame_idx, points=hand_off_points, labels=hand_off_labels,
            )
            return 0, seg[None] > 0

        done = {(int(label), tile_id) for tile_id, seg, *_ in sources for label in np.unique(seg) if label != 0}
        for tile_id, object_id, _, stack in self._map_hand_offs(sources, done, run_hand_off):
            # The objects prompted in this tile take priority over a handed-off one.
            _paste_inner_block(
                out, self.tiling, self.halo, tile_id, stack[0].astype("uint32") * object_id, only_background=True,
            )
        self._release_hand_off_segmenters()
        return out

    def _tile_negative_points(self, tile_id, object_ids, frame_ids=None):
        """Return the negative points of some objects in the outer block of a tile.

        Args:
            tile_id: The tile.
            object_ids: The objects of the points.
            frame_ids: The slices of the points. By default, all slices.

        Returns:
            The object ids, the slices and the (y, x) points local to the outer block, in sorted order.
        """
        outer = tile_with_halo(self.tiling, self.halo, tile_id)
        prompts = sorted(
            prompt for prompt in self._negative_points
            if prompt[0] in object_ids and (frame_ids is None or prompt[1] in frame_ids)
        )
        inside = _points_in_block([prompt[2:] for prompt in prompts], outer)
        prompts = [prompt for prompt, keep in zip(prompts, inside) if keep]
        if not prompts:
            return [], [], np.zeros((0, 2))
        object_ids, frame_ids, ys, xs = zip(*prompts)
        points = np.stack([ys, xs], axis=1) - np.array([outer[0].start, outer[1].start])
        return list(object_ids), list(frame_ids), points

    def _push_negative_points(self):
        """Push the negative points to every active tile whose outer block holds them and that holds their object.

        A tile that only has a negative point for an object does not hold it. So the object can still continue
        into that tile, see 'extend_over_tiles'.
        """
        for tile_id in self.active_tiles:
            segmenter = self._get_segmenter(tile_id)
            object_ids, frame_ids, points = self._tile_negative_points(tile_id, segmenter._anchor_per_object())
            if len(points):
                segmenter.add_point_prompts(
                    frame_ids=frame_ids, points=points, point_labels=np.zeros(len(points), dtype=int),
                    object_id=object_ids,
                )

    def add_point_prompts(self, frame_ids, points, point_labels, object_id=None, multiple_objects=False):
        """Add point prompts. Points are in (y, x) order. Each positive point is routed to the tile it falls in,
        so an object with prompts in several tiles is added to each of those tiles. See '_push_negative_points'
        for the negative points."""
        if points is None or len(points) == 0:
            return

        points, point_labels = np.asarray(points), np.asarray(point_labels)
        n = len(points)
        frame_ids = np.broadcast_to(np.asarray(frame_ids), (n,)).tolist()
        object_ids = np.broadcast_to(np.asarray(1 if object_id is None else object_id), (n,)).tolist()

        tile_prompts = {}
        for (y, x), label, frame_id, obj_id in zip(points, point_labels, frame_ids, object_ids):
            if label != 1:
                self._negative_points.add((int(obj_id), int(frame_id), float(y), float(x)))
                continue
            tile_id = _tile_index_for(self.tiling, self.halo, int(round(y)), int(round(x)))
            tile_prompts.setdefault(tile_id, []).append(((y, x), label, frame_id, obj_id))

        for tile_id, prompts in tile_prompts.items():
            tpoints, tlabels, tframes, tobjects = zip(*prompts)
            y0, x0 = (s.start for s in tile_with_halo(self.tiling, self.halo, tile_id))
            self._get_segmenter(tile_id).add_point_prompts(
                frame_ids=list(tframes), points=np.asarray(tpoints) - np.array([y0, x0]),
                point_labels=np.asarray(tlabels), object_id=list(tobjects), multiple_objects=multiple_objects,
            )
        self._push_negative_points()

    def add_box_prompts(self, frame_ids, boxes=None, object_id=None):
        """Add box prompts (y0, x0, y1, x1). A box spanning several tiles is added, clipped, to each."""
        if boxes is None or len(boxes) == 0:
            return
        n = len(boxes)
        frame_ids = np.broadcast_to(np.asarray(frame_ids), (n,)).tolist()
        object_ids = np.broadcast_to(np.asarray(1 if object_id is None else object_id), (n,)).tolist()
        # Group the (clipped) boxes, frame ids and object ids by the tile each falls in.
        tile_boxes, tile_ids, tile_frames = {}, {}, {}
        for box, frame_id, obj_id in zip(boxes, frame_ids, object_ids):
            for tid, clipped in _box_to_tiles(self.tiling, self.halo, np.asarray(box)).items():
                tile_boxes.setdefault(tid, []).append(clipped)
                tile_ids.setdefault(tid, []).append(obj_id)
                tile_frames.setdefault(tid, []).append(frame_id)
        for tile_id, tboxes in tile_boxes.items():
            y0, x0 = (s.start for s in tile_with_halo(self.tiling, self.halo, tile_id))
            local_boxes = [b - np.array([y0, x0, y0, x0]) for b in tboxes]
            self._get_segmenter(tile_id).add_box_prompts(
                frame_ids=tile_frames[tile_id], boxes=np.array(local_boxes), object_id=tile_ids[tile_id],
            )
        self._push_negative_points()

    def add_mask_prompts(self, frame_ids, masks=None, object_id=None, refine=True):
        """Add mask prompts. Each mask is routed to the tiles its filled region overlaps, cropped to
        each tile's outer block, and added there (so a mask spanning tiles is added on both sides)."""
        if masks is None or len(masks) == 0:
            return
        masks = [np.asarray(m) for m in masks]
        n = len(masks)
        frame_ids = np.broadcast_to(np.asarray(frame_ids), (n,)).tolist()
        object_ids = np.broadcast_to(np.asarray(1 if object_id is None else object_id), (n,)).tolist()

        for mask, frame_id, obj_id in zip(masks, frame_ids, object_ids):
            ys, xs = np.nonzero(mask)
            if len(ys) == 0:
                continue
            box_yx = np.array([ys.min(), xs.min(), ys.max() + 1, xs.max() + 1])
            for tid in _box_to_tiles(self.tiling, self.halo, box_yx):
                # The box can touch tiles without any mask pixel. These would be active without a prompt.
                if not mask[_inner_block_slices(self.tiling, self.halo, tid)[1]].any():
                    continue
                self._get_segmenter(tid).add_mask_prompts(
                    frame_ids=frame_id, masks=[_crop_mask_to_tile(self.tiling, self.halo, tid, mask)],
                    object_id=obj_id, refine=refine,
                )
        self._push_negative_points()

    def predict(
        self, update_progress=None, early_stop_patience=None, z_range=None, mask_threshold=0.0, extend_progress=None,
    ):
        """Propagate the prompts in every active tile and stitch the results into the full volume.

        Object ids are preserved across tiles (the inner blocks are disjoint), so an object that was
        prompted in several tiles keeps one id and is merged across the tile boundaries.
        'mask_threshold' is the logit threshold that binarizes the masks.

        With 'extend_over_tiles', a tile can track an object into the inner block of a neighbouring tile. Then
        the neighbour continues the object. With 'propagate_hand_offs', the neighbour segments the object on the
        slice of the largest overlap and propagates it. If the object reaches a negative point of the neighbour on
        another slice, the point corrects it there and the neighbour propagates again. Otherwise, it segments the
        object on every slice of the overlap, with the mask decoder only.

        `get_progress_total` does not count these passes, because the prompted tiles must finish first. Pass
        'extend_progress' to count them. It is called before each round of hand-offs, with the number of steps
        to add to the progress total. Then 'update_progress' also reports these steps. It is called from the
        worker threads for them. Without 'extend_progress', 'update_progress' does not count these passes.
        """
        segmentation = np.zeros(self.shape, dtype="uint64")

        def predict_tile(tile_id, tile_update=None):
            return self._get_segmenter(tile_id).predict(
                update_progress=tile_update, early_stop_patience=early_stop_patience, z_range=z_range,
                mask_threshold=mask_threshold,
            )

        tile_results = self.map_tiles(self.active_tiles, predict_tile, update_progress=update_progress)
        for tile_id, tile_seg in tile_results:
            _paste_inner_block(segmentation, self.tiling, self.halo, tile_id, tile_seg)
        if not self.extend_over_tiles:
            return segmentation

        def decode_slice(segmenter, tile_id, object_id, z, point):
            negatives = [(y, x) for *key, y, x in self._negative_points if tuple(key) == (object_id, z)]
            hand_off_points, hand_off_labels = self._hand_off_prompts(tile_id, point, negatives)
            return segmenter._image_style_predict(z, points=hand_off_points, labels=hand_off_labels) > 0

        def decode_hand_off(worker_id, hand_off, step=None):
            tile_id, object_id, zs, points = hand_off
            segmenter = self._get_hand_off_segmenter(tile_id, worker_id)
            stack = None
            for z, point in zip(zs, points):
                seg = decode_slice(segmenter, tile_id, object_id, z, point)
                if stack is None:
                    stack = np.zeros((zs[-1] - zs[0] + 1,) + seg.shape, dtype=bool)
                stack[z - zs[0]] = seg
                if step is not None:
                    step(1)
            return zs[0], stack

        def propagate_hand_off(worker_id, hand_off, step=None):
            tile_id, object_id, (z,), (point,) = hand_off
            segmenter = self._get_hand_off_segmenter(tile_id, worker_id)
            seed = decode_slice(segmenter, tile_id, object_id, z, point)
            if not seed.any():
                return None
            propagate_kwargs = dict(
                early_stop_patience=early_stop_patience, z_range=z_range, mask_threshold=mask_threshold, verbose=False,
                update_progress=step,
            )
            try:
                segmenter.add_mask_prompts(frame_ids=z, masks=[seed], object_id=object_id, refine=False)
                frames = segmenter.propagate_prompts(**propagate_kwargs)
                # The negative points correct the tracked object, as in a prompted tile. The seed has those of 'z'.
                tracked = {frame_id for frame_id, masks in frames.items() if frame_id != z and masks[object_id].any()}
                object_ids, frame_ids, points = self._tile_negative_points(tile_id, {object_id}, tracked)
                if len(points):
                    segmenter.add_point_prompts(
                        frame_ids=frame_ids, points=points, point_labels=np.zeros(len(points), dtype=int),
                        object_id=object_ids,
                    )
                    frames = segmenter.propagate_prompts(**propagate_kwargs)
            finally:
                segmenter.reset_tracking()
            frames = {frame_id: masks[object_id] for frame_id, masks in frames.items()}
            if not frames:
                return None
            first = min(frames)
            stack = np.zeros((max(frames) - first + 1,) + seed.shape, dtype=bool)
            for frame_id, frame_mask in frames.items():
                stack[frame_id - first] = _crop_to_original_shape(frame_mask.squeeze(), seed.shape)
            return first, stack

        sources = [(tile_id, tile_seg, 0, None) for tile_id, tile_seg in tile_results]
        done = {
            (object_id, tile_id) for tile_id in self.active_tiles
            for object_id in self._get_segmenter(tile_id)._anchor_per_object()
        }
        run_hand_off = propagate_hand_off if self.propagate_hand_offs else decode_hand_off
        n_slices = self.shape[0] if z_range is None else int(z_range[1] - z_range[0] + 1)

        def hand_off_steps(hand_off):
            """Return the upper bound of the progress steps of a hand-off."""
            tile_id, object_id, zs, _ = hand_off
            if not self.propagate_hand_offs:
                return len(zs)
            # A negative point on another slice than the seed slice can start a second pass.
            _, frame_ids, _ = self._tile_negative_points(tile_id, {object_id})
            return n_slices * (2 if any(frame_id != zs[0] for frame_id in frame_ids) else 1)

        def run_and_report(worker_id, hand_off):
            budget, spent = hand_off_steps(hand_off), 0

            def step(n):
                nonlocal spent
                n = min(n, budget - spent)
                spent += n
                if n:
                    update_progress(n)

            result = run_hand_off(worker_id, hand_off, step)
            # An early stop or a pass that did not run leaves steps. Report them, so that the progress gets complete.
            step(budget - spent)
            return result

        def extend_by_round(hand_offs):
            extend_progress(sum(hand_off_steps(hand_off) for hand_off in hand_offs))

        count_hand_offs = update_progress is not None and extend_progress is not None
        hand_offs = self._map_hand_offs(
            sources, done, run_and_report if count_hand_offs else run_hand_off,
            all_slices=not self.propagate_hand_offs, before_round=extend_by_round if count_hand_offs else None,
        )
        for tile_id, object_id, first, stack in hand_offs:
            # The objects prompted in this tile take priority over a handed-off one.
            _paste_inner_block(
                segmentation[first:first + len(stack)], self.tiling, self.halo, tile_id,
                stack.astype("uint64") * object_id, only_background=True,
            )
        self._release_hand_off_segmenters()
        return segmentation
