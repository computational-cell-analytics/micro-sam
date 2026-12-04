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
from micro_sam.v1.prompt_based_segmentation import _process_box, _compute_logits_from_mask
from micro_sam.v2.transforms.resize import resize_longest_side_and_pad_spatial_numpy, ResizeLongestSideTransforms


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


def _tiles_for_point(tiling, halo, y, x, label):
    """Return the tiles a point prompt (y, x) goes to, starting with the tile whose inner block holds it.

    A negative point also goes to every other tile whose outer block holds it. Such a tile can predict
    into its halo, so a negative point there must reach it to remove that part of its prediction.
    """
    owner = _tile_index_for(tiling, halo, y, x)
    tiles = [owner]
    if label == 1:
        return tiles
    for tile_id in range(tiling.number_of_blocks):
        outer = tiling.get_block_with_halo(tile_id, list(halo)).outer_block
        if tile_id != owner and outer.begin[0] <= y < outer.end[0] and outer.begin[1] <= x < outer.end[1]:
            tiles.append(tile_id)
    return tiles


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
    outer = tiling.get_block_with_halo(tile_id, list(halo)).outer_block
    y0, x0 = int(outer.begin[0]), int(outer.begin[1])
    y1, x1 = int(outer.end[0]), int(outer.end[1])
    return np.asarray(mask)[y0:y1, x0:x1]


def _drop_parts_outside_inner_block(seg, inner_local):
    """Zero the connected foreground parts of a tile result that do not reach its inner block.

    Connectivity is computed on the foreground of all objects together, within the bounding box of
    the foreground, and over every axis of 'seg' (so across slices for a tile column).

    Args:
        seg: The tile's label array over its outer block. The last two axes are in-plane.
        inner_local: The in-plane slices of the inner block, relative to the outer block.

    Returns:
        'seg', with the dropped parts zeroed in place.
    """
    from scipy import ndimage

    foreground = seg != 0
    # The bounding box of the foreground, from its projection onto each axis.
    bbox = []
    for axis in range(seg.ndim):
        hits = np.flatnonzero(foreground.any(axis=tuple(a for a in range(seg.ndim) if a != axis)))
        if len(hits) == 0:
            return seg
        bbox.append(slice(hits[0], hits[-1] + 1))
    bbox = tuple(bbox)
    # Foreground only in the inner block: nothing can be cut off from it.
    if all(s.start <= b.start and b.stop <= s.stop for s, b in zip(inner_local, bbox[-2:])):
        return seg
    components, n_components = ndimage.label(foreground[bbox])

    # The inner block in the coordinates of the bounding box, clipped to it.
    inner = tuple(
        slice(max(s.start - b.start, 0), max(min(s.stop, b.stop) - b.start, 0))
        for s, b in zip(inner_local, bbox[-2:])
    )
    # Lookup table over the component ids. The background (0) is always kept.
    keep = np.zeros(n_components + 1, dtype=bool)
    keep[components[(Ellipsis,) + inner]] = True
    keep[0] = True
    if keep.all():
        return seg
    seg[bbox][~keep[components]] = 0
    return seg


def _stitch_tile_segmentations(out, tile_results, tiling, halo):
    """Paste per-tile label arrays, each covering its tile's outer (halo-included) block, into 'out'.

    A tile's inner-block labels overwrite 'out', and its halo labels fill only the pixels that are
    still background. The inner blocks are disjoint, so they never conflict, and they take priority
    over the halo of any other tile, whatever the order of the tiles. An object predicted by several
    tiles under the same id is the union of their masks. Parts of a tile's prediction that do not
    connect to its inner block are dropped first, so a stray halo prediction does not leak into the
    neighbouring tile.

    Args:
        out: The full label array. Its last two axes are the in-plane axes the tiling covers, the
            leading axes (e.g. z) are pasted as they are.
        tile_results: (tile_id, seg) pairs, where 'seg' covers the tile's outer block in-plane.
            The parts outside the inner block are zeroed in 'seg' in place.
        tiling: The in-plane tiling.
        halo: The in-plane halo of the tiling.

    Returns:
        Whether any tile had a result to paste.
    """
    lead = (slice(None),) * (out.ndim - 2)
    found = False
    for tile_id, seg in tile_results:
        if seg is None:
            continue
        block = tiling.get_block_with_halo(tile_id, list(halo))
        inner_local, outer = (
            tuple(slice(b, e) for b, e in zip(bl.begin, bl.end)) for bl in (block.inner_block_local, block.outer_block)
        )

        seg = _drop_parts_outside_inner_block(seg, inner_local)
        # An inner block overwrites earlier halo fills, a halo only fills background.
        target = out[lead + outer]
        free = target == 0
        free[lead + inner_local] = True
        np.copyto(target, seg, where=free & (seg != 0))
        found = True
    return found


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
        from micro_sam.v2.util import encode_image
        encode_image(predictor, to_image(image))

    have_points = points is not None and len(points) > 0
    have_boxes = boxes is not None and len(boxes) > 0
    if have_points:
        assert len(points) == len(labels)

    if not have_points and not have_boxes:
        return

    # Batched multi-object segmentation: each positive point and each box defines a separate object.
    if batched:
        return _batched_promptable_segmentation_2d(predictor, points, labels, boxes, masks)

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
            kwargs["mask_input"] = _compute_logits_from_mask(mask)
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


def _batched_promptable_segmentation_2d(predictor, points, labels, boxes, masks=None):
    """Batched 2D segmentation where each positive point and each box defines a separate object.

    Negative points are shared as negative prompts for every object. A box that comes from a
    polygon/ellipse (its entry in 'masks' is not None) also carries a soft mask-logit cue. This
    matches the batched convention of the SAM v1 annotator and the 3D unified segment widget.
    """
    shape = predictor._orig_hw[0]

    points = np.zeros((0, 2)) if points is None else np.asarray(points)
    labels = np.zeros((0,), dtype=int) if labels is None else np.asarray(labels)
    positive_points = points[labels == 1]
    negative_points = points[labels != 1]
    n_neg = len(negative_points)

    seg = np.zeros(tuple(shape), dtype="uint32")
    object_id = 0

    def _assign(masks):
        nonlocal object_id
        masks = np.asarray(masks)
        if masks.ndim == 3:  # A single object is returned as (C, H, W); add the object dimension.
            masks = masks[None]
        for curr_mask in masks:
            object_id += 1
            seg[curr_mask[0] > 0] = object_id

    # One object per positive point, each combined with the shared negative points.
    if len(positive_points) > 0:
        obj_points, obj_labels = [], []
        for pos in positive_points:
            pts = np.concatenate([pos[None], negative_points], axis=0) if n_neg else pos[None]
            lbs = np.concatenate([[1], np.zeros(n_neg, dtype=int)]) if n_neg else np.array([1])
            obj_points.append(pts)
            obj_labels.append(lbs)
        # Reverse the last axis to convert (row, col) to the (x, y) convention SAM2 expects.
        batched_points = np.stack(obj_points)[..., ::-1].copy()
        batched_labels = np.stack(obj_labels)
        # Keep 'masks': the box branch below needs the mask prompts, not this prediction.
        point_masks, _, _ = predictor.predict(
            point_coords=batched_points, point_labels=batched_labels, multimask_output=False,
        )
        _assign(point_masks)

    # One object per box, each combined with the shared negative points.
    if boxes is not None and len(boxes) > 0:
        have_box_masks = masks is not None and any(m is not None for m in masks)
        if have_box_masks:
            # A batched predict shares one 'mask_input', so each box needs its own pass.
            for bidx, box in enumerate(boxes):
                kwargs = {"box": np.array([_process_box(box, shape)]), "multimask_output": False}
                if masks[bidx] is not None:
                    kwargs["mask_input"] = _compute_logits_from_mask(np.asarray(masks[bidx]))
                if n_neg:
                    kwargs["point_coords"] = negative_points[None][..., ::-1].copy()
                    kwargs["point_labels"] = np.zeros((1, n_neg), dtype=int)
                out_masks, _, _ = predictor.predict(**kwargs)
                _assign(out_masks)
        else:
            processed_boxes = np.array([_process_box(b, shape) for b in boxes])
            kwargs = {"box": processed_boxes, "multimask_output": False}
            if n_neg:
                neg = np.repeat(negative_points[None], len(processed_boxes), axis=0)[..., ::-1].copy()
                kwargs["point_coords"] = neg
                kwargs["point_labels"] = np.zeros((len(processed_boxes), n_neg), dtype=int)
            out_masks, _, _ = predictor.predict(**kwargs)
            _assign(out_masks)

    if object_id == 0:
        return None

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
):
    """Tiled 2d promptable segmentation for the SAM2 image predictor.

    Routes the prompts to the tile-column they fall in, sets that tile's precomputed embeddings on
    the predictor (via `set_precomputed`), runs `promptable_segmentation_2d` on the tile, and
    stitches the per-tile mask into the full image. Points are in (y, x) order, as passed by the
    annotator. Same return convention as `promptable_segmentation_2d`.

    Independent active tiles run concurrently on persistent predictor replicas. By default all
    visible CUDA devices are used; pass `devices` to select or restrict them.
    """
    from bioimage_cpp.utils import Blocking
    from micro_sam.v2.util import set_precomputed

    feats = image_embeddings["features"]
    shape = tuple(int(s) for s in feats.attrs["shape"])
    tile_shape = tuple(int(s) for s in feats.attrs["tile_shape"])
    halo = tuple(int(s) for s in feats.attrs["halo"])
    tiling = Blocking([0, 0], list(shape), list(tile_shape))

    have_points = points is not None and len(points) > 0
    have_boxes = boxes is not None and len(boxes) > 0
    if not have_points and not have_boxes:
        return None

    # Grouped by tile, so an object is segmented in every tile that holds one of its prompts.
    # Points are (y, x), boxes (y0, x0, y1, x1), and a mask is cropped to the tile's outer block.
    tile_points, tile_labels, tile_boxes, tile_masks, tile_box_ids = {}, {}, {}, {}, {}
    if have_points:
        for point, label in zip(np.asarray(points), np.asarray(labels)):
            for tid in _tiles_for_point(tiling, halo, int(round(point[0])), int(round(point[1])), label):
                tile_points.setdefault(tid, []).append(point)
                tile_labels.setdefault(tid, []).append(label)
    if have_boxes:
        for bidx, box in enumerate(boxes):
            box_mask = masks[bidx] if masks is not None else None
            # A box can span several tiles. Segment its clipped portion in each (boxes are y0,x0,y1,x1).
            for tid, clipped in _box_to_tiles(tiling, halo, np.asarray(box)).items():
                tile_boxes.setdefault(tid, []).append(clipped)
                tile_box_ids.setdefault(tid, []).append(bidx + 1)
                tile_masks.setdefault(tid, []).append(
                    None if box_mask is None else _crop_mask_to_tile(tiling, halo, tid, box_mask)
                )

    tile_jobs = {}
    for tile_id in sorted(set(tile_points) | set(tile_boxes)):
        tpoints = np.asarray(tile_points.get(tile_id, [])).reshape(-1, 2)
        tlabels = np.asarray(tile_labels.get(tile_id, []), dtype=int)
        tboxes = tile_boxes.get(tile_id, [])
        # A tile with only negative points has nothing to segment.
        if not ((tlabels == 1).any() or len(tboxes) > 0):
            continue

        outer = tiling.get_block_with_halo(tile_id, list(halo)).outer_block
        y0, x0 = int(outer.begin[0]), int(outer.begin[1])
        local_points = (tpoints - np.array([y0, x0])) if len(tpoints) else tpoints
        local_boxes = [b - np.array([y0, x0, y0, x0]) for b in tboxes] if tboxes else None
        local_masks = tile_masks.get(tile_id) if tboxes else None
        tile_jobs[tile_id] = local_points, tlabels, local_boxes, local_masks

    predictor_devices = _get_image_predictor_devices(predictor, devices)
    # Spread the active tiles round-robin. Their ids are sparse, so mapping by 'tile_id % n_devices'
    # would run e.g. the tiles 0, 2, 4 on one device and leave the others idle.
    groups = {}
    for position, tile_id in enumerate(sorted(tile_jobs)):
        worker_id = position % len(predictor_devices)
        groups.setdefault(worker_id, []).append(tile_id)

    def run_group(worker_id, tile_ids):
        local_predictor, _ = predictor_devices[worker_id]
        results = []
        for tile_id in tile_ids:
            local_points, local_labels, local_boxes, local_masks = tile_jobs[tile_id]
            set_precomputed(local_predictor, image_embeddings, tile_id=tile_id)
            tile_seg = promptable_segmentation_2d(
                local_predictor, image=None, points=local_points, labels=local_labels,
                boxes=local_boxes, masks=local_masks, batched=batched,
            )
            results.append((tile_id, tile_seg))
        return results

    if len(groups) < 2:
        results = run_group(*next(iter(groups.items()))) if groups else []
    else:
        results = []
        with futures.ThreadPoolExecutor(max_workers=len(groups)) as pool:
            tasks = [pool.submit(run_group, worker_id, tile_ids) for worker_id, tile_ids in groups.items()]
            for task in tasks:
                results.extend(task.result())

    tile_results = []
    for tile_id, tile_seg in sorted(results, key=lambda result: result[0]):
        # The tile counts its boxes from 1, so map them back to the global box ids.
        if tile_seg is not None and not batched and tile_id in tile_box_ids:
            tile_seg = np.array([0] + tile_box_ids[tile_id], dtype="uint32")[tile_seg]
        tile_results.append((tile_id, tile_seg))

    out = np.zeros(shape, dtype="uint32")
    found = _stitch_tile_segmentations(out, tile_results, tiling, halo)
    return out if found else None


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

    def _anchor_per_object(self):
        """The earliest slice each object is conditioned on, keyed by its object id."""
        anchors = {}
        for key in (*self._pushed_points, *self._pushed_boxes, *self._pushed_masks):
            object_id, frame_id = key
            anchors[object_id] = min(anchors.get(object_id, frame_id), frame_id)
        return anchors

    def _replay_prompts(self, snapshot, object_ids):
        """Replay these objects' successful predictor operations onto a fresh state.

        The snapshot is taken before the first replay, because resetting the state also clears the
        history this reads, and a later group's prompts would be gone by then. Preserving operation
        order, point batching and replacement flags is necessary because SAM2 feeds the previous
        decoder logits into the next point/box operation.
        """
        self.reset_predictor()
        skip_output = getattr(self.predictor, "skip_prompt_output", None)
        with (skip_output() if skip_output is not None else contextlib.nullcontext()):
            for operation in snapshot:
                if operation.object_id in object_ids:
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

        Objects conditioned on different slices take one propagation pass each, see 'propagate_prompts'.
        """
        slices = int(self.volume.shape[0]) if z_range is None else int(z_range[1] - z_range[0] + 1)
        return slices * max(1, len(set(self._anchor_per_object().values())))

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
                'None' disables early stopping and propagates to the end of the volume.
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
            if early_stop_patience is not None:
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

        SAM2 builds its memory from the sigmoid of the logits, not from the thresholded masks. So
        thresholding the returned logits at 't' gives the masks of 'mask_threshold=t', except on the
        slices that early stopping skipped. SAM2 sets all logits of a slice to -1024 where it predicts
        that the object is absent, so a negative threshold does not recover such slices.

        Args:
            update_progress: Optional callback invoked with the number of newly processed slices.
            early_stop_patience: Stop a direction after this many consecutive empty slices.
                'None' propagates to the end of the volume.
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
        groups = {}
        for object_id, frame in self._anchor_per_object().items():
            groups.setdefault(frame, []).append(object_id)
        if len(groups) <= 1:
            return self._propagate_both_directions(**propagate_kwargs)

        # The active maps intentionally omit replaced prompts. Reconstruct from successful calls so
        # point batches, replacement boundaries and the previous-logit chain stay unchanged.
        snapshot = tuple(operation.copied() for operation in self._prompt_history)
        prompt_signatures = set(self._prompt_signatures)
        video_segments = {}
        for object_ids in groups.values():
            self._replay_prompts(snapshot, set(object_ids))
            for frame, per_object in self._propagate_both_directions(**propagate_kwargs).items():
                video_segments.setdefault(frame, {}).update(per_object)

        self._replay_prompts(snapshot, set().union(*groups.values()))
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
        scale = float(image_size) / max(orig_hw)  # Resize-longest, into the model frame.

        image_embed, high_res_feats = self._image_features_for_frame(frame_idx)

        # Box (labels 2, 3) plus any correction points, in (x, y), scaled into the model frame.
        coords, labs = [], []
        if box is not None:
            box = np.asarray(box, dtype="float32").reshape(2, 2) * scale
            coords.append(torch.as_tensor(box, dtype=torch.float, device=device))
            labs.append(torch.tensor([2, 3], dtype=torch.int, device=device))
        if points is not None and len(points) > 0:
            pts = np.asarray(points, dtype="float32") * scale
            coords.append(torch.as_tensor(pts, dtype=torch.float, device=device))
            labs.append(torch.as_tensor(np.asarray(labels), dtype=torch.int, device=device))
        concat_points = (torch.cat(coords)[None], torch.cat(labs)[None]) if coords else None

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

        if self._image_style_trafo is None:
            self._image_style_trafo = ResizeLongestSideTransforms(resolution=image_size, mask_threshold=0.0)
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

    def predict(self, update_progress=None, early_stop_patience=None, z_range=None, mask_threshold=0.0):
        """Propagate the pushed prompts and paint the objects into one label volume.

        Where objects overlap, the object with the higher id wins.

        Args:
            update_progress: Optional callback invoked with the number of newly processed slices.
            early_stop_patience: Stop a direction after this many consecutive empty slices.
                'None' propagates to the end of the volume.
            z_range: An optional inclusive '(z_min, z_max)' bound on the propagated slices.
            mask_threshold: The logit threshold that binarizes the masks.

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
    """

    def __init__(self, predictor, volume, volume_embeddings, devices: Devices = None, **kwargs):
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
        for segmenter in self._segmenters.values():
            segmenter.reset_predictor()
        self._segmenters = {}
        self._tile_workers = {}
        self._prompt_signatures = set()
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

    def _outer_offset(self, tile_id):
        """Return the (y0, x0) origin of the tile's outer (halo-included) block."""
        outer = self.tiling.get_block_with_halo(tile_id, list(self.halo)).outer_block
        return int(outer.begin[0]), int(outer.begin[1])

    def _build_segmenter(self, tile_id, worker_id):
        """Create a `PromptableSegmentation3D` for one tile column on one worker's device."""
        from micro_sam.v2.util import _load_list_datasets

        outer = self.tiling.get_block_with_halo(tile_id, list(self.halo)).outer_block
        bb = (slice(int(outer.begin[0]), int(outer.end[0])), slice(int(outer.begin[1]), int(outer.end[1])))
        sub_volume = np.ascontiguousarray(self.volume[:, bb[0], bb[1]])

        feats = self.volume_embeddings["features"]
        tile_dataset = feats[str(tile_id)]
        # Lazy, so the tile-column is streamed a frame at a time rather than materialised.
        tile_embeddings = {
            "features": tile_dataset,
            "pos_enc": _load_list_datasets(self.volume_embeddings["pos_enc"], str(tile_id), lazy_loading=True),
            "fpn": _load_list_datasets(self.volume_embeddings["fpn"], str(tile_id), lazy_loading=True),
            "input_size": tile_dataset.attrs["input_size"],
            "original_size": tile_dataset.attrs["original_size"],
        }
        predictor, device = self._predictor_devices[worker_id]
        return PromptableSegmentation3D(predictor, sub_volume, tile_embeddings, device=device, **self._kwargs)

    def _get_segmenter(self, tile_id):
        key = (tile_id, self._worker_id(tile_id))
        if key not in self._segmenters:
            self._segmenters[key] = self._build_segmenter(*key)
        return self._segmenters[key]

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
        outer = self.tiling.get_block_with_halo(tile_id, list(self.halo)).outer_block
        bounding_box = tuple(slice(int(b), int(e)) for b, e in zip(outer.begin, outer.end))
        return video_segments, bounding_box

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
        unions the per-tile masks - so an object spanning tiles is segmented on both sides.
        """
        have_points = points is not None and len(points) > 0
        have_boxes = boxes is not None and len(boxes) > 0
        have_masks = masks is not None and any(m is not None for m in masks)
        if not have_points and not have_boxes and not have_masks:
            return None

        tile_points, tile_labels, tile_boxes, tile_masks = {}, {}, {}, {}
        if have_points:
            for point, label in zip(np.asarray(points), np.asarray(labels)):
                # (y, x) from (x, y).
                y, x = int(round(point[1])), int(round(point[0]))
                for tid in _tiles_for_point(self.tiling, self.halo, y, x, label):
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

        tile_jobs = {}
        for tile_id in sorted(set(tile_points) | set(tile_boxes)):
            tpoints = np.asarray(tile_points.get(tile_id, [])).reshape(-1, 2)
            tlabels = np.asarray(tile_labels.get(tile_id, []), dtype=int)
            tboxes = tile_boxes.get(tile_id, [])
            if not ((tlabels == 1).any() or len(tboxes) > 0):
                continue
            y0, x0 = self._outer_offset(tile_id)
            local_points = (tpoints - np.array([x0, y0])) if len(tpoints) else None
            local_boxes = [b - np.array([x0, y0, x0, y0]) for b in tboxes] if tboxes else None
            local_masks = tile_masks.get(tile_id) if tboxes else None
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
        found = _stitch_tile_segmentations(
            out, self.map_tiles(sorted(tile_jobs), segment_tile), self.tiling, self.halo,
        )
        return out if found else None

    def add_point_prompts(self, frame_ids, points, point_labels, object_id=None, multiple_objects=False):
        """Add point prompts. Points are in (y, x) order. Each is routed to the tile it falls in, so
        an object with prompts in several tiles is added to each of those tiles. A negative point also
        goes to the other tiles whose outer block holds it, but only to those that already hold its
        object or get another point of it in this call."""
        if points is None or len(points) == 0:
            return
        if object_id is None:
            object_id = 1

        points, point_labels = np.asarray(points), np.asarray(point_labels)
        # One frame and object id per point, so a tile gets the ids of just its points.
        frame_ids, object_ids = (
            np.broadcast_to(np.asarray(ids), (len(points),)).tolist() for ids in (frame_ids, object_id)
        )
        routes = [
            _tiles_for_point(self.tiling, self.halo, int(round(y)), int(round(x)), label)
            for (y, x), label in zip(points, point_labels)
        ]
        owned = {(route[0], obj_id) for route, obj_id in zip(routes, object_ids)}

        def holds(tile_id, obj_id):
            return (tile_id, obj_id) in owned or any(
                key[0] == tile_id and obj_id in state._anchor_per_object() for key, state in self._segmenters.items()
            )

        tile_prompts = {}
        for point, label, frame_id, obj_id, route in zip(points, point_labels, frame_ids, object_ids, routes):
            for tid in route:
                if tid == route[0] or holds(tid, obj_id):
                    tile_prompts.setdefault(tid, []).append((point, label, frame_id, obj_id))

        for tile_id, prompts in tile_prompts.items():
            tpoints, tlabels, tframes, tobjects = zip(*prompts)
            y0, x0 = self._outer_offset(tile_id)
            self._get_segmenter(tile_id).add_point_prompts(
                frame_ids=list(tframes), points=np.asarray(tpoints) - np.array([y0, x0]),
                point_labels=np.asarray(tlabels), object_id=list(tobjects), multiple_objects=multiple_objects,
            )

    def add_box_prompts(self, frame_ids, boxes=None, object_id=None):
        """Add box prompts (y0, x0, y1, x1). A box spanning several tiles is added, clipped, to each."""
        if boxes is None or len(boxes) == 0:
            return
        # One object id per box. Default to a single object (id 1) when not batched.
        if object_id is None:
            object_id = [1] * len(boxes)
        elif not isinstance(object_id, list):
            object_id = [object_id] * len(boxes)
        # Group the (clipped) boxes and their object ids by the tile each falls in.
        tile_boxes, tile_ids = {}, {}
        for box, obj_id in zip(boxes, object_id):
            for tid, clipped in _box_to_tiles(self.tiling, self.halo, np.asarray(box)).items():
                tile_boxes.setdefault(tid, []).append(clipped)
                tile_ids.setdefault(tid, []).append(obj_id)
        for tile_id, tboxes in tile_boxes.items():
            y0, x0 = self._outer_offset(tile_id)
            local_boxes = [b - np.array([y0, x0, y0, x0]) for b in tboxes]
            self._get_segmenter(tile_id).add_box_prompts(
                frame_ids=frame_ids, boxes=np.array(local_boxes), object_id=tile_ids[tile_id],
            )

    def add_mask_prompts(self, frame_ids, masks=None, object_id=None, refine=True):
        """Add mask prompts. Each mask is routed to the tiles its filled region overlaps, cropped to
        each tile's outer block, and added there (so a mask spanning tiles is added on both sides)."""
        if masks is None or len(masks) == 0:
            return
        masks = [np.asarray(m) for m in masks]
        # One object id per mask. Default to a single object (id 1) when not batched.
        if object_id is None:
            object_id = [1] * len(masks)
        elif not isinstance(object_id, list):
            object_id = [object_id] * len(masks)

        for mask, obj_id in zip(masks, object_id):
            ys, xs = np.nonzero(mask)
            if len(ys) == 0:
                continue
            box_yx = np.array([ys.min(), xs.min(), ys.max() + 1, xs.max() + 1])
            for tid in _box_to_tiles(self.tiling, self.halo, box_yx):
                self._get_segmenter(tid).add_mask_prompts(
                    frame_ids=frame_ids, masks=[_crop_mask_to_tile(self.tiling, self.halo, tid, mask)],
                    object_id=obj_id, refine=refine,
                )

    def predict(self, update_progress=None, early_stop_patience=None, z_range=None, mask_threshold=0.0):
        """Propagate the prompts in every active tile and stitch the results into the full volume.

        Each tile predicts over its outer (halo-included) block, and `_stitch_tile_segmentations`
        combines the tiles. Object ids are kept across tiles, so an object that was prompted in several
        tiles keeps one id and is merged across the tile boundaries. An object that a tile tracks up to
        the edge of its outer block is continued in the neighbouring tile, see `_hand_off_objects`.
        'mask_threshold' is the logit threshold that binarizes the masks.
        """
        segmentation = np.zeros(self.shape, dtype="uint64")

        def predict_tile(tile_id, tile_update=None):
            return self._get_segmenter(tile_id).predict(
                update_progress=tile_update, early_stop_patience=early_stop_patience, z_range=z_range,
                mask_threshold=mask_threshold,
            )

        tile_results = self.map_tiles(self.active_tiles, predict_tile, update_progress=update_progress)
        _stitch_tile_segmentations(segmentation, tile_results, self.tiling, self.halo)
        self._hand_off_objects(segmentation, tile_results, early_stop_patience, z_range, mask_threshold)
        return segmentation

    def _edge_contacts(self, tile_id, seg, z_offset):
        """Find the slices where the objects of a tile result touch the edge of the tile's outer block.

        Edges on the border of the volume are skipped. A pixel on the outer edge lies in the inner
        block of a neighbouring tile, which is the tile that can continue the object.

        Args:
            tile_id: The tile.
            seg: The label stack over the tile's outer block, (Z, H, W).
            z_offset: The slice index of the first slice of 'seg'.

        Returns:
            Mapping from (label, neighbour tile id) to the sorted slice indices of the contacts.
        """
        outer = self.tiling.get_block_with_halo(tile_id, list(self.halo)).outer_block
        (y0, x0), (y1, x1) = outer.begin, outer.end
        ys, xs = np.arange(y0, y1), np.arange(x0, x1)
        edges = []
        if y0 > 0:
            edges.append((seg[:, 0, :], np.full_like(xs, y0), xs))
        if y1 < self.shape[1]:
            edges.append((seg[:, -1, :], np.full_like(xs, y1 - 1), xs))
        if x0 > 0:
            edges.append((seg[:, :, 0], ys, np.full_like(ys, x0)))
        if x1 < self.shape[2]:
            edges.append((seg[:, :, -1], ys, np.full_like(ys, x1 - 1)))

        # The tiling starts at the origin and numbers its tiles row by row.
        block_shape, n_columns = self.tiling.block_shape, self.tiling.blocks_per_axis[1]
        contacts = {}
        for edge, edge_ys, edge_xs in edges:
            zs, positions = np.nonzero(edge)
            neighbours = (edge_ys[positions] // block_shape[0]) * n_columns + edge_xs[positions] // block_shape[1]
            for label, neighbour, z in set(zip(edge[zs, positions].tolist(), neighbours.tolist(), zs.tolist())):
                contacts.setdefault((int(label), int(neighbour)), set()).add(z + z_offset)
        return {key: sorted(slices) for key, slices in contacts.items()}

    def _hand_off_objects(self, segmentation, tile_results, early_stop_patience, z_range, mask_threshold):
        """Continue the objects that leave the view of their tile in the neighbouring tile.

        A tile only sees its outer block. When it tracks an object up to the edge of that block, the
        neighbouring tile across the edge is seeded with the object's mask on the slice before the
        first contact, where the tile still sees the whole object. The neighbour propagates it away
        from the slice the object was prompted on, until it loses the object, and can hand it on in
        turn. A tile never receives an object it already holds. The handed-off masks fill only
        background voxels of 'segmentation', so the tiles' own predictions take priority.

        Args:
            segmentation: The stitched label volume, updated in place.
            tile_results: The (tile_id, seg) pairs of the active tiles, as filtered by the stitching.
                The list is emptied, so the tile results are freed before the hand-off passes run.
            early_stop_patience: The early stopping of the handed-off passes. If None, they stop after
                two empty slices, because the object has then left the neighbour's view.
            z_range: The optional inclusive slice range to propagate in.
            mask_threshold: The logit threshold that binarizes the masks.
        """
        lo, hi = (0, self.shape[0] - 1) if z_range is None else (int(z_range[0]), int(z_range[1]))
        patience = 2 if early_stop_patience is None else early_stop_patience

        # Each source is (tile_id, label stack, first slice, anchor slice per label, slice range,
        # object id of all labels or None if the labels are the object ids).
        sources, held = [], set()
        for tile_id, seg in tile_results:
            anchors = self._get_segmenter(tile_id)._anchor_per_object()
            held.update((object_id, tile_id) for object_id in anchors)
            sources.append((tile_id, seg, 0, anchors, (lo, hi), None))
        tile_results.clear()

        def run(worker_id, job):
            tile_id, object_id, seed, mask, job_range = job
            segmenter = self._build_segmenter(tile_id, worker_id)
            try:
                segmenter.add_mask_prompts(frame_ids=seed, masks=[mask], object_id=object_id, refine=False)
                return segmenter.propagate_prompts(
                    early_stop_patience=patience, z_range=job_range, mask_threshold=mask_threshold,
                )
            finally:
                segmenter.release()

        devices = [device for _, device in self._predictor_devices]
        while sources:
            jobs = []
            for tile_id, seg, z_offset, anchors, (start, stop), fixed_id in sources:
                outer = self.tiling.get_block_with_halo(tile_id, list(self.halo)).outer_block
                outer = tuple(slice(b, e) for b, e in zip(outer.begin, outer.end))
                for (label, neighbour), slices in self._edge_contacts(tile_id, seg, z_offset).items():
                    object_id = label if fixed_id is None else fixed_id
                    if (object_id, neighbour) in held or label not in anchors:
                        continue
                    anchor = anchors[label]
                    after = [z for z in slices if z >= anchor]
                    before = [z for z in slices if z <= anchor]
                    # Seed slice -> slice range of the pass. Both directions share a seed on the anchor.
                    seeds = {}
                    if after:
                        seed = max(after[0] - 1, anchor)
                        seeds[seed] = (seed, stop)
                    if before:
                        seed = min(before[-1] + 1, anchor)
                        seeds[seed] = (start, stop) if seed in seeds else (start, seed)

                    for seed, job_range in seeds.items():
                        if job_range[0] == job_range[1]:
                            continue
                        plane = np.zeros(self.shape[1:], dtype=bool)
                        plane[outer] = seg[seed - z_offset] == label
                        mask = _crop_mask_to_tile(self.tiling, self.halo, neighbour, plane)
                        if mask.any():
                            jobs.append((neighbour, object_id, seed, mask, job_range))
                            held.add((object_id, neighbour))

            sources = []
            for (tile_id, object_id, seed, mask, job_range), frames in zip(
                jobs, map_jobs_over_devices(devices, jobs, run)
            ):
                if not frames:
                    continue
                first = min(frames)
                stack = np.zeros((max(frames) - first + 1,) + mask.shape, dtype=bool)
                for z, masks in frames.items():
                    stack[z - first] = _crop_to_original_shape(masks[object_id].squeeze(), mask.shape)

                block = self.tiling.get_block_with_halo(tile_id, list(self.halo))
                inner_local = tuple(
                    slice(b, e) for b, e in zip(block.inner_block_local.begin, block.inner_block_local.end)
                )
                stack = _drop_parts_outside_inner_block(stack, inner_local)
                outer = tuple(slice(b, e) for b, e in zip(block.outer_block.begin, block.outer_block.end))
                target = segmentation[(slice(first, first + len(stack)),) + outer]
                target[stack & (target == 0)] = object_id
                sources.append((tile_id, stack.view("uint8"), first, {1: seed}, job_range, object_id))
