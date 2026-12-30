"""Promptable tracking of one object in a 3d timeseries, (T, Z, Y, X), with the SAM2 video predictor.

The image encoder of SAM2 sees one frame at a time. So the embeddings of a (T, Z, Y, X) timeseries are the
embeddings of its T * Z planes. The video predictor can then follow an object along any sequence of these planes.
`PromptableTracking3D` uses two such sequences:
- The planes of one timepoint: the tracker propagates the object through z, which gives its volume.
- One plane per timepoint: the tracker propagates the object through time.
The plane of the next timepoint is the largest plane of the object in the current timepoint. So the sequence
through time follows an object that moves in z.
"""

import os
import shutil
import hashlib
from typing import Callable, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np

import torch

from micro_sam.v2.normalization import VIDEO_PREPROCESSING, preprocessing_tag
from micro_sam.v2.prompt_based_segmentation import PromptableSegmentation3D, _crop_to_original_shape
from micro_sam.v2.util import (
    _normalization_bounds_digest, model_norm_percentiles, precision_name, recommend_batch_size, warn_about_precision,
)
from micro_sam.util import (
    _open_embeddings, _compute_data_signature, _create_dataset_with_data, handle_pbar, make_temp_embedding_path,
)
from micro_sam.v2.batched_inference import (
    _create_feature_dataset, _create_feature_levels, _forward_video_batch, _load_feature_levels,
    _normalization_sample_slices, _prepare_video_frame, _volume_normalization_bounds,
)


class FlatPlanes:
    """The planes of a 3d timeseries, (T, Z, Y, X), as a volume, (T * Z, Y, X), that reads its data lazily.

    So a dask or zarr timeseries is not loaded into memory.

    Args:
        timeseries: The timeseries with the shape (T, Z, Y, X).
    """

    def __init__(self, timeseries):
        if timeseries.ndim != 4:
            raise ValueError(f"The timeseries has the shape {timeseries.shape}. It must have the shape (T, Z, Y, X).")
        self.timeseries = timeseries
        n_timepoints, self.n_planes = (int(size) for size in timeseries.shape[:2])
        self.shape = (n_timepoints * self.n_planes, *(int(size) for size in timeseries.shape[2:]))
        self.dtype = timeseries.dtype
        self.ndim = 3

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index):
        if isinstance(index, slice):
            planes = range(*index.indices(self.shape[0]))
            if not planes:
                return np.zeros((0, *self.shape[1:]), dtype=self.dtype)
            return np.stack([self[plane] for plane in planes])
        t, z = divmod(int(index), self.n_planes)
        return np.asarray(self.timeseries[t, z])


class _OnDemandLevel:
    """One stored array of `OnDemandEmbeddings`. A read computes the plane if the store does not have it."""

    def __init__(self, embeddings, dataset):
        self.embeddings = embeddings
        self.dataset = dataset

    def __getitem__(self, index):
        self.embeddings.require(int(index))
        return self.dataset[index]


class OnDemandEmbeddings(dict):
    """Volume embeddings that the encoder computes when the predictor reads a plane for the first time.

    The embeddings have the keys and the layout of the volume embeddings of `precompute_image_embeddings`.
    A zarr store holds the computed planes, so a plane is computed once.

    Args:
        predictor: The SAM2 video predictor.
        volume: The volume with the shape (N, Y, X).
        save_path: The path to the zarr store. A store of an earlier run keeps its planes. None uses a
            temporary store.
        group_size: The number of planes in one group, e.g. the planes of one timepoint. A missing plane is
            computed together with its neighbors in the same group. None uses one group for all planes.
        batch_size: The largest number of planes that the encoder computes at a time. None uses the
            recommended batch size of the device.
        verbose: Whether to show the progress of the first read of the volume.
        pbar_init: The callback that starts an external progress bar. It gets the total and the description.
        pbar_update: The callback that updates an external progress bar. It gets the number of new steps.
    """

    def __init__(
        self, predictor, volume, save_path: Optional[Union[str, os.PathLike]] = None,
        group_size: Optional[int] = None, batch_size: Optional[int] = None,
        verbose: bool = True, pbar_init: Optional[Callable] = None, pbar_update: Optional[Callable] = None,
    ):
        self.volume = volume
        self.model = getattr(predictor, "model", predictor)
        self.image_size = int(predictor.image_size)
        self.n_planes = int(volume.shape[0])
        self.group_size = self.n_planes if group_size is None else int(group_size)
        device = next(self.model.parameters()).device
        if batch_size is None:
            batch_size = recommend_batch_size(getattr(self.model, "model_type", ""), device, n_jobs=self.group_size)
        self.batch_size = max(1, int(batch_size))
        # Called with the planes before the encoder computes them, e.g. to show the progress.
        self.on_compute = None
        self._is_temporary = save_path is None
        self.path = make_temp_embedding_path() if self._is_temporary else str(save_path)
        self.root = _open_embeddings(self.path, mode="a")
        if "features" in self.root and "computed" not in self.root:
            raise RuntimeError(
                f"The embeddings at '{self.path}' are not on-demand embeddings of a 3d timeseries. They are "
                "complete embeddings, or their first computation did not finish. "
                "Use a new path for the embeddings or delete them."
            )

        # The normalization and the data signature read the volume, which takes long for a large volume.
        _, pbar_init, pbar_update, pbar_close = handle_pbar(verbose, pbar_init, pbar_update)
        pbar_init(len(_normalization_sample_slices(self.n_planes)) + self.n_planes, "Read timeseries")
        try:
            self.bounds = _volume_normalization_bounds(
                volume, update_progress=pbar_update, percentiles=model_norm_percentiles(self.model),
            )
            data_signature = _compute_data_signature(volume, update_progress=pbar_update)
        finally:
            pbar_close()

        signature = {
            "data_signature": data_signature,
            "model_name": getattr(self.model, "model_type", ""),
            "model_hash": getattr(self.model, "_hash", None),
            "normalization": preprocessing_tag(VIDEO_PREPROCESSING, model_norm_percentiles(self.model)),
            "normalization_bounds_digest": _normalization_bounds_digest(self.bounds),
            # The annotator reads 'input_size' as the mark of a usable store.
            "input_size": self.image_size,
            "original_size": [int(size) for size in volume.shape[1:3]],
        }
        precision = precision_name(device)
        if "computed" in self.root:
            for key, value in signature.items():
                if key not in self.root.attrs or self.root.attrs[key] != value:
                    raise RuntimeError(
                        f"The embeddings at '{self.path}' have another '{key}'. Use a new path for the embeddings."
                    )
            warn_about_precision(self.path, self.root.attrs.get("precision"), precision)
            self._computed = self.root["computed"][:].astype(bool)
            self._datasets = (
                self.root["features"], _load_feature_levels(self.root["pos_enc"], True),
                _load_feature_levels(self.root["fpn"], True),
            )
        else:
            for key, value in signature.items():
                self.root.attrs[key] = value
            self.root.attrs["precision"] = precision
            self._computed = np.zeros(self.n_planes, dtype=bool)
            self._datasets = None
            # The first plane gives the shapes of the datasets.
            self.require(0)

        features, pos_enc, fpn = self._datasets
        super().__init__(
            features=_OnDemandLevel(self, features), pos_enc=pos_enc,
            fpn=[_OnDemandLevel(self, level) for level in fpn], input_size=self.image_size,
            original_size=tuple(int(size) for size in volume.shape[1:3]),
        )

    @property
    def n_computed(self) -> int:
        """The number of planes in the store."""
        return int(self._computed.sum())

    def _create_datasets(self, result):
        features = _create_feature_dataset(self.root, "features", self.n_planes, result["features"])
        # The planes share one positional encoding.
        pos_enc = _create_feature_levels(self.root.require_group("pos_enc"), 1, result["pos_enc"])
        for dataset, value in zip(pos_enc, result["pos_enc"]):
            dataset[0] = value
        fpn = _create_feature_levels(self.root.require_group("fpn"), self.n_planes, result["fpn"])
        _create_dataset_with_data(self.root, "computed", data=self._computed.astype("uint8"))
        self._datasets = (features, pos_enc, fpn)

    def require(self, index: int):
        """Compute the plane and its missing neighbors in the same group if the store does not have the plane."""
        if self._computed[index]:
            return
        group_start = (index // self.group_size) * self.group_size
        group_stop = min(group_start + self.group_size, self.n_planes)
        start = max(group_start, min(index - self.batch_size // 2, group_stop - self.batch_size))
        stop = min(start + self.batch_size, group_stop)
        planes = [plane for plane in range(start, stop) if not self._computed[plane]]
        if self.on_compute is not None:
            self.on_compute(planes)

        device = next(self.model.parameters()).device
        items = []
        for plane in planes:
            raw = np.asarray(self.volume[plane])
            tensor = _prepare_video_frame(raw, self.image_size, bounds=self.bounds)
            items.append({"tensor": tensor, "original_size": tuple(int(size) for size in raw.shape[:2])})
        with torch.no_grad():
            results = _forward_video_batch(self.model, items, device)

        if self._datasets is None:
            self._create_datasets(results[0])
        features, _, fpn = self._datasets
        for plane, result in zip(planes, results):
            features[plane] = result["features"]
            for dataset, value in zip(fpn, result["fpn"]):
                dataset[plane] = value
            self._computed[plane] = True
        self.root["computed"][:] = self._computed.astype("uint8")

    def close(self):
        """Close the embedding store. Remove it if it is a temporary directory."""
        if getattr(self, "root", None) is not None:
            store = getattr(self.root, "store", None)
            if store is not None and hasattr(store, "close"):
                store.close()
            self.root = None
        if getattr(self, "_is_temporary", False) and getattr(self, "path", None):
            if shutil is not None:
                shutil.rmtree(self.path, ignore_errors=True)
            self._is_temporary = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class _PlaneSubset:
    """The planes of a stored per-plane array at the given indices. The index list can change at any time."""

    def __init__(self, data, indices):
        self.data = data
        self.indices = indices

    def __getitem__(self, index):
        return self.data[self.indices[index]]


def _subset_embeddings(embeddings, indices):
    """Get a view of volume embeddings whose frame i is the plane indices[i]."""
    subset = dict(embeddings)
    subset["features"] = _PlaneSubset(embeddings["features"], indices)
    subset["fpn"] = [_PlaneSubset(level, indices) for level in embeddings["fpn"]]
    return subset


def _largest_plane(volume_mask):
    return int(np.argmax(volume_mask.sum(axis=(1, 2))))


def pack_mask(mask: np.ndarray) -> np.ndarray:
    """Pack a boolean mask to one bit per element."""
    return np.packbits(mask)


def unpack_mask(packed: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Get the boolean mask with the given shape from the result of `pack_mask`."""
    return np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape) == 1


class PromptableTracking3D:
    """Promptable tracking of one object in a 3d timeseries.

    The prompts of a timepoint give the volume of the object in it. The tracker propagates the object forward in
    time from the first prompted timepoint. A later prompted timepoint corrects the track.

    The tracker keeps the last volume of each timepoint. A new run segments a volume again only if its prompts
    changed, so a correction is fast on the timepoints that it does not change.

    Args:
        predictor: The SAM2 video predictor.
        timeseries: The timeseries with the shape (T, Z, Y, X). The tracker only reads its shape.
        embeddings: The volume embeddings of the timeseries with its first two axes flattened. So the plane
            (t, z) is the frame t * Z + z. Use `OnDemandEmbeddings` to compute only the planes that a track needs,
            or `precompute_image_embeddings(predictor, timeseries.reshape(-1, Y, X), ndim=3)` for all planes.
        device: The torch device. None uses the device of the predictor.
        z_patience: The number of consecutive planes without the object that stops the propagation through z.
    """

    def __init__(self, predictor, timeseries, embeddings, device=None, z_patience=2):
        if timeseries.ndim != 4:
            raise ValueError(f"The timeseries has the shape {timeseries.shape}. It must have the shape (T, Z, Y, X).")
        if embeddings.get("input_size") is None:
            raise ValueError(
                "The 3d tracking does not support tiled embeddings. Compute the embeddings without tiling."
            )
        self.predictor = predictor
        self.shape = tuple(int(s) for s in timeseries.shape)
        self.z_patience = z_patience
        n_timepoints, n_planes, height, width = self.shape

        # The segmenters read the shape of their volume only, so these arrays hold no data.
        self._volume_planes = list(range(n_planes))
        self._volume_segmenter = PromptableSegmentation3D(
            predictor, np.broadcast_to(np.uint8(0), (n_planes, height, width)),
            _subset_embeddings(embeddings, self._volume_planes), device=device,
        )
        self._time_planes = [t * n_planes for t in range(n_timepoints)]
        self._time_segmenter = PromptableSegmentation3D(
            predictor, np.broadcast_to(np.uint8(0), (n_timepoints, height, width)),
            _subset_embeddings(embeddings, self._time_planes), device=device,
        )
        self._points = {}  # (t, z) -> list of (y, x, label)
        self._boxes = {}  # (t, z) -> list of boxes
        # The timepoint whose planes the volume segmenter reads.
        self._volume_timepoint = 0
        # The last volume of each timepoint: t -> (key of the volume prompts, packed boolean mask).
        self._volumes = {}

    def add_point_prompts(self, t: int, z: int, points: np.ndarray, point_labels: np.ndarray):
        """Add point prompts, (N, 2) in (y, x) order, on the plane z of the timepoint t."""
        prompts = self._points.setdefault((int(t), int(z)), [])
        for (y, x), label in zip(points, point_labels):
            prompts.append((float(y), float(x), int(label)))

    def add_box_prompts(self, t: int, z: int, boxes: np.ndarray):
        """Add box prompts, in (y0, x0, y1, x1) order, on the plane z of the timepoint t."""
        self._boxes.setdefault((int(t), int(z)), []).extend(np.asarray(box, dtype="float32") for box in boxes)

    def remove_prompts(self, t: int):
        """Remove the prompts on all planes of the timepoint t."""
        self._points = {key: value for key, value in self._points.items() if key[0] != t}
        self._boxes = {key: value for key, value in self._boxes.items() if key[0] != t}

    def clear_prompts(self):
        """Remove all prompts. The cached features and the cached volumes stay."""
        self._points, self._boxes = {}, {}

    def reset_predictor(self):
        """Remove all prompts and free the device memory of the propagation. The cached volumes stay."""
        self.clear_prompts()
        self._volume_segmenter.reset_predictor()
        self._time_segmenter.reset_predictor()

    def prompted_timepoints(self) -> List[int]:
        """Get the sorted timepoints that have a prompt."""
        return sorted({t for t, _ in (*self._points, *self._boxes)})

    def _enter_timepoint(self, t):
        if t == self._volume_timepoint:
            # The planes do not change, so the cached features of the planes stay valid.
            self._volume_segmenter.reset_tracking()
            return
        self._volume_segmenter.release()
        self._volume_planes[:] = range(t * self.shape[1], (t + 1) * self.shape[1])
        self._volume_timepoint = t

    def _cached_volume(self, t, key, segment):
        """Get the cached volume of the timepoint if it has the same key, or segment the volume.

        The cache holds one volume per timepoint, so the number of corrections does not increase its size.
        """
        key = hashlib.sha1(repr(key).encode()).hexdigest()
        cached_key, packed = self._volumes.get(t, (None, None))
        if cached_key == key:
            return unpack_mask(packed, self.shape[1:])
        volume_mask = segment()
        self._volumes[t] = (key, pack_mask(volume_mask))
        return volume_mask

    def segment_timepoint(self, t: int) -> np.ndarray:
        """Segment the object at the timepoint t from the prompts on its planes, without tracking.

        Returns:
            The boolean mask of the object with the shape (Z, Y, X).
        """
        prompts = (
            [(key, [box.tolist() for box in boxes]) for key, boxes in self._boxes.items() if key[0] == t],
            [(key, points) for key, points in self._points.items() if key[0] == t],
        )
        return self._cached_volume(t, ("prompts", prompts), lambda: self._segment_timepoint(t))

    def _segment_timepoint(self, t):
        self._enter_timepoint(t)
        segmenter = self._volume_segmenter
        for (prompt_t, z), boxes in self._boxes.items():
            if prompt_t == t:
                segmenter.add_box_prompts(frame_ids=z, boxes=boxes)
        for (prompt_t, z), points in self._points.items():
            if prompt_t == t:
                points = np.array(points)
                segmenter.add_point_prompts(frame_ids=z, points=points[:, :2], point_labels=points[:, 2])
        return segmenter.predict(early_stop_patience=self.z_patience) == 1

    def _volume_from_mask(self, t, z, mask):
        """Segment the volume of the object at a timepoint from its mask on one plane."""
        mask_digest = hashlib.sha1(np.packbits(mask).tobytes()).hexdigest()
        return self._cached_volume(t, ("mask", z, mask_digest), lambda: self._segment_from_mask(t, z, mask))

    def _segment_from_mask(self, t, z, mask, refine=False):
        self._enter_timepoint(t)
        self._volume_segmenter.add_mask_prompts(frame_ids=z, masks=[mask], refine=refine)
        return self._volume_segmenter.predict(early_stop_patience=self.z_patience) == 1

    def get_progress_total(self, t_range: Optional[Tuple[int, int]] = None) -> int:
        """Get the number of timepoints that `predict` processes: from the first prompted one to the end."""
        t_min, t_max = (0, self.shape[0] - 1) if t_range is None else t_range
        prompted = [t for t in self.prompted_timepoints() if t_min <= t <= t_max]
        return t_max - min(prompted) + 1 if prompted else 0

    def propagate(self, t_range: Optional[Tuple[int, int]] = None) -> Iterator[Tuple[int, np.ndarray]]:
        """Track the object forward in time from its first prompted timepoint.

        Args:
            t_range: The inclusive bound (t_min, t_max) on the timepoints. None uses all timepoints.

        Yields:
            The timepoint and the boolean mask of the object in it with the shape (Z, Y, X).
        """
        n_timepoints, n_planes, height, width = self.shape
        t_min, t_max = (0, n_timepoints - 1) if t_range is None else t_range
        try:
            yield from self._propagate(t_min, t_max)
        finally:
            # The next run starts from a new state, so this state must not hold device memory until then.
            self._time_segmenter.release()

    def _propagate(self, t_min, t_max):
        n_timepoints, n_planes, height, width = self.shape
        time_segmenter = self._time_segmenter
        time_segmenter.release()
        prompted_volumes = {}
        for t in self.prompted_timepoints():
            if not t_min <= t <= t_max:
                continue
            volume_mask = self.segment_timepoint(t)
            if not volume_mask.any():
                continue
            z = _largest_plane(volume_mask)
            prompted_volumes[t] = volume_mask
            self._time_planes[t] = t * n_planes + z
            time_segmenter.add_mask_prompts(frame_ids=t, masks=[volume_mask[z]], refine=False)
        if not prompted_volumes:
            return

        t_start = min(prompted_volumes)
        for t, _, logits in self.predictor.propagate_in_video(
            time_segmenter.inference_state, start_frame_idx=t_start, max_frame_num_to_track=t_max - t_start,
        ):
            z = self._time_planes[t] - t * n_planes
            if t in prompted_volumes:
                volume_mask = prompted_volumes[t]
            else:
                mask = _crop_to_original_shape((logits[0, 0] > 0).cpu().numpy(), (height, width))
                if mask.any():
                    volume_mask = self._volume_from_mask(t, z, mask)
                else:
                    volume_mask = np.zeros((n_planes, height, width), dtype=bool)
            yield t, volume_mask

            # The predictor reads the plane of the next timepoint after this point.
            if volume_mask.any():
                z = _largest_plane(volume_mask)
            if t + 1 < n_timepoints and t + 1 not in prompted_volumes:
                self._time_planes[t + 1] = (t + 1) * n_planes + z

    def predict(
        self, t_range: Optional[Tuple[int, int]] = None, update_progress: Optional[Callable] = None,
    ) -> Dict[int, np.ndarray]:
        """Track the object and return its mask per timepoint.

        Args:
            t_range: The inclusive bound (t_min, t_max) on the timepoints. None uses all timepoints.
            update_progress: The callback for the progress. It gets the number of new timepoints.

        Returns:
            The dictionary that maps each timepoint to the boolean mask of the object with the shape (Z, Y, X).
        """
        track = {}
        for t, volume_mask in self.propagate(t_range=t_range):
            track[t] = volume_mask
            if update_progress is not None:
                update_progress(1)
        return track
