"""Batched, pipelined, multi-GPU SAM2 inference: scheduling engine, encoder embeddings and decoder predictions.

One encoder pass can write two outputs: the image embeddings and the prediction of the segmentation decoder.
The decoder needs the features of the image encoder before the projections of the SAM2 mask decoder.
The embeddings hold only the projected features, so the decoder cannot run on stored embeddings.
"""

import gc
import os
import math
import queue
import warnings
import threading
import contextlib
import collections
from copy import deepcopy
from functools import partial
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

import torch

from micro_sam.util import _create_dataset_without_data, _ensure_rgb, get_blocks_in_mask
from .transforms.resize import get_preprocess_shape
from .util import (
    DECODER_OUTPUT_CHANNELS, Devices, autocast, clamp_z_blocking, recommend_batch_size, to_float32, _free_memory_gib,
)
from .normalization import (
    IMAGE_PREPROCESSING, VIDEO_PREPROCESSING, compute_percentile_bounds, resolve_percentiles, to_image,
)


STOP = object()

# Slices sampled to estimate whole-volume normalization statistics, so a lazy volume (dask / zarr /
# h5py) is never materialized all at once just to compute them.
NORMALIZATION_SAMPLE_SLICES = 512

# The largest number of pixels in the sample. It bounds the memory and the time of the percentile
# computation: the sample takes 512 MB as float32. Larger slices are subsampled in-plane.
NORMALIZATION_SAMPLE_PIXELS = 2 ** 27

# The number of rows that `_image_normalization_bounds` reads at once.
NORMALIZATION_SAMPLE_ROWS = 1024


def _normalization_sample_slices(n_slices: int) -> np.ndarray:
    """Get the indices of the slices that the normalization statistics are estimated from.

    The function splits the slices into intervals of equal size and takes one slice per interval.
    The position in the interval follows the golden ratio sequence, so it differs between intervals.
    A fixed step can select the same phase of a period in the slices again and again. For example, the
    planes of a 3d timeseries, (T, Z, Y, X), are flattened to T * Z slices, and a step that is a multiple
    of Z selects only the plane z = 0 of each timepoint.

    Args:
        n_slices: The number of slices in the volume.

    Returns:
        The sorted slice indices. All slices if the volume has at most NORMALIZATION_SAMPLE_SLICES.
    """
    n_samples = min(n_slices, NORMALIZATION_SAMPLE_SLICES)
    intervals = np.arange(n_samples)
    golden_ratio = (1 + 5 ** 0.5) / 2
    positions = (intervals * golden_ratio) % 1
    return np.unique(((intervals + positions) * n_slices / n_samples).astype("int64"))


def _volume_normalization_bounds(
    input_: np.ndarray, update_progress: Optional[Callable] = None,
    percentiles: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Percentile bounds from a sample of z slices spanning the whole volume.

    Every slice or tile the volume is later split into is normalized with these bounds (see
    `_compute_3d` / `_compute_tiled_3d`), so they all share one normalization instead of each
    estimating its own from a smaller, biased crop.

    Args:
        input_: The volume.
        update_progress: The callback for the progress. It gets the number of new sampled slices.
        percentiles: The (lower, upper) percentiles of the model, see `micro_sam.v2.util.model_norm_percentiles`.
            By default the 2nd and 98th percentile of the training.
    """
    percentiles = resolve_percentiles(percentiles) or ()
    slices = _normalization_sample_slices(int(input_.shape[0]))
    pixels_per_slice = int(input_.shape[1]) * int(input_.shape[2])
    in_plane_step = int(np.ceil(np.sqrt(pixels_per_slice * len(slices) / NORMALIZATION_SAMPLE_PIXELS)))
    in_plane_step = max(1, in_plane_step)
    sample = []
    for z in slices:
        # The copy releases the full slice, because a view keeps it in memory.
        sample.append(np.asarray(input_[z])[::in_plane_step, ::in_plane_step].copy())
        if update_progress is not None:
            update_progress(1)
    sample = np.stack(sample)
    if sample.ndim == 4:
        bounds = compute_percentile_bounds(sample, *percentiles, axis=(0, 1, 2))
        return tuple(bound[0] for bound in bounds)
    return compute_percentile_bounds(sample, *percentiles)


def _image_normalization_bounds(
    input_: np.ndarray, percentiles: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Get the percentile bounds of a whole image. All tiles of the image share these bounds.

    The function reads the image in blocks of rows, so it never loads a lazy image as a whole.
    It takes the bounds of a large image from a regular sample of the pixels.

    Args:
        input_: The image with shape (Y, X) or (Y, X, C).
        percentiles: The (lower, upper) percentiles of the model, see `micro_sam.v2.util.model_norm_percentiles`.
            By default the 2nd and 98th percentile of the training.

    Returns:
        The (lower, upper) bounds for `micro_sam.v2.normalization.to_image`.
    """
    percentiles = resolve_percentiles(percentiles) or ()
    n_rows, n_columns = int(input_.shape[0]), int(input_.shape[1])
    step = max(1, int(np.ceil(np.sqrt(n_rows * n_columns / NORMALIZATION_SAMPLE_PIXELS))))
    # The block is a multiple of the step, so the sampled rows have the same distance in all blocks.
    block = step * int(np.ceil(NORMALIZATION_SAMPLE_ROWS / step))
    sample = np.concatenate([
        np.asarray(input_[start:min(start + block, n_rows)])[::step, ::step].copy()
        for start in range(0, n_rows, block)
    ])
    if sample.ndim == 2:
        return compute_percentile_bounds(sample, *percentiles)
    return compute_percentile_bounds(_ensure_rgb(sample), *percentiles, axis=(0, 1))


class _PipelineAborted(Exception):
    """Raised inside workers when another pipeline worker fails."""


class _AtomicCounter:
    """Lock-guarded counter used to send completion sentinels exactly once."""

    def __init__(self, value: int) -> None:
        self.value = value
        self.lock = threading.Lock()

    def decrement(self) -> int:
        with self.lock:
            self.value -= 1
            return self.value


class _PipelineState:
    """The state that the workers of a pipeline share: the stop signal, the first error and the progress."""

    def __init__(self) -> None:
        self.stop_event = threading.Event()
        self.progress_queue = queue.Queue()
        self._error = None
        self._lock = threading.Lock()

    def record_error(self, exc: Exception) -> None:
        """Keep the first error and stop all workers."""
        with self._lock:
            if self._error is None:
                self._error = exc
        self.stop_event.set()

    def forward_progress(self, update_progress: Optional[Callable[[int], None]], block: bool) -> None:
        """Send the progress that the workers reported to the callback. Call it on the calling thread.

        Args:
            update_progress: The callback for the progress, or None.
            block: Whether to wait a short time for progress.
        """
        try:
            increments = self.progress_queue.get(timeout=0.05 if block else 0)
        except queue.Empty:
            return
        while True:
            try:
                increments += self.progress_queue.get_nowait()
            except queue.Empty:
                break
        if update_progress is not None:
            update_progress(increments)

    def raise_error(self) -> None:
        """Raise the first error of the workers, if there is one."""
        if self._error is not None:
            raise self._error


@dataclass
class _PipelineJob:
    """A work item moving from the input loader to inference and output writing."""

    spec: Any
    data: Any


def _normalize_device(device: Union[str, torch.device]) -> torch.device:
    device = torch.device(device)
    if device.type == "cuda" and device.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return _normalize_device(next(model.parameters()).device)
    except (AttributeError, StopIteration):
        return torch.device("cpu")


def _all_cuda_devices() -> List[torch.device]:
    return [torch.device("cuda", index) for index in range(torch.cuda.device_count())]


def _resolve_devices(model: torch.nn.Module, devices: Devices = None) -> List[torch.device]:
    """Resolve the inference devices, using every visible CUDA device by default.

    Only `devices=None` fans out. Anything given explicitly stays on the one device it names, so a bare
    'cuda' resolves to the current CUDA device and inference never allocates on a GPU the caller did not
    select. The GUI passes None for its 'auto' entry and lists the visible GPUs individually, so both
    intents are reachable from it.

    Automatic multi-GPU execution is enabled only when the supplied model already lives on CUDA.
    This preserves an explicitly CPU- or MPS-loaded model.

    Args:
        model: The model whose device decides the default. Only used when `devices` is None.
        devices: A single device to force one device, or a sequence to select an explicit set.
            By default all visible CUDA devices are used if the model is on CUDA.

    Returns:
        The resolved devices, in the order they will be assigned to inference workers.

    Raises:
        ValueError: If no device is given, or if the same device is given more than once.
        RuntimeError: If a CUDA device is requested but CUDA is unavailable.
    """
    if devices is None:
        device = _model_device(model)
        resolved = _all_cuda_devices() if device.type == "cuda" and torch.cuda.device_count() > 1 else [device]
    elif isinstance(devices, (str, torch.device)):
        resolved = [_normalize_device(devices)]
    else:
        resolved = [_normalize_device(device) for device in devices]

    if len(resolved) == 0:
        raise ValueError("At least one inference device is required.")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"Inference devices must be unique, got {resolved}.")
    if any(device.type == "cuda" for device in resolved) and not torch.cuda.is_available():
        raise RuntimeError("CUDA inference was requested, but PyTorch CUDA support is unavailable.")
    return resolved


def _prepare_models(
    model: torch.nn.Module, devices: Sequence[torch.device],
) -> List[Tuple[torch.nn.Module, torch.device]]:
    """Create one eval-mode model replica per device, reusing the original where possible.

    Replicas are deep-copied from a CPU copy of the model rather than from the source-device model,
    so a second full copy is never allocated on the source GPU (which could OOM during setup). This
    is safe because `_prepare_models` runs only at synchronous pipeline setup, with no concurrent use.

    Args:
        model: The model to replicate.
        devices: The devices to place the replicas on (see `_resolve_devices`).

    Returns:
        One (model, device) pair per device. The pair for the model's own device holds the original
        model, all others hold a deep copy. Release them with `_release_model_replicas`.
    """
    source_device = _model_device(model)
    replicas = {}
    other_devices = [device for device in devices if device != source_device]
    if other_devices:
        # Move the original to CPU (in place) so each deepcopy lands in host RAM, then restore it.
        model.to("cpu")
        try:
            for device in other_devices:
                replicas[device] = deepcopy(model).to(device)
        finally:
            model.to(source_device)

    models = []
    for device in devices:
        replica = model if device == source_device else replicas[device]
        if hasattr(replica, "eval"):
            replica.eval()
        models.append((replica, device))
    return models


def _release_model_replicas(
    model_devices: List[Tuple[torch.nn.Module, torch.device]], source_model: Optional[torch.nn.Module] = None,
) -> None:
    """Drop the replicas built by `_prepare_models` and free their GPU memory.

    Clearing the list releases only the per-device copies; the caller's own model stays alive
    through its other references.

    Args:
        model_devices: The (model, device) pairs returned by `_prepare_models`. Cleared in place.
        source_model: The model that `_prepare_models` replicated. If all pairs hold this model, there is no
            replica to free, so the garbage collection and the clearing of the CUDA cache are skipped. They are a
            large part of the time for a single image. By default both always run.
    """
    device_types = {device.type for _, device in model_devices}
    has_replicas = source_model is None or any(model is not source_model for model, _ in model_devices)
    model_devices.clear()
    if has_replicas:
        gc.collect()
        if "cuda" in device_types:
            torch.cuda.empty_cache()
    # MPS keeps the decoder activations cached otherwise, which pushes the following steps into swap.
    if "mps" in device_types:
        torch.mps.empty_cache()


def _is_oom_error(exc: Exception) -> bool:
    oom_type = getattr(torch.cuda, "OutOfMemoryError", ())
    return isinstance(exc, oom_type) or "out of memory" in str(exc).lower()


def _release_probe_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _release_fragmented_cuda_cache(device: torch.device) -> None:
    """Release inactive cache when it leaves the logical CUDA device with too little free VRAM."""
    if device.type != "cuda":
        return
    free_memory, total_memory = torch.cuda.mem_get_info(device)
    allocated_memory = torch.cuda.memory_allocated(device)
    inactive_memory = torch.cuda.memory_reserved(device) - allocated_memory
    if free_memory < 0.25 * total_memory and inactive_memory > 0.25 * total_memory:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


def _safe_get(input_queue: queue.Queue, stop_event: threading.Event, timeout: float = 0.2) -> Any:
    while not stop_event.is_set():
        try:
            return input_queue.get(timeout=timeout)
        except queue.Empty:
            continue
    raise _PipelineAborted()


def _safe_put(output_queue: queue.Queue, item: Any, stop_event: threading.Event, timeout: float = 0.2) -> None:
    while not stop_event.is_set():
        try:
            output_queue.put(item, timeout=timeout)
            return
        except queue.Full:
            continue
    raise _PipelineAborted()


def _predict_with_oom_backoff(
    model: torch.nn.Module,
    items: List[Any],
    device: torch.device,
    predict_fn: Callable[[torch.nn.Module, List[Any], torch.device], List[Any]],
) -> Tuple[List[Any], int]:
    """Retry an OOMing batch in halves and return the largest size proven safe."""
    try:
        return predict_fn(model, items, device), len(items)
    except Exception as exc:
        if not _is_oom_error(exc):
            raise

    _release_probe_memory(device)
    if len(items) == 1:
        return predict_fn(model, items, device), 1
    split = len(items) // 2
    warnings.warn(
        f"Batch size {len(items)} ran out of memory on {device}; retrying with smaller batches.",
        RuntimeWarning,
        stacklevel=2,
    )
    left, left_size = _predict_with_oom_backoff(model, items[:split], device, predict_fn)
    right, right_size = _predict_with_oom_backoff(model, items[split:], device, predict_fn)
    return left + right, min(left_size, right_size)


def _run_batched_pipeline(
    jobs: Iterable[Any],
    model_devices: Sequence[Tuple[torch.nn.Module, torch.device]],
    batch_sizes: Sequence[int],
    load_fn: Callable[[Any], Any],
    predict_fn: Callable[[torch.nn.Module, List[Any], torch.device], List[Any]],
    write_fn: Callable[[Any, Any], None],
    num_prefetch_workers: int = 4,
    num_write_workers: int = 2,
    update_progress: Optional[Callable[[int], None]] = None,
    progress_increment: Optional[Callable[[Any], int]] = None,
) -> None:
    """Run load/preprocess, batched inference, and writing as a bounded threaded pipeline.

    Loading runs on `num_prefetch_workers` threads, inference on one thread per device, and writing
    on `num_write_workers` threads, so input I/O and output I/O overlap with the model forward pass.
    The queues between the stages are bounded, so a slow stage throttles the others instead of
    growing memory. Jobs are written in completion order, not in input order. If any worker raises,
    the whole pipeline is stopped and the first error is re-raised on the calling thread.

    Args:
        jobs: The job specifications, e.g. tile ids or slice indices. Passed to `load_fn` and, with
            the prediction, to `write_fn`.
        model_devices: The (model, device) pairs to run inference on (see `_prepare_models`).
        batch_sizes: One batch size per entry in `model_devices` (see `_prepare_encoder_pipeline`).
        load_fn: Called as `load_fn(job)` to read and preprocess one job.
        predict_fn: Called as `predict_fn(model, items, device)` with the loaded data of one batch.
            It must return one output per input. Batches that run out of memory are automatically
            retried in halves, and the device's batch size is reduced accordingly.
        write_fn: Called as `write_fn(job, prediction)` to store one result. It must be safe to call
            from multiple threads if `num_write_workers` is larger than one.
        num_prefetch_workers: The number of threads used to read and preprocess jobs.
        num_write_workers: The number of threads used to write results. Multiple writers speed up
            compressed / chunked outputs; keep it at one for outputs that are not thread-safe.
        update_progress: Optional callback advancing external progress by the given number of steps.
            It is called on the calling thread, so it is safe to use for Qt / napari progress bars.
        progress_increment: Optional callback returning the number of steps a job contributes.
            By default every job counts as one step.

    Raises:
        ValueError: If the batch sizes do not match the devices, or are not positive.
    """
    jobs = list(jobs)
    if len(jobs) == 0:
        return
    if len(model_devices) != len(batch_sizes):
        raise ValueError("Expected one batch size for every model/device pair.")
    if any(int(batch_size) < 1 for batch_size in batch_sizes):
        raise ValueError(f"Batch sizes must be positive, got {batch_sizes}.")

    num_prefetch_workers = max(1, min(int(num_prefetch_workers), len(jobs)))
    num_write_workers = max(1, min(int(num_write_workers), len(jobs)))
    batch_sizes = [int(batch_size) for batch_size in batch_sizes]

    job_queue = queue.Queue()
    for job in jobs:
        job_queue.put(job)
    for _ in range(num_prefetch_workers):
        job_queue.put(STOP)

    input_queue = queue.Queue(maxsize=max(2 * sum(batch_sizes), 2))
    # Sized to hold a full batch from every device: a consumer that cannot hand off all of its
    # predictions blocks mid-batch and idles the GPU until the writers catch up.
    output_queue = queue.Queue(maxsize=max(2 * sum(batch_sizes), 2 * num_write_workers, 2))
    state = _PipelineState()
    stop_event, record_error = state.stop_event, state.record_error
    remaining_producers = _AtomicCounter(num_prefetch_workers)
    remaining_consumers = _AtomicCounter(len(model_devices))

    def producer():
        try:
            while True:
                spec = job_queue.get()
                if spec is STOP or stop_event.is_set():
                    break
                _safe_put(input_queue, _PipelineJob(spec, load_fn(spec)), stop_event)
        except _PipelineAborted:
            pass
        except Exception as exc:  # noqa
            record_error(exc)
        finally:
            # A timed put: a consumer that fails while the queue is full leaves nobody to drain it,
            # and a blocking put would then hang this thread (and the join in the outer cleanup).
            if remaining_producers.decrement() == 0:
                with contextlib.suppress(_PipelineAborted):
                    for _ in model_devices:
                        _safe_put(input_queue, STOP, stop_event)

    def consumer(worker_id):
        model, device = model_devices[worker_id]
        batch_size = batch_sizes[worker_id]
        try:
            while True:
                batch = []
                got_stop = False
                while len(batch) < batch_size:
                    item = _safe_get(input_queue, stop_event)
                    if item is STOP:
                        got_stop = True
                        break
                    batch.append(item)

                if batch:
                    with torch.inference_mode():
                        predictions, safe_batch_size = _predict_with_oom_backoff(
                            model, [item.data for item in batch], device, predict_fn,
                        )
                    batch_size = min(batch_size, safe_batch_size)
                    if len(predictions) != len(batch):
                        raise RuntimeError(
                            f"The batch predictor returned {len(predictions)} outputs for {len(batch)} inputs."
                        )
                    for item, prediction in zip(batch, predictions):
                        item.data = prediction
                        _safe_put(output_queue, item, stop_event)

                if got_stop:
                    break
        except _PipelineAborted:
            pass
        except Exception as exc:  # noqa
            record_error(exc)
        finally:
            # Timed as well, for the same reason: the writers can already have failed and stopped.
            if remaining_consumers.decrement() == 0:
                with contextlib.suppress(_PipelineAborted):
                    for _ in range(num_write_workers):
                        _safe_put(output_queue, STOP, stop_event)

    def writer():
        try:
            while True:
                item = _safe_get(output_queue, stop_event)
                if item is STOP:
                    break
                write_fn(item.spec, item.data)
                if update_progress is not None:
                    increment = 1 if progress_increment is None else int(progress_increment(item.spec))
                    state.progress_queue.put(increment)
        except _PipelineAborted:
            pass
        except Exception as exc:  # noqa
            record_error(exc)

    writer_threads = [
        threading.Thread(target=writer, name=f"sam2-writer-{worker_id}")
        for worker_id in range(num_write_workers)
    ]
    consumer_threads = [
        threading.Thread(target=consumer, args=(worker_id,), name=f"sam2-consumer-{worker_id}")
        for worker_id in range(len(model_devices))
    ]
    producer_threads = [
        threading.Thread(target=producer, name=f"sam2-producer-{worker_id}")
        for worker_id in range(num_prefetch_workers)
    ]
    threads = [*writer_threads, *consumer_threads, *producer_threads]

    try:
        for thread in threads:
            thread.start()
        if update_progress is None:
            for thread in threads:
                thread.join()
        else:
            # The writer performs I/O off-thread, but UI progress callbacks must run on the calling
            # thread. Poll completed writes here instead of queuing Qt signals behind this wait.
            while any(thread.is_alive() for thread in threads):
                state.forward_progress(update_progress, block=True)
            for thread in threads:
                thread.join()
            state.forward_progress(update_progress, block=False)
    finally:
        stop_event.set()
        for thread in threads:
            thread.join()

    state.raise_error()


@contextlib.contextmanager
def _capture_encoder_output(model: torch.nn.Module):
    """Record the input and the feature levels of the image encoder of a SAM2 model.

    `SAM2Base.forward_image` replaces the levels at stride 4 and 8 by their projections after the encoder call.
    The hook copies the list of levels before that, so each recorded level has 256 channels.

    Args:
        model: The SAM2 model.

    Yields:
        A dictionary. After an encoder call it holds the 'image' tensor that the encoder received
        and the 'levels' at stride 4, 8 and 16.
    """
    captured = {}

    def record(module, inputs, output):
        captured["image"] = inputs[0]
        captured["levels"] = list(output["backbone_fpn"])

    handle = model.image_encoder.register_forward_hook(record)
    try:
        yield captured
    finally:
        handle.remove()


# The device memory of the decoder, measured on an A100 in bf16 for slices that fill the encoder input of
# 1024 x 1024 pixels. The decoder is the same for each backbone. A slice with a shorter side needs less,
# for example 0.41 GiB for 640 x 1024 pixels.
# The estimate from these constants also holds for the CPU in fp32: the peak memory of the process for one
# decoder call with 4, 8 and 14 slices is 4.9, 7.6 and 11.6 GiB (estimate with ENCODER_GIB: 4.8, 7.5 and 11.7).
# One slice in a decoder call, with the copy of its encoder features and of its image for this call.
DECODER_GIB_PER_SLICE = 0.63
# The encoder features and the image of one slice in the window.
WINDOW_GIB_PER_SLICE = 0.06
# The memory that the decoder leaves free for one encoder batch, when the function selects the Z block.
ENCODER_GIB = 2.0
# The Z block and the Z halo for a device with too little free memory for the default Z block.
SMALL_Z_BLOCK = 4
SMALL_Z_HALO = 2
# The largest number of images in one decoder call for 2D data.
MAX_DECODER_IMAGES = 4


def _decoder_reservation_gib(n_slices: int) -> float:
    """Estimate the device memory in GiB that one decoder call for `n_slices` slices needs."""
    return n_slices * (DECODER_GIB_PER_SLICE + WINDOW_GIB_PER_SLICE)


def resolve_z_blocking(
    model: torch.nn.Module,
    n_slices: int,
    z_block: Optional[int] = None,
    z_halo: Optional[int] = None,
    devices: Devices = None,
) -> Tuple[int, int]:
    """Get the Z block and the Z halo that the segmentation decoder uses for a volume.

    The decoder processes a volume in blocks of `z_block` slices. Each block gets `z_halo` context slices
    on each side. The defaults are `DECODER_Z_BLOCK` and `DECODER_Z_HALO`, the values of the decoder training.
    If `z_block` is None and a device has too little free memory for the default, the function
    selects a smaller Z block. A given `z_halo` is kept. The free memory is the free VRAM of a CUDA device
    and the available system memory for the CPU and for MPS.

    Args:
        model: The SAM2 model. It selects the devices if `devices` is None.
        n_slices: The number of slices of the volume.
        z_block: The number of slices per block.
        z_halo: The number of context slices on each side of a block.
        devices: The device or devices for the inference, see `_resolve_devices`.

    Returns:
        The Z block, at most `n_slices`.
        The Z halo. It is 0 if one block holds the full volume.

    Raises:
        ValueError: If `z_block` is not positive or `z_halo` is negative.
    """
    select_block, small_halo = z_block is None, SMALL_Z_HALO if z_halo is None else z_halo
    z_block, z_halo = clamp_z_blocking(n_slices, z_block, z_halo)
    if not select_block or n_slices <= SMALL_Z_BLOCK:
        return z_block, z_halo

    for device in _resolve_devices(model, devices):
        required = _decoder_reservation_gib(z_block + 2 * z_halo) + ENCODER_GIB
        free = _free_memory_gib(device)
        if free is not None and free < required:
            warnings.warn(
                f"The free memory of the device '{device}' ({free:.1f} GiB) is below the estimate of "
                f"{required:.1f} GiB for a Z block of {z_block} slices. "
                f"The decoder uses a Z block of {SMALL_Z_BLOCK} slices and a Z halo of {small_halo} slices.",
                RuntimeWarning,
                stacklevel=2,
            )
            return clamp_z_blocking(n_slices, SMALL_Z_BLOCK, small_halo)
    return z_block, z_halo


def _blocks_share_chunks(container, block_shape: Sequence[Optional[int]]) -> bool:
    """Check whether two blocks can lie in the same chunk of a container.

    Args:
        container: The container. A numpy array has no chunks.
        block_shape: The shape of the blocks for the last axes of the container. None is a block over the full axis.
    """
    # The shard is the unit that a writer replaces in a sharded zarr array.
    chunks = getattr(container, "shards", None) or getattr(container, "chunks", None)
    if chunks is None:
        return False
    n_axes = len(block_shape)
    return any(
        block is not None and block < size and block % chunk != 0
        for block, size, chunk in zip(block_shape, container.shape[-n_axes:], chunks[-n_axes:])
    )


class _PredictionTarget:
    """The segmentation decoder and the container for its prediction in one encoder pass.

    Args:
        decoder: The segmentation decoder, see `micro_sam.v2.models.segmentation_decoder.SegmentationDecoder`.
        prediction: The container for the prediction with shape (5, [Z,] Y, X).
            It is a numpy array, a zarr array or a z5py dataset.
            With `slice_wise`, a mapping from the slice index to the container (5, Y, X) of this slice.
        image_size: The input size of the image encoder.
        z_block: The number of slices that the decoder processes together for a volume.
        z_halo: The number of context slices on each side of a Z block.
        slice_wise: Whether the decoder processes each slice of a volume on its own, without Z context.
            Only the slices in `prediction` are decoded.
        mask: An optional boolean foreground mask with the spatial shape of the prediction.
            The foreground of the prediction is zero outside of the mask.
    """

    def __init__(
        self,
        decoder: torch.nn.Module,
        prediction,
        image_size: int,
        z_block: Optional[int] = None,
        z_halo: Optional[int] = None,
        slice_wise: bool = False,
        mask: Optional[np.ndarray] = None,
    ) -> None:
        if slice_wise and (z_block is not None or z_halo is not None):
            raise ValueError("The slice-wise prediction has no Z block and no Z halo.")
        self.decoder = decoder
        self.prediction = prediction
        self.image_size = int(image_size)
        self.z_block = z_block
        self.z_halo = z_halo
        self.slice_wise = slice_wise
        self.mask = mask
        self._decoders = {}

    def write(self, index: Tuple[slice, ...], values: np.ndarray, z: Optional[int] = None) -> None:
        """Write a prediction (5, ...) to the spatial `index` of the prediction, or of slice `z` if it is slice-wise.

        The function sets the foreground in `values` to zero outside of the mask.
        """
        container = self.prediction if z is None else self.prediction[z]
        if self.mask is not None:
            mask = self.mask if z is None else self.mask[z]
            values[0][~mask[tuple(index)]] = 0
        container[(slice(None),) + tuple(index)] = values

    @contextlib.contextmanager
    def on_devices(self, devices: Sequence[torch.device]):
        """Provide one decoder per device for the duration of the block."""
        model_devices = _prepare_models(self.decoder, list(devices))
        self._decoders = {device: decoder for decoder, device in model_devices}
        try:
            yield
        finally:
            self._decoders = {}
            _release_model_replicas(model_devices, source_model=self.decoder)

    def limit_write_workers(self, num_write_workers: int, tile_shape: Optional[Sequence[int]] = None) -> int:
        """Use a single writer if parallel writers could overwrite each other in a chunk of the prediction.

        Args:
            num_write_workers: The requested number of threads that write results.
            tile_shape: The in-plane tile shape, or None without tiling.

        Returns:
            The number of threads that can write to the prediction without data loss.
        """
        if num_write_workers <= 1:
            return num_write_workers
        block_shape = (self.z_block, *((None, None) if tile_shape is None else tile_shape))
        for container in (self.prediction.values() if self.slice_wise else [self.prediction]):
            spatial_block = block_shape[-(len(container.shape) - 1):]
            if _blocks_share_chunks(container, spatial_block):
                warnings.warn(
                    f"The blocks {spatial_block} of the prediction are not aligned with the chunks of the output. "
                    "A single thread writes the results, because parallel writers would lose data.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return 1
        return num_write_workers

    @torch.no_grad()
    def decode(
        self,
        device: torch.device,
        levels: Sequence[torch.Tensor],
        image: torch.Tensor,
        original_size: Tuple[int, int],
        n_z: Optional[int] = None,
    ) -> np.ndarray:
        """Decode the encoder features of images or of Z blocks.

        Args:
            device: The device of the features.
            levels: The encoder features at stride 4, 8 and 16, each with shape (N, 256, h, w).
            image: The image tensor that the encoder received, with shape (N, 3, H, W).
                The function sets its padded region to zero in place.
            original_size: The shape (Y, X) of the images before the resize.
            n_z: The number of slices per Z block. None decodes N images.

        Returns:
            The prediction in float32, with shape (N, 5, Y, X) for images or (N / n_z, 5, n_z, Y, X) for Z blocks.
        """
        original_size = tuple(int(size) for size in original_size)
        input_size = get_preprocess_shape(*original_size, self.image_size)
        # The embeddings pad the image before the normalization, so the padding is not zero after it.
        # The decoder gets zero padding, as in its training (`micro_sam.v2.models.hiera_u.HieraUSAM2.encode`).
        image[..., input_size[0]:, :] = 0
        image[..., input_size[1]:] = 0
        original_shape = original_size if n_z is None else (n_z, *original_size)
        with autocast(device):
            prediction = self._decoders[device].decode(
                levels, image, 1 if n_z is None else n_z, input_size, original_shape,
            )
        # The move comes before the cast. A float32 copy on the device cancels what half precision saves.
        prediction = prediction.detach().cpu().float().numpy()
        _release_fragmented_cuda_cache(device)
        return prediction

    def decode_z_block(
        self,
        device: torch.device,
        levels: Sequence[torch.Tensor],
        image: torch.Tensor,
        original_size: Tuple[int, int],
        begin: int,
        end: int,
        max_slices: int,
    ) -> Tuple[np.ndarray, int]:
        """Decode one Z block, in smaller blocks if the device runs out of memory.

        Args:
            device: The device of the features.
            levels: The encoder features of the block with its context slices, see `decode`.
            image: The image tensor of the block with its context slices, see `decode`.
            original_size: The shape (Y, X) of the images before the resize.
            begin: The first slice of the block in `levels` and `image`.
            end: The end of the block in `levels` and `image`.
            max_slices: The largest number of slices to decode together, without the context.

        Returns:
            The prediction in float32, with shape (5, end - begin, Y, X).
            The largest number of slices that fits in the memory.
        """
        if end - begin <= max_slices:
            # A block that holds the full volume has no halo, but its parts need context.
            halo = self.z_halo or SMALL_Z_HALO
            context = slice(max(0, begin - halo), min(image.shape[0], end + halo))
            try:
                prediction = self.decode(
                    device, [level[context] for level in levels], image[context], original_size,
                    n_z=context.stop - context.start,
                )[0]
                return prediction[:, begin - context.start:end - context.start], max_slices
            except Exception as exc:
                if end - begin == 1 or not _is_oom_error(exc):
                    raise
            # The retry is outside of the handler, because the exception keeps the failed tensors alive.
            _release_probe_memory(device)
            max_slices = math.ceil((end - begin) / 2)
            warnings.warn(
                f"The decoder ran out of memory on {device} for {end - begin} slices; "
                f"retrying with {max_slices} slices.",
                RuntimeWarning,
                stacklevel=2,
            )

        predictions = []
        while begin < end:
            stop = min(begin + max_slices, end)
            prediction, max_slices = self.decode_z_block(
                device, levels, image, original_size, begin, stop, max_slices,
            )
            predictions.append(prediction)
            begin = stop
        return np.concatenate(predictions, axis=1), max_slices

    def decode_images(self, device: torch.device, results: List[Dict]) -> None:
        """Decode the images of one encoder batch and add the 'prediction' to each result.

        Args:
            device: The device of the encoder batch.
            results: One dictionary per image, from `_encode_for_decoder`. The function removes the encoder
                output ('levels' and 'image') from each of them.
        """
        groups = collections.defaultdict(list)
        for index, result in enumerate(results):
            groups[tuple(int(size) for size in result["decoder_size"])].append(index)
        # One decoder call needs one output size, so images of different sizes are decoded in groups.
        for decoder_size, indices in groups.items():
            for start in range(0, len(indices), MAX_DECODER_IMAGES):
                index = indices[start:start + MAX_DECODER_IMAGES]
                levels = [torch.stack([results[i]["levels"][level] for i in index]) for level in range(3)]
                image = torch.stack([results[i]["image"] for i in index])
                prediction = self.decode(device, levels, image, decoder_size)
                for position, value in zip(index, prediction):
                    results[position]["prediction"] = value
        for result in results:
            del result["levels"], result["image"]

    def slices(self, n_slices: int, with_embeddings: bool) -> List[int]:
        """Get the slices of a volume that the slice-wise pass encodes and decodes.

        Raises:
            ValueError: If the pass also computes the embeddings, but the prediction does not hold each slice.
        """
        slices = sorted(int(z) for z in self.prediction)
        if with_embeddings and slices != list(range(n_slices)):
            raise ValueError(
                "The slice-wise prediction must hold each slice of the volume if the same pass computes the embeddings."
            )
        return slices

    def predict_slices(self, model: torch.nn.Module, items: List[Dict], device: torch.device, with_features: bool):
        """Encode a batch of slices and decode each slice on its own."""
        results = _encode_for_decoder(_forward_video_batch, model, items, device, with_features)
        self.decode_images(device, results)
        return results


def tile_with_halo(tiling, halo: Sequence[int], tile_id: int) -> Tuple[slice, ...]:
    """Get the slices of a tile or a block with its halo in the image, clipped to the image.

    Args:
        tiling: The tiling of the image, or the blocking of the volume.
        halo: The overlap of the tiles, with one entry per axis of the tiling.
        tile_id: The id of the tile.
    """
    outer = tiling.get_block_with_halo(tile_id, list(halo)).outer_block
    return tuple(slice(int(begin), int(end)) for begin, end in zip(outer.begin, outer.end))


def padded_tile(
    tiling, tile_shape: Sequence[int], halo: Sequence[int], tile_id: int,
) -> Tuple[Tuple[slice, ...], Tuple[Tuple[int, int], ...], Tuple[slice, ...], Tuple[slice, ...]]:
    """Get the geometry of a tile that the image encoder gets in its full size.

    The image encoder resizes its input to a fixed size. A tile that is clipped at the image border is smaller
    than the other tiles, so it would be magnified more, and the models depend on the magnification.
    The encoder therefore gets each tile with its halo in the full size `tile_shape + 2 * halo`: the part
    outside of the image is padded by reflection, see `pad_tile`. The image embeddings and the prediction of
    the segmentation decoder both come from this padded tile.

    Args:
        tiling: The tiling of the image.
        tile_shape: The in-plane tile shape.
        halo: The in-plane overlap of the tiles.
        tile_id: The id of the tile.

    Returns:
        The tile with its halo in the image, clipped to the image.
        The padding (before, after) per axis that brings this clipped tile to the full size.
        The inner block of the tile in the image.
        The inner block of the tile in the coordinates of the padded tile.
    """
    outer = tile_with_halo(tiling, halo, tile_id)
    block = tiling.get_block(tile_id)
    inner = tuple(slice(int(begin), int(end)) for begin, end in zip(block.begin, block.end))
    padding = tuple(
        (clipped.start - (tile.start - int(overlap)), tile.start + int(size) + int(overlap) - clipped.stop)
        for clipped, tile, size, overlap in zip(outer, inner, tile_shape, halo)
    )
    local = tuple(slice(int(overlap), int(overlap) + tile.stop - tile.start) for tile, overlap in zip(inner, halo))
    return outer, padding, inner, local


def pad_tile(tile: np.ndarray, padding: Sequence[Tuple[int, int]]) -> np.ndarray:
    """Pad a tile (Y, X) or (Y, X, C) by reflection to its full size, see `padded_tile`."""
    if not any(before or after for before, after in padding):
        return tile
    return np.pad(tile, tuple(padding) + ((0, 0),) * (tile.ndim - 2), mode="reflect")


def _tile_item(tile: np.ndarray, padding: Sequence[Tuple[int, int]], prepare: Callable) -> Dict:
    """Build the pipeline item of a tile.

    Args:
        tile: The tile with its halo, clipped to the image, with shape (Y, X) or (Y, X, C).
        padding: The padding of the tile, see `padded_tile`.
        prepare: The function that maps the padded tile to the input tensor of the image encoder.

    Returns:
        The item with the 'tensor', the 'original_size' of the tile inside of the image and the 'decoder_size'
        of the padded tile.
    """
    padded = pad_tile(tile, padding)
    return {
        "tensor": prepare(padded),
        "original_size": tuple(int(size) for size in tile.shape[:2]),
        "decoder_size": tuple(int(size) for size in padded.shape[:2]),
    }


def _encode_for_decoder(
    forward: Callable, model: torch.nn.Module, items: List[Dict], device: torch.device, with_features: bool,
) -> List[Dict]:
    """Run the image encoder for a batch and keep the encoder output that the decoder needs.

    Args:
        forward: `_forward_image_batch` (with the feature sizes bound) or `_forward_video_batch`.
        model: The SAM2 model.
        items: The items of the batch. Each holds the 'tensor' and the 'original_size'. The item of a tile also
            holds the 'decoder_size', the size of the padded tile, see `_tile_item`.
        device: The device of the model.
        with_features: Whether the results hold the image embeddings.

    Returns:
        One dictionary per item: the result of `forward`, the encoder output for the decoder ('levels' and 'image',
        on the device) and the 'decoder_size' of the encoder input before the resize.
    """
    with _capture_encoder_output(model) as captured:
        results = forward(model, items, device, with_features=with_features)
    for index, (item, result) in enumerate(zip(items, results)):
        result["levels"] = [level[index] for level in captured["levels"]]
        result["image"] = captured["image"][index]
        result["decoder_size"] = tuple(int(size) for size in item.get("decoder_size", item["original_size"]))
    return results


@dataclass
class _Stream:
    """A contiguous range of Z blocks, for the full plane or for one tile.

    The stream writes the slices in [begin, end). It encodes the slices in [context_begin, context_end).
    """

    tile_id: int
    begin: int
    end: int
    context_begin: int
    context_end: int


def _z_streams(
    n_slices: int,
    z_block: int,
    z_halo: int,
    tile_ids: Sequence[int],
    n_devices: int,
    in_mask: Optional[Callable[[int, int, int], bool]] = None,
) -> List[_Stream]:
    """Split a volume into streams, so that each device has at least one stream if possible.

    Each tile has the same Z ranges. A range starts at a multiple of the Z block,
    so the Z blocks do not depend on the number of devices.
    With `in_mask`, a stream holds only the Z blocks for which `in_mask(tile_id, context_begin, context_end)`
    is True, so that the encoder and the decoder do not run for the other Z blocks.
    """
    n_blocks = math.ceil(n_slices / z_block)
    n_ranges = max(1, min(math.ceil(n_devices / max(len(tile_ids), 1)), n_blocks))
    bounds = [(index * n_blocks) // n_ranges * z_block for index in range(n_ranges + 1)]

    def stream(tile_id, begin, end):
        return _Stream(tile_id, begin, end, max(0, begin - z_halo), min(n_slices, end + z_halo))

    streams = []
    for begin, end in zip(bounds[:-1], bounds[1:]):
        end = min(end, n_slices)
        for tile_id in tile_ids:
            if in_mask is None:
                streams.append(stream(tile_id, begin, end))
                continue
            # Merge the consecutive Z blocks in the mask into one stream.
            run_begin = None
            for block_begin in range(begin, end, z_block):
                block_end = min(block_begin + z_block, end)
                if in_mask(tile_id, max(0, block_begin - z_halo), min(n_slices, block_end + z_halo)):
                    run_begin = block_begin if run_begin is None else run_begin
                    continue
                if run_begin is not None:
                    streams.append(stream(tile_id, run_begin, block_begin))
                    run_begin = None
            if run_begin is not None:
                streams.append(stream(tile_id, run_begin, end))
    return streams


def _run_stream_pipeline(
    streams: Sequence[_Stream],
    n_slices: int,
    target: _PredictionTarget,
    model_devices: Sequence[Tuple[torch.nn.Module, torch.device]],
    batch_sizes: Sequence[int],
    load_fn: Callable[[_Stream, int], Any],
    encode_fn: Callable[[torch.nn.Module, List[Any], torch.device], List[Dict]],
    write_embedding_fn: Optional[Callable[[_Stream, int, Dict], None]],
    write_prediction_fn: Callable[[_Stream, int, int, np.ndarray], None],
    num_prefetch_workers: int = 4,
    num_write_workers: int = 2,
    update_progress: Optional[Callable[[int], None]] = None,
) -> None:
    """Encode the slices of each stream in Z order and decode its Z blocks from a rolling window.

    One thread per device processes one stream at a time. It encodes the slices in batches and keeps the encoder
    features of the current window on the device. It decodes a Z block when all slices of the block and of its
    halo are in the window. Then it removes the slices that the next block does not need.
    So each slice of a stream is encoded once. A Z block that runs out of memory is decoded in smaller blocks.

    Loading runs on `num_prefetch_workers` threads and writing on `num_write_workers` threads.
    If a worker raises, all workers stop and the first error is raised on the calling thread.

    Args:
        streams: The streams, see `_z_streams`.
        n_slices: The number of slices of the volume.
        target: The prediction target. Its decoders must be on the devices, see `_PredictionTarget.on_devices`.
        model_devices: The (model, device) pairs for the encoder, see `_prepare_models`.
        batch_sizes: The encoder batch size for each entry in `model_devices`.
        load_fn: Called as `load_fn(stream, z)` to read and preprocess one slice.
        encode_fn: Called as `encode_fn(model, items, device)` with the loaded slices of one batch.
            It returns one dictionary per slice with the 'levels' and the 'image' on the device and the
            'decoder_size', see `_encode_for_decoder`. A batch that runs out of memory is encoded again in halves.
        write_embedding_fn: Called as `write_embedding_fn(stream, z, result)` to store the embeddings of a slice.
            The result is the dictionary from `encode_fn` without 'levels', 'image' and 'decoder_size'.
            None stores no embeddings.
        write_prediction_fn: Called as `write_prediction_fn(stream, z_begin, z_end, prediction)` to store
            the prediction with shape (5, z_end - z_begin, Y, X).
        num_prefetch_workers: The number of threads that read and preprocess slices.
        num_write_workers: The number of threads that write results.
        update_progress: Optional callback to advance external progress by a number of predicted slices.
            It is called on the calling thread, so it is safe for Qt and napari progress bars.
    """
    if len(streams) == 0:
        return

    z_block, z_halo = target.z_block, target.z_halo
    num_write_workers = max(1, int(num_write_workers))
    stream_queue = queue.Queue()
    for stream in streams:
        stream_queue.put(stream)

    state = _PipelineState()
    stop_event, record_error = state.stop_event, state.record_error
    # The limit for the results that wait for a writer, so that a slow output slows the devices down
    # and the memory does not grow.
    write_slots = threading.Semaphore(max(2 * sum(batch_sizes), 2 * num_write_workers))
    prefetch_pool = ThreadPoolExecutor(max(1, int(num_prefetch_workers)), thread_name_prefix="sam2-producer")
    write_pool = ThreadPoolExecutor(num_write_workers, thread_name_prefix="sam2-writer")

    def emit(write_fn, *args, steps=0):
        while not write_slots.acquire(timeout=0.2):
            if stop_event.is_set():
                raise _PipelineAborted()

        def write():
            try:
                if not stop_event.is_set():
                    write_fn(*args)
                    if steps:
                        state.progress_queue.put(steps)
            except Exception as exc:  # noqa
                record_error(exc)
            finally:
                write_slots.release()

        write_pool.submit(write)

    def load_batches(stream, batch_size):
        pending = collections.deque()
        z_values = iter(range(stream.context_begin, stream.context_end))

        def prefetch():
            while len(pending) < 2 * batch_size[0]:
                z = next(z_values, None)
                if z is None:
                    return
                pending.append((z, prefetch_pool.submit(load_fn, stream, z)))

        prefetch()
        while pending:
            if stop_event.is_set():
                raise _PipelineAborted()
            batch = [pending.popleft() for _ in range(min(batch_size[0], len(pending)))]
            prefetch()
            yield [z for z, _ in batch], [future.result() for _, future in batch]

    def process(model, device, stream, batch_size, max_slices):
        window = {}
        block_begin = stream.begin
        for z_values, items in load_batches(stream, batch_size):
            results, safe_batch_size = _predict_with_oom_backoff(model, items, device, encode_fn)
            batch_size[0] = min(batch_size[0], safe_batch_size)
            for z, result in zip(z_values, results):
                window[z] = (result.pop("levels"), result.pop("image"))
                original_size = result.pop("decoder_size")
                if write_embedding_fn is not None and stream.begin <= z < stream.end:
                    emit(write_embedding_fn, stream, z, result)

            while block_begin < stream.end:
                block_end = min(block_begin + z_block, stream.end)
                context_begin, context_end = max(0, block_begin - z_halo), min(n_slices, block_end + z_halo)
                if context_end - 1 not in window:
                    break
                context = [window[z] for z in range(context_begin, context_end)]
                levels = [torch.stack([entry[0][level] for entry in context]) for level in range(len(context[0][0]))]
                image = torch.stack([entry[1] for entry in context])
                del context
                # The stacked tensors are copies. The window keeps only the slices that the next block needs,
                # so that the decoder call has their memory.
                for z in [z for z in window if z < block_end - z_halo]:
                    del window[z]
                prediction, max_slices[0] = target.decode_z_block(
                    device, levels, image, original_size, block_begin - context_begin, block_end - context_begin,
                    max_slices[0],
                )
                del levels, image

                emit(
                    write_prediction_fn, stream, block_begin, block_end, prediction, steps=block_end - block_begin,
                )
                block_begin = block_end

    def consumer(worker_id):
        model, device = model_devices[worker_id]
        # Lists, so that a reduction after running out of memory holds for the next batches, blocks and streams.
        batch_size, max_slices = [int(batch_sizes[worker_id])], [z_block]
        try:
            while not stop_event.is_set():
                try:
                    stream = stream_queue.get_nowait()
                except queue.Empty:
                    break
                with torch.inference_mode():
                    process(model, device, stream, batch_size, max_slices)
        except _PipelineAborted:
            pass
        except Exception as exc:  # noqa
            record_error(exc)

    threads = [
        threading.Thread(target=consumer, args=(worker_id,), name=f"sam2-consumer-{worker_id}")
        for worker_id in range(len(model_devices))
    ]
    try:
        for thread in threads:
            thread.start()
        # Progress callbacks for a user interface must run on the calling thread.
        while any(thread.is_alive() for thread in threads):
            state.forward_progress(update_progress, block=True)
        write_pool.shutdown(wait=True)
        state.forward_progress(update_progress, block=False)
    finally:
        stop_event.set()
        for thread in threads:
            thread.join()
        prefetch_pool.shutdown(wait=True, cancel_futures=True)
        write_pool.shutdown(wait=True, cancel_futures=True)

    state.raise_error()


def _clear_group(group) -> None:
    for key in list(group.keys()):
        del group[key]


def _embedding_cache_is_complete(root, save_path: Optional[Union[str, os.PathLike]], tiled: bool) -> bool:
    """Check if the store at `save_path` holds the complete embeddings, so that they are loaded and not computed.

    Args:
        root: The zarr container of the embeddings, or None.
        save_path: The path of the container, or None for a container in memory.
        tiled: Whether the embeddings are tiled.
    """
    if root is None or save_path is None:
        return False
    if not tiled:
        return "original_size" in root.attrs
    if "features" not in root:
        return False
    features = root["features"]
    return "shape" in features.attrs and bool(features.attrs.get("complete", "input_size" in root.attrs))


# The largest encoder batch. In half precision on CUDA, the image encoder fails with
# 'CUDA error: invalid configuration argument' for 64 or more images of 1024 x 1024 pixels.
MAX_ENCODER_BATCH = 32


def _prepare_encoder_pipeline(
    predictor, n_jobs: int, batch_size: Optional[int], devices: Devices, reserved_gib: float = 0.0,
) -> Tuple[torch.nn.Module, List[Tuple[torch.nn.Module, torch.device]], List[int]]:
    # Validated before the replicas are created, so an invalid argument never allocates on a GPU.
    if batch_size is not None and int(batch_size) < 1:
        raise ValueError(f"batch_size must be positive or None, got {batch_size}.")

    model = getattr(predictor, "model", predictor)
    resolved_devices = _resolve_devices(model, devices)
    model_devices = _prepare_models(model, resolved_devices)
    try:
        if batch_size is None:
            # Read after the replicas are placed, so their weights already count against the free VRAM.
            model_type = getattr(model, "model_type", None) or getattr(predictor, "model_type", "")
            # Cap by the share of the work a device receives, not by the total: a consumer fills its
            # batch before it runs, so a batch as large as all jobs would keep the other devices idle.
            jobs_per_device = (max(int(n_jobs), 0) + len(model_devices) - 1) // len(model_devices)
            # The decoder runs in the same pass as the encoder, so the encoder leaves its memory free.
            reservation = {"reserved_gib": reserved_gib} if reserved_gib else {}
            batch_sizes = [
                recommend_batch_size(model_type, device, n_jobs=jobs_per_device, **reservation)
                for _, device in model_devices
            ]
        else:
            batch_sizes = [int(batch_size)] * len(model_devices)
        batch_sizes = [min(size, MAX_ENCODER_BATCH) for size in batch_sizes]
    except Exception:
        _release_model_replicas(model_devices)
        raise
    return model, model_devices, batch_sizes


def _forward_image_batch(
    model: torch.nn.Module, items: List[Dict], device: torch.device, feature_sizes: Sequence,
    with_features: bool = True,
) -> List[Dict]:
    batch = torch.stack([item["tensor"] for item in items]).to(device, non_blocking=True)
    # The embedding cache is fp32 and numpy has no bfloat16.
    with autocast(device):
        backbone_out = to_float32(model.forward_image(batch))
    if not with_features:
        return [{"original_size": item["original_size"]} for item in items]

    _, vision_feats, _, _ = model._prepare_backbone_features(backbone_out)
    if model.directly_add_no_mem_embed:
        vision_feats[-1] = vision_feats[-1] + model.no_mem_embed

    batch_size = len(items)
    features = [
        feat.permute(1, 2, 0).reshape(batch_size, -1, *feat_size)
        for feat, feat_size in zip(vision_feats[::-1], feature_sizes[::-1])
    ][::-1]
    features = [feature.detach().cpu().numpy() for feature in features]
    return [
        {
            "features": features[-1][index:index + 1],
            "high_res_feats": [feature[index:index + 1] for feature in features[:-1]],
            "original_size": items[index]["original_size"],
        }
        for index in range(batch_size)
    ]


def _compute_tiled_2d(
    input_: np.ndarray,
    predictor,
    tile_shape: Tuple[int, int],
    halo: Tuple[int, int],
    root,
    save_path: Optional[Union[str, os.PathLike]],
    pbar_init: Callable,
    pbar_update: Callable,
    batch_size: Optional[int] = None,
    devices: Devices = None,
    num_prefetch_workers: int = 4,
    num_write_workers: int = 2,
    target: Optional[_PredictionTarget] = None,
    mask: Optional[np.ndarray] = None,
    normalization: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    data_signature: Optional[str] = None,
) -> Optional[Dict]:
    """Compute 2d tile embeddings with batched encoders and queued input / output I/O.

    Args:
        input_: The input image, shape (Y, X) or (Y, X, C).
        predictor: The SAM2 image predictor.
        tile_shape: The in-plane tile shape.
        halo: The in-plane tile halo (overlap).
        root: The zarr container the embeddings are written to (see `micro_sam.util._open_embeddings`).
            None computes no embeddings. This requires a `target`.
        save_path: The path backing `root`, or None for an in-memory container. A complete cache at
            this path is returned as is instead of being recomputed.
        pbar_init: Callback to initialize an external progress bar.
        pbar_update: Callback to update an external progress bar.
        batch_size: The number of tiles per encoder call. By default it is looked up from the
            free VRAM of each CUDA device (see `util.recommend_batch_size`).
        devices: The device or devices to run inference on (see `_resolve_devices`).
        num_prefetch_workers: The number of threads used to read and preprocess tiles.
        num_write_workers: The number of threads used to write embedding tiles.
        target: The target for the prediction of the segmentation decoder. The decoder runs on each tile in
            the same pass as the encoder, and the inner tiles are written to the target.
        mask: An optional boolean foreground mask. The tiles without mask foreground in the tile or its halo
            are not computed: they have no embeddings and their prediction is not written.
        normalization: A function that normalizes each tile instead of the percentile normalization, see
            `micro_sam.v2.normalization.apply_normalization`.
        data_signature: The signature of the input, see `micro_sam.util._compute_data_signature`.
            By default it is computed from the input.

    Returns:
        The tiled image embeddings. 'features' and 'high_res_feats' are the zarr groups holding the
        per-tile datasets; 'input_size' and 'original_size' are None because they are stored per tile.
        None if `root` is None.
    """
    from bioimage_cpp.utils import Blocking
    from micro_sam.v2.util import _write_embedding_signature

    store = root is not None
    embeddings = None
    if store:
        features = root.require_group("features")
        high_res_group = root.require_group("high_res_feats")
        embeddings = {
            "features": features, "high_res_feats": high_res_group, "input_size": None, "original_size": None,
        }
        if _embedding_cache_is_complete(root, save_path, tiled=True):
            return embeddings

        _clear_group(features)
        _clear_group(high_res_group)

    tiling = Blocking([0, 0], list(input_.shape[:2]), list(tile_shape))
    tile_ids = list(range(tiling.number_of_blocks)) if mask is None else get_blocks_in_mask(mask, tiling, halo)
    if store:
        features.attrs["shape"] = list(input_.shape[:2])
        features.attrs["tile_shape"] = list(tile_shape)
        features.attrs["halo"] = list(halo)
        features.attrs["complete"] = False

    pbar_init(len(tile_ids), "Compute Image Embeddings 2D tiled" if store else "Predict tiles")
    # The decoder runs in the same pass, so the encoder leaves its memory free.
    reserved_gib = 0.0 if target is None else _decoder_reservation_gib(MAX_DECODER_IMAGES)
    model, model_devices, batch_sizes = _prepare_encoder_pipeline(
        predictor, len(tile_ids), batch_size, devices, reserved_gib=reserved_gib,
    )
    if target is not None:
        num_write_workers = target.limit_write_workers(num_write_workers, tile_shape)
    feature_sizes = predictor._bb_feat_sizes

    from micro_sam.v2.util import model_norm_percentiles
    norm_bounds = None
    if normalization is None:
        # The bounds of a single tile would stretch a dim tile to the full range.
        norm_bounds = _image_normalization_bounds(input_, percentiles=model_norm_percentiles(predictor))

    def load_tile(tile_id):
        # The encoder gets the tile in its full size.
        outer, padding, _, _ = padded_tile(tiling, tile_shape, halo, tile_id)
        return _tile_item(
            np.asarray(input_[outer]), padding,
            lambda tile: predictor._transforms(to_image(tile, normalization=normalization, bounds=norm_bounds)),
        )

    forward = partial(_forward_image_batch, feature_sizes=feature_sizes)

    def predict_tiles(this_model, items, device):
        if target is None:
            return forward(this_model, items, device)
        results = _encode_for_decoder(forward, this_model, items, device, with_features=store)
        target.decode_images(device, results)
        return results

    # Creating a dataset mutates the shared group, so it is serialized. The data (and with it the
    # compression) is written outside the lock, which is what multiple write workers speed up.
    creation_lock = threading.Lock()

    def write_embeddings(tile_id, result):
        name = str(tile_id)
        tile_features = result["features"]
        high_res_feats = result["high_res_feats"]
        with creation_lock:
            dataset = _create_dataset_without_data(
                features, name, shape=tile_features.shape, dtype=tile_features.dtype, chunks=tile_features.shape,
            )
            dataset.attrs["input_size"] = model.image_size
            # The size of the tile inside of the image and its padding, see `micro_sam.v2.util.tile_size`.
            dataset.attrs["original_size"] = [list(result["original_size"])]
            dataset.attrs["padding"] = [list(axis) for axis in padded_tile(tiling, tile_shape, halo, tile_id)[1]]
            tile_high_res = high_res_group.require_group(name)
            high_res_datasets = [
                _create_dataset_without_data(
                    tile_high_res, str(level), shape=feature.shape, dtype=feature.dtype, chunks=feature.shape,
                ) for level, feature in enumerate(high_res_feats)
            ]

        dataset[:] = tile_features
        for high_res_dataset, feature in zip(high_res_datasets, high_res_feats):
            high_res_dataset[:] = feature

    def write_tile(tile_id, result):
        if store:
            write_embeddings(tile_id, result)
        if target is not None:
            _, _, inner, local = padded_tile(tiling, tile_shape, halo, tile_id)
            target.write(inner, result["prediction"][(slice(None),) + local])

    try:
        with contextlib.ExitStack() as stack:
            if target is not None:
                stack.enter_context(target.on_devices([device for _, device in model_devices]))
            _run_batched_pipeline(
                jobs=tile_ids,
                model_devices=model_devices,
                batch_sizes=batch_sizes,
                load_fn=load_tile,
                predict_fn=predict_tiles,
                write_fn=write_tile,
                num_prefetch_workers=num_prefetch_workers,
                num_write_workers=num_write_workers,
                update_progress=pbar_update,
            )
    finally:
        _release_model_replicas(model_devices)

    if not store:
        return None
    if save_path is not None:
        _write_embedding_signature(
            root, input_, predictor, tile_shape=tile_shape, halo=halo, input_size=None,
            original_size=None, preprocessing=IMAGE_PREPROCESSING, data_signature=data_signature,
        )
    features.attrs["complete"] = True
    return embeddings


def _prepare_video_frame(raw: np.ndarray, image_size: int, bounds=None, normalization=None) -> torch.Tensor:
    from micro_sam.v2.models._video_predictor import _prepare_frame

    return _prepare_frame(np.asarray(raw), image_size, bounds=bounds, normalization=normalization)


def _forward_video_batch(
    model: torch.nn.Module, items: List[Dict], device: torch.device, with_features: bool = True,
) -> List[Dict]:
    batch = torch.stack([item["tensor"] for item in items]).to(device, non_blocking=True)
    with autocast(device):
        backbone_out = to_float32(model.forward_image(batch))
    if not with_features:
        return [{"original_size": item["original_size"]} for item in items]

    vision_features = backbone_out["vision_features"].detach().cpu().numpy()
    # Positional encodings depend only on the input shape, so every batch element is identical.
    pos_enc = [value[:1].detach().cpu().numpy() for value in backbone_out["vision_pos_enc"]]
    # The last FPN level is the same tensor as 'vision_features', so it is not copied or stored twice.
    fpn = [value.detach().cpu().numpy() for value in backbone_out["backbone_fpn"][:-1]]
    return [
        {
            "features": vision_features[index:index + 1],
            "pos_enc": pos_enc,
            "fpn": [value[index:index + 1] for value in fpn],
            "original_size": items[index]["original_size"],
        }
        for index in range(len(items))
    ]


def _encode_video_batch(
    model: torch.nn.Module, items: List[Dict], device: torch.device, with_features: bool,
) -> List[Dict]:
    """Encode slices for the stream pipeline. Each result keeps the encoder output of its slice on the device."""
    results = _encode_for_decoder(_forward_video_batch, model, items, device, with_features)
    for result in results:
        # The copies release the tensors of the batch, so the window holds only the slices that it needs.
        result["levels"] = [level.clone() for level in result["levels"]]
        result["image"] = result["image"].clone()
    return results


def _create_feature_dataset(group, name: str, n_slices: int, tensor: np.ndarray):
    shape = (n_slices,) + tuple(tensor.shape)
    chunks = (1,) + tuple(tensor.shape)
    return _create_dataset_without_data(group, name, shape=shape, dtype="float32", chunks=chunks)


def _check_pos_enc_shapes(pos_enc: Sequence[np.ndarray], reference: Sequence) -> None:
    """Verify a slice's positional encodings match the single stored copy.

    Args:
        pos_enc: The positional encodings of the slice being written, each (1, C, H, W).
        reference: The stored encodings, either the datasets or the in-memory tensors.

    Raises:
        RuntimeError: If the number of levels or any (C, H, W) differs from the stored copy.
    """
    expected = [tuple(value.shape[-3:]) for value in reference]
    actual = [tuple(value.shape[-3:]) for value in pos_enc]
    if actual != expected:
        raise RuntimeError(
            f"The positional encodings differ between slices, got {actual} but stored {expected}. "
            "A single stored copy is only valid if every frame is encoded at the same resolution."
        )


def _create_feature_levels(group, n_slices: int, tensors: Sequence[np.ndarray]) -> List:
    return [
        _create_feature_dataset(group, str(level), n_slices, tensor)
        for level, tensor in enumerate(tensors)
    ]


def _load_feature_levels(group, lazy_loading: bool) -> List:
    values = []
    level = 0
    while str(level) in group:
        dataset = group[str(level)]
        values.append(dataset if lazy_loading else dataset[:])
        level += 1
    return values


def _prepare_volume_decoding(
    predictor,
    target: Optional[_PredictionTarget],
    n_slices: int,
    tile_ids: Sequence[int],
    devices: Devices,
    in_mask: Optional[Callable[[int, int, int], bool]] = None,
) -> Tuple[Devices, Optional[List[_Stream]], float]:
    """Prepare the decoding for a volume: the devices, the streams and the memory of the decoder.

    For a target with Z blocks, the function sets the Z blocking of the target and splits the volume
    into streams, see `_z_streams` for `in_mask`. Without a target and for a slice-wise target there are no streams.

    Returns:
        The devices for the inference.
        The streams, or None if the slices are independent jobs.
        The device memory in GiB that the encoder must leave free for the decoder.
    """
    if target is None:
        return devices, None, 0.0
    if target.slice_wise:
        return devices, None, _decoder_reservation_gib(MAX_DECODER_IMAGES)
    model = getattr(predictor, "model", predictor)
    resolved_devices = _resolve_devices(model, devices)
    target.z_block, target.z_halo = resolve_z_blocking(
        model, n_slices, target.z_block, target.z_halo, resolved_devices,
    )
    streams = _z_streams(n_slices, target.z_block, target.z_halo, tile_ids, len(resolved_devices), in_mask)
    reserved_gib = _decoder_reservation_gib(min(n_slices, target.z_block + 2 * target.z_halo))
    return resolved_devices, streams, reserved_gib


def _run_volume_pipeline(
    jobs: Sequence[Any],
    streams: Optional[Sequence[_Stream]],
    stream_job: Callable[[_Stream, int], Any],
    n_slices: int,
    target: Optional[_PredictionTarget],
    store: bool,
    model_devices: Sequence[Tuple[torch.nn.Module, torch.device]],
    batch_sizes: Sequence[int],
    load_fn: Callable[[Any], Dict],
    write_embedding_fn: Callable[[Any, Dict], None],
    write_prediction_fn: Callable[[_Stream, int, int, np.ndarray], None],
    write_slice_prediction_fn: Callable[[Any, Dict], None],
    num_prefetch_workers: int,
    num_write_workers: int,
    update_progress: Optional[Callable[[int], None]],
) -> None:
    """Run the image encoder for the slices of a volume, and the decoder if there is a target.

    Without a target each slice is an independent job. The same holds for a slice-wise target, which decodes
    each slice on its own. Otherwise the decoder needs the slices in Z order, see `_run_stream_pipeline`.

    Args:
        jobs: One job per slice, or per slice of each tile.
        streams: The streams for a target with Z blocks, see `_prepare_volume_decoding`.
        stream_job: Called as `stream_job(stream, z)` to get the job of a slice in a stream.
        n_slices: The number of slices of the volume.
        target: The prediction target, or None to compute only the embeddings.
        store: Whether to store the embeddings.
        model_devices: The (model, device) pairs for the encoder, see `_prepare_models`.
        batch_sizes: The encoder batch size for each entry in `model_devices`.
        load_fn: Called as `load_fn(job)` to read and preprocess one slice.
        write_embedding_fn: Called as `write_embedding_fn(job, result)` to store the embeddings of a slice.
        write_prediction_fn: Called as `write_prediction_fn(stream, z_begin, z_end, prediction)` to store the
            prediction of a Z block.
        write_slice_prediction_fn: Called as `write_slice_prediction_fn(job, result)` to store the prediction
            of a slice for a slice-wise target.
        num_prefetch_workers: The number of threads that read and preprocess slices.
        num_write_workers: The number of threads that write results.
        update_progress: Optional callback to advance external progress.
    """
    pipeline_kwargs = dict(
        model_devices=model_devices, batch_sizes=batch_sizes, num_prefetch_workers=num_prefetch_workers,
        num_write_workers=num_write_workers, update_progress=update_progress,
    )
    if target is None:
        _run_batched_pipeline(
            jobs=jobs, load_fn=load_fn, predict_fn=_forward_video_batch, write_fn=write_embedding_fn,
            **pipeline_kwargs,
        )
        return

    def write_slice(job, result):
        if store:
            write_embedding_fn(job, result)
        write_slice_prediction_fn(job, result)

    with target.on_devices([device for _, device in model_devices]):
        if target.slice_wise:
            _run_batched_pipeline(
                jobs=jobs, load_fn=load_fn, predict_fn=partial(target.predict_slices, with_features=store),
                write_fn=write_slice, **pipeline_kwargs,
            )
        else:
            _run_stream_pipeline(
                streams=streams,
                n_slices=n_slices,
                target=target,
                load_fn=lambda stream, z: load_fn(stream_job(stream, z)),
                encode_fn=partial(_encode_video_batch, with_features=store),
                write_embedding_fn=(
                    (lambda stream, z, result: write_embedding_fn(stream_job(stream, z), result)) if store else None
                ),
                write_prediction_fn=write_prediction_fn,
                **pipeline_kwargs,
            )


def _compute_3d(
    input_: np.ndarray,
    predictor,
    root,
    save_path: Optional[Union[str, os.PathLike]],
    lazy_loading: bool,
    pbar_init: Callable,
    pbar_update: Callable,
    batch_size: Optional[int] = None,
    devices: Devices = None,
    num_prefetch_workers: int = 4,
    num_write_workers: int = 2,
    norm_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    target: Optional[_PredictionTarget] = None,
    mask: Optional[np.ndarray] = None,
    normalization: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    data_signature: Optional[str] = None,
) -> Optional[Dict]:
    """Compute volume embeddings by batching slices and overlapping preprocessing and zarr writes.

    Args:
        input_: The input volume, shape (Z, Y, X).
        predictor: The SAM2 video predictor.
        root: The zarr container the embeddings are written to (see `micro_sam.util._open_embeddings`).
            None computes no embeddings. This requires a `target`.
        save_path: The path backing `root`, or None to keep the embeddings in memory. A complete cache
            at this path is returned as is instead of being recomputed.
        lazy_loading: Whether to return the zarr datasets instead of materializing the embeddings.
            Only has an effect if `save_path` is given.
        pbar_init: Callback to initialize an external progress bar.
        pbar_update: Callback to update an external progress bar.
        batch_size: The number of slices per encoder call. By default it is looked up from the
            free VRAM of each CUDA device (see `util.recommend_batch_size`).
        devices: The device or devices to run inference on (see `_resolve_devices`).
        num_prefetch_workers: The number of threads used to read and preprocess slices.
        num_write_workers: The number of threads used to write embedding slices.
        norm_bounds: Precomputed (lower, upper) percentile bounds (see `_volume_normalization_bounds`).
            Computed from `input_` when not given; pass this to share one volume's bounds across a
            caller's own tiling/blocking of it, e.g. `TiledAutomaticPromptGenerator`'s per-block calls.
        target: The target for the prediction of the segmentation decoder. The decoder runs on Z blocks in
            the same pass as the encoder, see `_run_stream_pipeline`.
        mask: An optional boolean foreground mask. Without stored embeddings, the slices or the Z blocks
            without mask foreground in their Z context are not computed. The embeddings need every slice,
            so with stored embeddings the mask has no effect here.
        normalization: A function that normalizes each slice instead of the percentile normalization, see
            `micro_sam.v2.normalization.apply_normalization`.
        data_signature: The signature of the input, see `micro_sam.util._compute_data_signature`.
            By default it is computed from the input.

    Returns:
        The volume embeddings, with the per-slice 'features', 'pos_enc' and 'fpn' outputs of the
        image encoder as well as 'input_size' and 'original_size'. None if `root` is None.
    """
    from micro_sam.v2.util import _write_embedding_signature

    store = root is not None
    if _embedding_cache_is_complete(root, save_path, tiled=False):
        features = root["features"] if lazy_loading else root["features"][:]
        return {
            "features": features,
            "pos_enc": _load_feature_levels(root["pos_enc"], lazy_loading),
            "fpn": _load_feature_levels(root["fpn"], lazy_loading),
            "input_size": root.attrs["input_size"],
            "original_size": root.attrs["original_size"],
        }

    if store:
        for key in ("features", "pos_enc", "fpn"):
            if key in root:
                del root[key]

    n_slices = int(input_.shape[0])
    image_size = int(predictor.image_size)
    slice_wise = target is not None and target.slice_wise
    # The stored embeddings need every slice, so then the mask has no effect here.
    skip_slices = mask is not None and not store
    in_mask = None
    if skip_slices:
        def z_range_in_mask(tile_id, z_begin, z_end):
            return bool(mask[z_begin:z_end].any())
        in_mask = z_range_in_mask

    devices, streams, reserved_gib = _prepare_volume_decoding(predictor, target, n_slices, [0], devices, in_mask)
    # The streams already hold only the Z blocks in the mask. The pipeline uses the jobs only without streams.
    jobs = []
    if streams is None:
        jobs = target.slices(n_slices, with_embeddings=store) if slice_wise else range(n_slices)
        if skip_slices:
            jobs = [z for z in jobs if mask[z].any()]
    n_jobs = len(jobs) if streams is None else sum(stream.end - stream.begin for stream in streams)
    pbar_init(n_jobs, "Compute Image Embeddings 3D" if store else "Predict volume")
    if target is not None:
        num_write_workers = target.limit_write_workers(num_write_workers)
    model, model_devices, batch_sizes = _prepare_encoder_pipeline(
        predictor, n_jobs, batch_size, devices, reserved_gib=reserved_gib,
    )

    # Computed once over the whole volume, so every slice normalizes against the same statistics
    # instead of each one estimating its own percentiles.
    if norm_bounds is None and normalization is None:
        from micro_sam.v2.util import model_norm_percentiles
        norm_bounds = _volume_normalization_bounds(input_, percentiles=model_norm_percentiles(predictor))

    in_memory = store and save_path is None
    if in_memory:
        feature_values = [None] * n_slices
        fpn_values = [None] * n_slices
    else:
        feature_values = fpn_values = None
    # Only one positional encoding is kept, whichever slice is written first; they are all equal.
    pos_shared = None
    feature_dataset = None
    pos_datasets = None
    fpn_datasets = None

    def load_slice(z):
        raw = np.asarray(input_[z])
        return {
            "tensor": _prepare_video_frame(raw, image_size, bounds=norm_bounds, normalization=normalization),
            "original_size": tuple(int(value) for value in raw.shape[:2]),
        }

    # The tool creates the datasets from the first result, so only their creation is serialized. The
    # per-slice writes run in parallel (they go to separate chunks).
    creation_lock = threading.Lock()

    def write_slice(z, result):
        nonlocal feature_dataset, pos_datasets, fpn_datasets, pos_shared
        if in_memory:
            with creation_lock:
                if pos_shared is None:
                    pos_shared = [torch.from_numpy(value) for value in result["pos_enc"]]
            _check_pos_enc_shapes(result["pos_enc"], pos_shared)
            feature_values[z] = torch.from_numpy(result["features"])
            fpn_values[z] = [torch.from_numpy(value) for value in result["fpn"]]
            return

        with creation_lock:
            if feature_dataset is None:
                feature_dataset = _create_feature_dataset(root, "features", n_slices, result["features"])
                # One entry, not one per slice: all slices share the same positional encoding.
                pos_datasets = _create_feature_levels(root.require_group("pos_enc"), 1, result["pos_enc"])
                for dataset, value in zip(pos_datasets, result["pos_enc"]):
                    dataset[0] = value
                fpn_datasets = _create_feature_levels(root.require_group("fpn"), n_slices, result["fpn"])
        _check_pos_enc_shapes(result["pos_enc"], pos_datasets)
        feature_dataset[z] = result["features"]
        for dataset, value in zip(fpn_datasets, result["fpn"]):
            dataset[z] = value

    def write_prediction(stream, z_begin, z_end, prediction):
        target.write((slice(z_begin, z_end),), prediction)

    def write_slice_prediction(z, result):
        target.write((), result["prediction"], z=z)

    try:
        _run_volume_pipeline(
            jobs=jobs, streams=streams, stream_job=lambda stream, z: z, n_slices=n_slices, target=target,
            store=store, model_devices=model_devices, batch_sizes=batch_sizes, load_fn=load_slice,
            write_embedding_fn=write_slice, write_prediction_fn=write_prediction,
            write_slice_prediction_fn=write_slice_prediction, num_prefetch_workers=num_prefetch_workers,
            num_write_workers=num_write_workers, update_progress=pbar_update,
        )
    finally:
        _release_model_replicas(model_devices)

    if not store:
        return None

    original_size = tuple(int(value) for value in input_.shape[1:3])
    if in_memory:
        features = torch.cat(feature_values).numpy()
        n_levels = len(fpn_values[0])
        # Shaped like the on-disk layout, (1, 1, C, H, W), so both are read back the same way.
        pos_enc = [value.unsqueeze(0) for value in pos_shared]
        fpn = [torch.stack([value[level] for value in fpn_values]) for level in range(n_levels)]
    else:
        _write_embedding_signature(
            root, input_, predictor, tile_shape=None, halo=None,
            input_size=image_size, original_size=original_size, preprocessing=VIDEO_PREPROCESSING,
            norm_bounds=norm_bounds, data_signature=data_signature,
        )
        features = feature_dataset if lazy_loading else feature_dataset[:]
        pos_enc = _load_feature_levels(root["pos_enc"], lazy_loading)
        fpn = _load_feature_levels(root["fpn"], lazy_loading)

    return {
        "features": features,
        "pos_enc": pos_enc,
        "fpn": fpn,
        "input_size": image_size,
        "original_size": original_size,
    }


def _compute_tiled_3d(
    input_: np.ndarray,
    predictor,
    tile_shape: Tuple[int, int],
    halo: Tuple[int, int],
    root,
    save_path: Optional[Union[str, os.PathLike]],
    pbar_init: Callable,
    pbar_update: Callable,
    batch_size: Optional[int] = None,
    devices: Devices = None,
    num_prefetch_workers: int = 4,
    num_write_workers: int = 2,
    norm_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    target: Optional[_PredictionTarget] = None,
    mask: Optional[np.ndarray] = None,
    normalization: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    data_signature: Optional[str] = None,
) -> Optional[Dict]:
    """Compute tile / slice embeddings as one pipelined job stream across all available GPUs.

    Every (tile, slice) pair is a separate job, so tiles and slices are batched together instead of
    tile column by tile column. This keeps all devices busy even for few tiles or few slices.

    Args:
        input_: The input volume, shape (Z, Y, X).
        predictor: The SAM2 video predictor.
        tile_shape: The in-plane tile shape. The volume is not tiled along z.
        halo: The in-plane tile halo (overlap).
        root: The zarr container the embeddings are written to (see `micro_sam.util._open_embeddings`).
            None computes no embeddings. This requires a `target`.
        save_path: The path backing `root`, or None for an in-memory container. A complete cache at
            this path is returned as is instead of being recomputed.
        pbar_init: Callback to initialize an external progress bar.
        pbar_update: Callback to update an external progress bar.
        batch_size: The number of tile slices per encoder call. By default it is looked up from
            the free VRAM of each CUDA device (see `util.recommend_batch_size`).
        devices: The device or devices to run inference on (see `_resolve_devices`).
        num_prefetch_workers: The number of threads used to read and preprocess tile slices.
        num_write_workers: The number of threads used to write embedding tile slices.
        norm_bounds: Precomputed (lower, upper) percentile bounds (see `_volume_normalization_bounds`).
            Computed from `input_` when not given; pass this to share one volume's bounds across a
            caller's own tiling/blocking of it, e.g. `TiledAutomaticPromptGenerator`'s per-block calls.
        target: The target for the prediction of the segmentation decoder. The decoder runs on the Z blocks of
            each tile in the same pass as the encoder, see `_run_stream_pipeline`. The slices of a tile are
            then encoded in Z order and not as separate jobs.
        mask: An optional boolean foreground mask. The tiles without mask foreground in any slice of the tile
            or its halo are not computed. Without stored embeddings, the slices or the Z blocks of a tile without
            mask foreground in their Z context are also not computed.
        normalization: A function that normalizes each slice of each tile instead of the percentile normalization, see
            `micro_sam.v2.normalization.apply_normalization`.
        data_signature: The signature of the input, see `micro_sam.util._compute_data_signature`.
            By default it is computed from the input.

    Returns:
        The tiled volume embeddings. 'features', 'pos_enc' and 'fpn' are the zarr groups holding the
        per-tile datasets; 'input_size' and 'original_size' are None because they are stored per tile.
        None if `root` is None.
    """
    from bioimage_cpp.utils import Blocking
    from micro_sam.v2.util import _write_embedding_signature

    store = root is not None
    embeddings = None
    if store:
        features = root.require_group("features")
        pos_enc_group = root.require_group("pos_enc")
        fpn_group = root.require_group("fpn")
        embeddings = {
            "features": features,
            "pos_enc": pos_enc_group,
            "fpn": fpn_group,
            "input_size": None,
            "original_size": None,
        }
        if _embedding_cache_is_complete(root, save_path, tiled=True):
            return embeddings

        _clear_group(features)
        _clear_group(pos_enc_group)
        _clear_group(fpn_group)

    tiling = Blocking([0, 0], list(input_.shape[1:3]), list(tile_shape))
    n_slices = int(input_.shape[0])
    image_size = int(predictor.image_size)
    slice_wise = target is not None and target.slice_wise
    slices = target.slices(n_slices, with_embeddings=store) if slice_wise else range(n_slices)
    # The encoder gets each tile in its full size, see `padded_tile`.
    tiles = {tile_id: padded_tile(tiling, tile_shape, halo, tile_id) for tile_id in range(tiling.number_of_blocks)}

    tile_ids = list(tiles) if mask is None else get_blocks_in_mask(mask, tiling, halo, prefix=(slice(None),))
    # The stored embeddings of a tile hold every slice, so then the mask selects only the tiles.
    skip_slices = mask is not None and not store
    in_mask = None
    if skip_slices:
        def z_range_in_mask(tile_id, z_begin, z_end):
            return bool(mask[(slice(z_begin, z_end),) + tiles[tile_id][0]].any())
        in_mask = z_range_in_mask

    if store:
        features.attrs["shape"] = list(input_.shape[:3])
        features.attrs["tile_shape"] = list(tile_shape)
        features.attrs["halo"] = list(halo)
        features.attrs["complete"] = False

    # Computed once over the whole volume, so every tile normalizes against the same statistics
    # instead of each one estimating its own percentiles from its own, smaller crop.
    if norm_bounds is None and normalization is None:
        from micro_sam.v2.util import model_norm_percentiles
        norm_bounds = _volume_normalization_bounds(input_, percentiles=model_norm_percentiles(predictor))

    devices, streams, reserved_gib = _prepare_volume_decoding(predictor, target, n_slices, tile_ids, devices, in_mask)
    # The streams already hold only the Z blocks in the mask. The pipeline uses the jobs only without streams.
    jobs = []
    if streams is None:
        jobs = [
            (tile_id, z) for tile_id in tile_ids for z in slices
            if not skip_slices or mask[(z,) + tiles[tile_id][0]].any()
        ]
    n_jobs = len(jobs) if streams is None else sum(stream.end - stream.begin for stream in streams)
    pbar_init(n_jobs, "Compute Image Embeddings 3D tiled" if store else "Predict volume tiles")
    if target is not None:
        num_write_workers = target.limit_write_workers(num_write_workers, tile_shape)
    model, model_devices, batch_sizes = _prepare_encoder_pipeline(
        predictor, n_jobs, batch_size, devices, reserved_gib=reserved_gib,
    )
    tile_datasets = {}

    def load_tile_slice(job):
        tile_id, z = job
        outer, padding, _, _ = tiles[tile_id]
        return _tile_item(
            np.asarray(input_[z, outer[0], outer[1]]), padding,
            lambda tile: _prepare_video_frame(tile, image_size, bounds=norm_bounds, normalization=normalization),
        )

    # The tool creates a tile's datasets from its first slice, so only their creation is serialized. The
    # per-slice writes run in parallel (they go to separate chunks).
    creation_lock = threading.Lock()

    def write_tile_slice(job, result):
        tile_id, z = job
        with creation_lock:
            if tile_id not in tile_datasets:
                name = str(tile_id)
                feature_dataset = _create_feature_dataset(features, name, n_slices, result["features"])
                feature_dataset.attrs["input_size"] = image_size
                # The size of the tile inside of the image and its padding, see `micro_sam.v2.util.tile_size`.
                feature_dataset.attrs["original_size"] = list(result["original_size"])
                feature_dataset.attrs["padding"] = [list(axis) for axis in tiles[tile_id][1]]
                # One entry per tile rather than one per slice, see `write_slice` in `_compute_3d`.
                pos_datasets = _create_feature_levels(pos_enc_group.require_group(name), 1, result["pos_enc"])
                for dataset, value in zip(pos_datasets, result["pos_enc"]):
                    dataset[0] = value
                fpn_datasets = _create_feature_levels(fpn_group.require_group(name), n_slices, result["fpn"])
                tile_datasets[tile_id] = feature_dataset, pos_datasets, fpn_datasets

        feature_dataset, pos_datasets, fpn_datasets = tile_datasets[tile_id]
        _check_pos_enc_shapes(result["pos_enc"], pos_datasets)
        feature_dataset[z] = result["features"]
        for dataset, value in zip(fpn_datasets, result["fpn"]):
            dataset[z] = value

    def write_prediction(stream, z_begin, z_end, prediction):
        _, _, inner, local = tiles[stream.tile_id]
        target.write((slice(z_begin, z_end),) + inner, prediction[(slice(None), slice(None)) + local])

    def write_tile_slice_prediction(job, result):
        tile_id, z = job
        _, _, inner, local = tiles[tile_id]
        target.write(inner, result["prediction"][(slice(None),) + local], z=z)

    try:
        _run_volume_pipeline(
            jobs=jobs, streams=streams, stream_job=lambda stream, z: (stream.tile_id, z), n_slices=n_slices,
            target=target, store=store, model_devices=model_devices, batch_sizes=batch_sizes,
            load_fn=load_tile_slice, write_embedding_fn=write_tile_slice, write_prediction_fn=write_prediction,
            write_slice_prediction_fn=write_tile_slice_prediction, num_prefetch_workers=num_prefetch_workers,
            num_write_workers=num_write_workers, update_progress=pbar_update,
        )
    finally:
        _release_model_replicas(model_devices)

    if not store:
        return None
    if save_path is not None:
        _write_embedding_signature(
            root, input_, predictor, tile_shape=tile_shape, halo=halo, input_size=None,
            original_size=None, preprocessing=VIDEO_PREPROCESSING, norm_bounds=norm_bounds,
            data_signature=data_signature,
        )
    features.attrs["complete"] = True
    return embeddings


def _compute_embeddings(
    input_: np.ndarray,
    predictor,
    ndim: int,
    tile_shape: Optional[Tuple[int, int]],
    halo: Optional[Tuple[int, int]],
    root,
    save_path: Optional[Union[str, os.PathLike]],
    lazy_loading: bool,
    pbar_init: Callable,
    pbar_update: Callable,
    target: Optional[_PredictionTarget] = None,
    norm_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    mask: Optional[np.ndarray] = None,
    normalization: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    data_signature: Optional[str] = None,
    **inference_kwargs,
) -> Optional[Dict]:
    """Compute the embeddings and / or the decoder prediction for an image or a volume, with or without tiling.

    Args:
        input_: The image or the volume.
        predictor: The SAM2 image predictor for `ndim == 2`. The SAM2 model or the video predictor for `ndim == 3`.
        ndim: The number of spatial dimensions, 2 or 3.
        tile_shape: The in-plane tile shape. None runs each plane in one piece.
        halo: The in-plane overlap of the tiles.
        root: The zarr container for the embeddings. None computes no embeddings. This requires a `target`.
        save_path: The path of `root`, or None for a container in memory. Complete embeddings at this path
            are loaded and not computed again.
        lazy_loading: Whether to return the zarr datasets of the embeddings of a volume and not their data.
        pbar_init: Callback to initialize an external progress bar.
        pbar_update: Callback to update an external progress bar.
        target: The target for the prediction of the segmentation decoder, see `_PredictionTarget`.
        norm_bounds: The percentile bounds for the normalization of a volume.
        mask: An optional boolean foreground mask. The tiles, slices or Z blocks without mask foreground are not
            computed, see `_compute_tiled_2d`, `_compute_3d` and `_compute_tiled_3d`. An image without tiling and
            without stored embeddings is not computed if the mask is empty.
        normalization: A function that normalizes each image, tile or slice instead of the percentile
            normalization, see `micro_sam.v2.normalization.apply_normalization`. Embeddings cannot be stored
            with it, because their preprocessing tag would not describe them.
        data_signature: The signature of the input, see `micro_sam.util._compute_data_signature`.
            By default it is computed from the input.
        inference_kwargs: The arguments 'batch_size', 'devices', 'num_prefetch_workers' and 'num_write_workers'
            for the batched pipelines. An image without tiling is a single encoder call and does not use them.

    Returns:
        The embeddings. None if `root` is None.
    """
    from micro_sam.v2.util import _compute_2d

    if normalization is not None and root is not None:
        raise ValueError("Embeddings cannot be stored with a custom normalization. Pass 'normalization' or 'root'.")

    tiled = tile_shape is not None
    if target is not None and _embedding_cache_is_complete(root, save_path, tiled):
        # The decoder needs encoder features that the stored embeddings do not hold. So the encoder runs again
        # for the prediction only. Then the embeddings are loaded.
        _compute_embeddings(
            input_, predictor, ndim, tile_shape, halo, None, None, False, pbar_init, pbar_update,
            target=target, norm_bounds=norm_bounds, mask=mask, **inference_kwargs,
        )
        target = None

    if ndim == 2 and not tiled:
        if root is None and mask is not None and not mask.any():
            return None
        return _compute_2d(
            input_, predictor, root, save_path, pbar_init, pbar_update, target=target, normalization=normalization,
            data_signature=data_signature,
        )
    if ndim == 2:
        return _compute_tiled_2d(
            input_, predictor, tile_shape, halo, root, save_path, pbar_init, pbar_update, target=target,
            mask=mask, normalization=normalization, data_signature=data_signature, **inference_kwargs,
        )
    if ndim == 3 and not tiled:
        return _compute_3d(
            input_, predictor, root, save_path, lazy_loading, pbar_init, pbar_update, norm_bounds=norm_bounds,
            target=target, mask=mask, normalization=normalization, data_signature=data_signature,
            **inference_kwargs,
        )
    if ndim == 3:
        return _compute_tiled_3d(
            input_, predictor, tile_shape, halo, root, save_path, pbar_init, pbar_update, norm_bounds=norm_bounds,
            target=target, mask=mask, normalization=normalization, data_signature=data_signature,
            **inference_kwargs,
        )
    raise ValueError(f"Expected 2 or 3 spatial dimensions, got {ndim}.")


def encode_and_decode(
    predictor,
    decoder: torch.nn.Module,
    input_: np.ndarray,
    ndim: int,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    z_block: Optional[int] = None,
    z_halo: Optional[int] = None,
    prediction=None,
    norm_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    batch_size: Optional[int] = None,
    devices: Devices = None,
    num_prefetch_workers: int = 4,
    num_write_workers: int = 2,
    verbose: bool = False,
    pbar_init: Optional[Callable] = None,
    pbar_update: Optional[Callable] = None,
    slice_wise: bool = False,
    mask: Optional[np.ndarray] = None,
    normalization: Optional[Callable[[np.ndarray], np.ndarray]] = None,
):
    """Run the SAM2 image encoder and the segmentation decoder in one pass, without storing embeddings.

    Use `micro_sam.v2.util.precompute_image_embeddings` with a decoder to also store the embeddings.

    Args:
        predictor: The SAM2 image predictor for `ndim == 2`. The SAM2 model or the video predictor for `ndim == 3`.
        decoder: The segmentation decoder, see `micro_sam.v2.instance_segmentation.get_decoder`.
        input_: The image with shape (Y, X) or (Y, X, C), or the volume with shape (Z, Y, X) or (Z, Y, X, C).
        ndim: The number of spatial dimensions, 2 or 3.
        tile_shape: The in-plane tile shape (y, x). None runs each plane in one piece.
        halo: The in-plane overlap of the tiles (y, x).
        z_block: The number of slices that the decoder processes together for a volume, see `resolve_z_blocking`.
        z_halo: The number of context slices on each side of a Z block.
        prediction: The container for the prediction with shape (5, [Z,] Y, X) in float32. It is a numpy array,
            a zarr array or a z5py dataset. By default the function allocates a numpy array.
            With `slice_wise`, a mapping from the slice index to the container (5, Y, X) of this slice.
            Only these slices are processed. By default the function allocates a numpy array for each slice.
            With `mask`, a given container must be zero for the parts that are not computed.
        norm_bounds: The (lower, upper) percentile bounds for the normalization of a volume.
            By default the function computes them from the volume, see `_volume_normalization_bounds`.
        batch_size: The number of tiles or slices per encoder call. By default it is looked up from the
            free VRAM of each CUDA device, see `micro_sam.v2.util.recommend_batch_size`.
        devices: The device or devices for the inference, see `_resolve_devices`.
        num_prefetch_workers: The number of threads that read and preprocess the input.
        num_write_workers: The number of threads that write the prediction.
        verbose: Whether to show a progress bar.
        pbar_init: Callback to initialize an external progress bar.
        pbar_update: Callback to update an external progress bar.
        slice_wise: Whether the decoder processes each slice of a volume on its own, as an image with the
            preprocessing of the volume. This is the prediction for a time series and for single slices.
            It requires `ndim == 3` and has no Z block.
        mask: An optional boolean foreground mask with the spatial shape of the input. The foreground of the
            prediction is zero outside of the mask. The tiles, slices or Z blocks without mask foreground
            are not computed and their prediction is zero.
        normalization: A function that normalizes the input instead of the percentile normalization. It is
            called for each image, for each tile of a tiled image and for each slice of a volume or of its tiles,
            with the data as it is read from the input, (Y, X) or (Y, X, C). It returns the data with the same
            shape in the range from 0 to 1, see `micro_sam.v2.normalization.apply_normalization`.
            'norm_bounds' is not used with it.

    Returns:
        The prediction container. The channels are foreground, three directed distances (z, y, x) and boundaries.
    """
    from micro_sam.util import handle_pbar

    if ndim not in (2, 3):
        raise ValueError(f"Expected 2 or 3 spatial dimensions, got {ndim}.")
    if (tile_shape is None) != (halo is None):
        raise ValueError("Pass both 'tile_shape' and 'halo', or neither of them.")
    if slice_wise and ndim != 3:
        raise ValueError("The slice-wise prediction requires a volume or a time series.")

    if prediction is None and slice_wise:
        slice_shape = (DECODER_OUTPUT_CHANNELS, *input_.shape[1:3])
        prediction = {z: np.zeros(slice_shape, dtype="float32") for z in range(input_.shape[0])}
    elif prediction is None:
        prediction = np.zeros((DECODER_OUTPUT_CHANNELS, *input_.shape[:ndim]), dtype="float32")
    image_size = int(getattr(predictor, "model", predictor).image_size)
    target = _PredictionTarget(
        decoder, prediction, image_size, z_block=z_block, z_halo=z_halo, slice_wise=slice_wise, mask=mask,
    )

    _, pbar_init, pbar_update, pbar_close = handle_pbar(verbose, pbar_init, pbar_update)
    try:
        _compute_embeddings(
            input_, predictor, ndim, tile_shape, halo, None, None, False, pbar_init, pbar_update, target=target,
            norm_bounds=norm_bounds, normalization=normalization, batch_size=batch_size, devices=devices,
            num_prefetch_workers=num_prefetch_workers, num_write_workers=num_write_workers, mask=mask,
        )
    finally:
        pbar_close()
    return prediction
