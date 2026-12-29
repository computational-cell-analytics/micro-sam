"""Helper functions for downloading Segment Anything models and predicting image embeddings.
"""

# Must run before segment_anything / torchvision import triton.
from . import _triton_guard  # noqa

import os
import json
import math
import uuid
import types
import atexit
import pickle
import shutil
import hashlib
import warnings
from pathlib import Path
from numbers import Integral
from abc import ABC, abstractmethod
from itertools import accumulate
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import z5py
import zarr
import pooch
import xxhash
import numpy as np

from skimage.measure import regionprops
from skimage.segmentation import find_boundaries

import torch
from torchvision.ops.boxes import batched_nms

import segment_anything.utils.amg as amg_utils

from bioimage_cpp.distance import distance_transform
from bioimage_cpp.segmentation import label, relabel_sequential

from .__version__ import __version__
from ._io import (
    get_input_paths, is_container, is_wsi, load_container_data, load_selection, load_wsi_data, resolve_selection,
)
from ._selection import SCALE_AXIS, ResolvedSelection, Selection

try:
    # Avoid import warnigns from mobile_sam
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from mobile_sam import sam_model_registry, SamPredictor  # noqa
    VIT_T_SUPPORT = True
except ImportError:
    from segment_anything import sam_model_registry, SamPredictor  # noqa
    VIT_T_SUPPORT = False

from tqdm import tqdm as _std_tqdm
try:
    from napari.utils import progress as tqdm
except ImportError:
    tqdm = _std_tqdm

# This is the default model used in micro_sam
# Currently it is set to vit_b_lm
DEFAULT_SAM1_MODEL = "vit_b_lm"

# The valid model types. Each type corresponds to the architecture of the
# vision transformer used within SAM.
SAM1_MODEL_TYPES = ("vit_l", "vit_b", "vit_h", "vit_t")

# The CPU is fast enough for this number of tiles, see `get_cpu_warning`.
CPU_TILE_BUDGET = 16


ImageEmbeddings = Dict[str, Any]
"""@private"""


class AutoSegBase(ABC):
    """Common interface for automatic-segmentation generators.

    Unifies the grid-based mask generators (`micro_sam.v1.instance_segmentation.AMGBase` and its
    subclasses) and the decoder-based instance segmentation
    (`micro_sam.v1.instance_segmentation.InstanceSegmentationWithDecoder` and its subclasses), for
    both SAM1 and SAM2: all of them are initialized on an image, produce an instance segmentation
    via `generate`, and cache / restore their expensive intermediate state via
    `get_state` / `set_state`. It lives here, next to the other shared types, so that it can be
    referenced in annotations without importing an implementation (and with it the training stack).
    """

    @property
    def is_initialized(self) -> bool:
        """Whether `initialize` ran and the state is available."""
        return self._is_initialized

    @abstractmethod
    def initialize(self, *args, **kwargs) -> None:
        """Compute and store the (expensive) state needed by `generate`."""

    @abstractmethod
    def generate(self, *args, **kwargs):
        """Produce the instance segmentation from the initialized state."""

    @abstractmethod
    def get_state(self) -> Dict[str, Any]:
        """Return the cached state so it can be serialized and later restored."""

    @abstractmethod
    def set_state(self, state: Dict[str, Any]) -> None:
        """Restore a state produced by `get_state`."""

    @abstractmethod
    def clear_state(self) -> None:
        """Clear the cached state."""


# The tag pins the files on HuggingFace, so that they always match the registered hashes.
MICRO_SAM_URL = "https://huggingface.co/computational-cell-analytics/micro-sam/resolve/2026.12.1"
PATHO_SAM_URL = "https://huggingface.co/computational-cell-analytics/patho-sam/resolve/2026.12"
MEDICO_SAM_URL = "https://huggingface.co/computational-cell-analytics/medico-sam/resolve/2026.12"


def get_cache_directory() -> Path:
    """Get the micro-sam cache directory location.

    This is the top level cache directory for micro-sam models, sample data and temporary embeddings.
    Users can set the MICROSAM_CACHEDIR environment variable for a custom cache directory.
    The function reads the variable on every call, so updates take effect immediately.

    Returns:
        The cache directory.
    """
    cache_directory = os.environ.get("MICROSAM_CACHEDIR") or pooch.os_cache("micro_sam")
    return Path(os.path.expanduser(cache_directory))


def get_model_cache_directory(name: Optional[str] = None) -> Path:
    """Get the directory where micro-sam stores downloaded model weights.

    All model downloads go to the 'models' folder of the micro-sam cache directory, so that each
    model is stored only once. The SAM, micro-sam, SAM2 and micro-sam2 checkpoints are files
    directly in this folder. The weights of third-party models (e.g. 'anyup', 'dino/v2', 'dino/v3',
    'uni', 'sam3', 'trackastra') go to a subfolder.

    Args:
        name: The optional subfolder for a third-party model.

    Returns:
        The model cache directory.
    """
    model_directory = get_cache_directory() / "models"
    return model_directory if name is None else model_directory / name


def make_temp_embedding_path() -> str:
    """Create a fresh ephemeral on-disk zarr path for streaming image embeddings.

    Used when no explicit embedding save path is given: caching to disk (under the micro-sam cache
    directory, honoring MICROSAM_CACHEDIR) instead of holding the whole volume in RAM keeps memory
    bounded on large volumes / tiled images. The cache is disk-backed rather than in /tmp, which is
    tmpfs (RAM) on many systems. The caller owns eager cleanup; the returned path is also removed on
    process exit.
    """
    parent = get_cache_directory() / "tmp_embeddings"
    parent.mkdir(parents=True, exist_ok=True)
    path = str(parent / f"{uuid.uuid4().hex}.zarr")
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


# The data signature for a store from `make_temp_embedding_path`. Nothing reads such a store after the call
# that creates it, so the input is not hashed for it.
TEMPORARY_DATA_SIGNATURE = "temporary"


#
# Functionality for model download and export
#


def _get_default_device():
    # check that we're in CI and use the CPU if we are
    # otherwise the tests may run out of memory on MAC if MPS is used.
    if os.getenv("GITHUB_ACTIONS") == "true":
        return "cpu"
    # Use cuda enabled gpu if it's available.
    if torch.cuda.is_available():
        device = "cuda"
    # As second priority use mps.
    # See https://pytorch.org/docs/stable/notes/mps.html for details.
    # Silent: the GUI resolves the device on every settings change. 'micro_sam info' reports it.
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = "mps"
    # Use the CPU as fallback.
    else:
        device = "cpu"
    return device


def _has_nvidia_gpu() -> bool:
    gpu_dir = "/proc/driver/nvidia/gpus"
    if os.path.isdir(gpu_dir):
        return len(os.listdir(gpu_dir)) > 0
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return False
    import subprocess
    try:
        result = subprocess.run([nvidia_smi, "-L"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and "GPU" in result.stdout


def get_gpu_setup_warning() -> Optional[str]:
    """Check if the computer has an NVIDIA GPU that PyTorch cannot use.

    Package managers sometimes install a CPU-only PyTorch on computers with an NVIDIA GPU.
    micro_sam then runs on the CPU without an error, which is much slower.

    Returns:
        A warning that explains the problem and the fix, or None if PyTorch can use the GPU or there is no NVIDIA GPU.
    """
    if torch.cuda.is_available() or not _has_nvidia_gpu():
        return None
    if torch.version.cuda is None:
        return (
            "This computer has an NVIDIA GPU, but the installed PyTorch is a CPU-only build, so micro_sam runs on the "
            "CPU. To use the GPU, install micro_sam with a CUDA build of PyTorch, e.g. by adding \"pytorch=*=cuda*\" "
            "to the conda / mamba command. See https://computational-cell-analytics.github.io/micro-sam for details."
        )
    return (
        f"This computer has an NVIDIA GPU, but PyTorch (built for CUDA {torch.version.cuda}) cannot use it, so "
        "micro_sam runs on the CPU. The NVIDIA driver may be too old for this PyTorch build. Update the driver, or "
        "install a PyTorch build for an older CUDA version, e.g. by adding \"cuda-version=12\" to the conda / mamba "
        "command."
    )


def count_tiles(shape: Tuple[int, ...], tile_shape: Optional[Tuple[int, ...]] = None) -> int:
    """Count the tiles of an image over all its slices or frames.

    Args:
        shape: The image shape. The function reads a trailing axis of size 2, 3 or 4 as channels.
        tile_shape: The tile shape. By default, only large images have tiles, see `v2.util.resolve_default_tiling`.
            Pass all zeros if the image is not tiled.

    Returns:
        The number of tiles. A slice or frame without tiling counts as one tile.
    """
    from .v2.util import resolve_default_tiling

    shape = [size for size in shape if size > 1]
    if len(shape) > 2 and shape[-1] in (2, 3, 4):
        shape = shape[:-1]
    n_slices = math.prod(shape[:-2])
    tile_shape, _ = resolve_default_tiling(shape, tile_shape, None)
    if tile_shape is None:
        return n_slices
    return n_slices * math.prod(math.ceil(size / tile) for size, tile in zip(shape[-2:], tile_shape[-2:]))


def get_cpu_warning(
    device: Optional[Union[str, torch.device]] = None,
    shapes: Optional[Iterable[Tuple[int, ...]]] = None,
    tile_shape: Optional[Tuple[int, ...]] = None,
) -> Optional[str]:
    """Get a warning for users who run micro_sam on the CPU.

    Args:
        device: The device that runs the model. By default, the function uses the best available device.
        shapes: The shapes of the images to process. With them, the function only warns if the images have
            more than `CPU_TILE_BUDGET` tiles in total, or if PyTorch cannot use the GPU of the computer.
        tile_shape: The tile shape, see `count_tiles`.

    Returns:
        The warning, or None if no warning is needed.
    """
    if device_type(get_device(device)) != "cpu":
        return None
    warning = get_gpu_setup_warning()
    if warning is not None:
        return warning
    if shapes is not None:
        # The sum stops at the budget, so that not every file of a large folder is opened.
        n_tiles = accumulate(count_tiles(shape, tile_shape) for shape in shapes)
        if not any(n > CPU_TILE_BUDGET for n in n_tiles):
            return None
    return "micro_sam runs on the CPU, which can be slow. Use a GPU if you have one."


def device_type(device: Union[str, torch.device]) -> str:
    """Get the device type ('cpu', 'cuda' or 'mps'), ignoring any device index.

    Torch reports accelerators with an index (e.g. 'mps:0'), so comparing 'str(device)' against
    'mps' or 'cuda' silently fails. Compare against this instead.

    Args:
        device: The device, as a string or torch.device.

    Returns:
        The device type.
    """
    return torch.device(device).type


def _configure_mps_memory(device: Union[str, torch.device]) -> None:
    """Disable the MPS memory watermark so 3d automatic segmentation does not hit a premature OOM.

    MPS's default watermark rejects allocations that would still fit in unified memory. '0.0' disables
    it. We set it only when unset (so a user-provided value is kept) and it must run before the first
    MPS allocation to apply.
    """
    try:
        is_mps = device_type(device) == "mps"
    except (RuntimeError, TypeError):
        is_mps = False
    if is_mps and "PYTORCH_MPS_HIGH_WATERMARK_RATIO" not in os.environ:
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
        print("Lifted the MPS memory limit for large 3d segmentation. This can use swap on low-memory Macs.")


def get_device(device: Optional[Union[str, torch.device]] = None) -> Union[str, torch.device]:
    """Get the torch device.

    If no device is passed the default device for your system is used.
    Else it will be checked if the device you have passed is supported.

    Args:
        device: The input device. By default, selects the best available device supports.

    Returns:
        The device.
    """
    if device is None or device == "auto":
        device = _get_default_device()
    else:
        try:
            requested_type = device_type(device)
        except (RuntimeError, TypeError) as e:
            raise RuntimeError(
                f"Unsupported device: '{device}'. Please choose from 'cpu', 'cuda', or 'mps'."
            ) from e

        if requested_type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("PyTorch CUDA backend is not available.")
        elif requested_type == "mps":
            if not (torch.backends.mps.is_available() and torch.backends.mps.is_built()):
                raise RuntimeError("PyTorch MPS backend is not available or is not built correctly.")
        elif requested_type == "cpu":
            pass  # cpu is always available
        else:
            raise RuntimeError(f"Unsupported device: '{device}'. Please choose from 'cpu', 'cuda', or 'mps'.")

    _configure_mps_memory(device)
    return device


# The compute capability that runs bfloat16 natively. Gated on this and not on
# 'torch.cuda.is_bf16_supported', whose default counts emulation and reports bf16 on Volta.
BF16_MIN_CAPABILITY = (8, 0)


def training_autocast_dtype(device: Optional[Union[str, torch.device]] = None) -> Optional[torch.dtype]:
    """The dtype that training runs in on a device.

    Training runs in bfloat16 or fp32, never float16: float16 needs loss scaling and still overflows
    in the decoder convolutions on GPUs that accumulate it in half precision.

    Args:
        device: The device the forward pass runs on. Defaults to the best available one.

    Returns:
        bfloat16 where the device runs it natively, or None where training stays in fp32.
    """
    device = torch.device(get_device() if device is None else device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability(device) >= BF16_MIN_CAPABILITY else None


def get_embedding_function(model_type: str) -> callable:
    """Get the precompute-embeddings function for the model family of `model_type`.

    Dispatches across the three families: VFM (DINO / UNI) encoders, SAM2 ('hvit_*') and SAM1 ('vit_*').
    All returned functions share the interface (predictor, input_, save_path, ndim, tile_shape, halo,
    verbose, lazy_loading, pbar_init, pbar_update).

    Args:
        model_type: The model name, e.g. 'vit_b_lm', 'hvit_t' or 'vit_b_dinov2'.

    Returns:
        The matching `precompute_image_embeddings` / `precompute_vfm_embeddings` function.

    Raises:
        ValueError: If `model_type` does not belong to any supported model family.
    """
    from .models.vfm import is_vfm_model, get_vfm_model_names
    from .v2.util import SUPPORTED_MODELS as sam2_backbones

    if is_vfm_model(model_type):
        from .models.vfm import precompute_vfm_embeddings
        return precompute_vfm_embeddings

    # Finetuned names keep their backbone prefix ('vit_b_lm' -> 'vit_b', 'hvit_t_cells' -> 'hvit_t').
    if isinstance(model_type, str) and model_type[:6] in sam2_backbones:
        from .v2.util import precompute_image_embeddings
        return precompute_image_embeddings
    if isinstance(model_type, str) and model_type[:5] in SAM1_MODEL_TYPES:
        from .v1.util import precompute_image_embeddings
        return precompute_image_embeddings

    raise ValueError(
        f"Invalid model_type: '{model_type}'. Expected a SAM1 model (backbone one of {list(SAM1_MODEL_TYPES)}), "
        f"a SAM2 model (backbone one of {sam2_backbones}) or a VFM encoder (one of {list(get_vfm_model_names())}). "
        "Finetuned models keep their backbone prefix, e.g. 'vit_b_lm' or 'hvit_t_cells'. "
        "Run 'micro_sam info' to list all available models."
    )


def compute_embeddings_with_default_tiling(
    predictor,
    image: np.ndarray,
    ndim: int,
    model_type: str,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
) -> ImageEmbeddings:
    """Compute the embeddings of an image with the tiling of the annotation tools.

    The headless classifier functions use this function, so that their features match those of the GUI.

    Args:
        predictor: The predictor used to compute the embeddings.
        image: The image, prepared with `prepare_annotation_image`.
        ndim: The number of spatial dimensions of the image.
        model_type: The model name of `predictor`, see `get_embedding_function`.
        tile_shape: The in-plane tile shape, see `v2.util.resolve_default_tiling`.
        halo: The in-plane overlap of the tiles, see `v2.util.resolve_default_tiling`.

    Returns:
        The image embeddings.
    """
    from .v2.util import resolve_default_tiling, SUPPORTED_MODELS as sam2_backbones

    tile_shape, halo = resolve_default_tiling(image.shape[:ndim], tile_shape, halo)
    if ndim == 3 and tile_shape is not None and isinstance(model_type, str) and model_type[:6] in sam2_backbones:
        tile_shape = (image.shape[0], *tile_shape)
        halo = (0, *halo)
    compute_embeddings = get_embedding_function(model_type)
    return compute_embeddings(predictor, image, verbose=False, ndim=ndim, tile_shape=tile_shape, halo=halo)


# TODO: refactor this once we decide which models to support.
# (Likely only SAM2 models)
def _get_sam_model(model_type, ndim, device, checkpoint_path, decoder_path, use_cli):
    """Build the predictor for a model name, dispatching across the VFM, SAM2 and SAM1 families.

    This lives here rather than next to the annotator state that first needed it, so that the CLI and
    the automatic-segmentation entry points can load a model without importing napari and the Qt
    widgets. Every family is imported inside its own branch, so loading a SAM2 model does not pull in
    SAM1 or the training stack either.
    """
    from .models.vfm import is_vfm_model, get_vfm_model
    if is_vfm_model(model_type):  # VFM encoders (DINO / UNI) for the classification tools.
        encoder = get_vfm_model(model_type, device=device, checkpoint_path=checkpoint_path)
        return encoder, {}

    if model_type.startswith("hvit"):  # i.e. SAM2 models.
        from .v2.util import get_sam2_image_predictor, get_sam2_model

        # 'device=None' lets 'get_sam2_model' auto-detect the best device (cuda > mps > cpu);
        # an explicit device (e.g. from the '--device' CLI argument) is forwarded and honored.
        if ndim == 2:  # Get the SAM2 model and prepare the image predictor.
            model = get_sam2_model(
                model_type=model_type, input_type="images", device=device, checkpoint_path=checkpoint_path
            )
            # Use the shared resize-longest predictor, which takes the model type, name and hash of the model.
            predictor = get_sam2_image_predictor(model)
        elif ndim == 3:  # Get SAM2 video predictor
            predictor = get_sam2_model(
                model_type=model_type, input_type="videos", device=device, checkpoint_path=checkpoint_path
            )
        else:
            raise ValueError
        state = {}

    else:
        from .v1.util import get_sam_model

        def progress_bar_factory(model_type):
            pbar = tqdm(desc=f"Downloading '{model_type}'. This may take a while")
            return pbar

        predictor, state = get_sam_model(
            device=device, model_type=model_type,
            checkpoint_path=checkpoint_path, decoder_path=decoder_path, return_state=True,
            progress_bar_factory=None if use_cli else progress_bar_factory,
        )

    return predictor, state


def _available_devices():
    """List the devices that can be selected explicitly, e.g. in the annotator's device dropdown.

    Every visible GPU is listed by its index when there is more than one, so that a multi-GPU user can
    choose which GPU to run on. Using all of them is what the annotator's 'auto' entry does.
    """
    available_devices = []
    for i in ["cuda", "mps", "cpu"]:
        try:
            device = get_device(i)
        except RuntimeError:
            continue

        if device == "cuda" and torch.cuda.device_count() > 1:
            available_devices.extend(f"cuda:{index}" for index in range(torch.cuda.device_count()))
        else:
            available_devices.append(device)
    return available_devices


# We write a custom unpickler that skips objects that cannot be found instead of
# throwing an AttributeError or ModueNotFoundError.
# NOTE: since we just want to unpickle the model to load its weights these errors don't matter.
# See also https://stackoverflow.com/questions/27732354/unable-to-load-files-using-pickle-and-multiple-modules
class _MissingObject:
    """A placeholder for an object whose class cannot be imported. It takes any arguments and state."""

    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (AttributeError, ModuleNotFoundError) as e:
            warnings.warn(f"Did not find {module}:{name} and will skip it, due to error {e}")
            return type(name, (_MissingObject,), {"__module__": module})


def _compute_hash(path, chunk_size=8192):
    hash_obj = xxhash.xxh128()
    with open(path, "rb") as f:
        chunk = f.read(chunk_size)
        while chunk:
            hash_obj.update(chunk)
            chunk = f.read(chunk_size)
    hash_val = hash_obj.hexdigest()
    return f"xxh128:{hash_val}"


def load_checkpoint(checkpoint_path: Union[str, os.PathLike], map_location: Any = "cpu") -> Any:
    """Load a checkpoint, and skip the objects whose class cannot be imported.

    A torch_em training checkpoint also holds the settings of the data loaders, for example the
    transforms. A transform that the training script defined itself cannot be imported elsewhere.
    The weights do not need these objects, so they are skipped with a warning.

    Args:
        checkpoint_path: The path to the checkpoint.
        map_location: Where to map the tensors to. By default the CPU.

    Returns:
        The content of the checkpoint.
    """
    # A copy of the pickle module with the tolerant unpickler, so the pickle module itself stays unchanged.
    skip_missing_pickle = types.ModuleType("skip_missing_pickle")
    skip_missing_pickle.__dict__.update(pickle.__dict__)
    skip_missing_pickle.Unpickler = _CustomUnpickler
    return torch.load(checkpoint_path, map_location=map_location, pickle_module=skip_missing_pickle, weights_only=False)


# Load the state from a checkpoint.
# The checkpoint can either contain a sam encoder state
# or it can be a checkpoint for model finetuning.
def _load_checkpoint(checkpoint_path):
    state = load_checkpoint(checkpoint_path)
    if "model_state" in state:
        # Copy the model weights from torch_em's training format.
        model_state = state["model_state"]
        sam_prefix = "sam."
        model_state = OrderedDict(
            [(k[len(sam_prefix):] if k.startswith(sam_prefix) else k, v) for k, v in model_state.items()]
        )
    else:
        model_state = state

    return state, model_state


#
# Functionality for precomputing image embeddings.
#


def _ensure_rgb(image):
    """Map a 2D or channel-last image to a 3-channel (H, W, 3) array without normalizing."""
    # A lazy array, e.g. a zarr or h5py dataset, does not support indexing with None.
    image = np.asarray(image)
    ndim = image.ndim
    n_channels = 1 if ndim == 2 else image.shape[-1]

    if ndim == 2:  # Grayscale image -> replicate channels.
        image = np.concatenate([image[..., None]] * 3, axis=-1)
    elif ndim == 3 and n_channels == 1:  # Grayscale image -> replicate channels.
        image = np.concatenate([image] * 3, axis=-1)
    elif ndim == 3 and n_channels == 2:  # Two channels -> add a zero channel.
        zero_channel = np.zeros(image.shape[:2] + (1,), dtype=image.dtype)
        image = np.concatenate([image, zero_channel], axis=-1)
    elif ndim == 3 and n_channels == 3:  # RGB input -> do nothing.
        pass
    elif ndim == 3 and n_channels > 3:  # More than three channels -> select first three.
        warnings.warn(f"You provided an input with {n_channels} channels. Only the first three will be used.")
        image = image[..., :3]
    else:
        raise ValueError(
            f"Invalid input dimensionality {ndim}. Expect either a 2D input (=grayscale image) "
            "or a 3D input (= image with channels)."
        )

    assert image.ndim == 3 and image.shape[-1] == 3
    return image


def _to_image(image):
    # Map to three channels, then normalize per channel and bring it to uint8.
    input_ = _ensure_rgb(image).astype("float32")
    input_ -= input_.min(axis=(0, 1))[None, None]
    input_ /= (input_.max(axis=(0, 1))[None, None] + 1e-7)
    input_ = (input_ * 255).astype("uint8")

    # Explicitly return a numpy array for compatibility with torchvision
    # because the input_ array could be something like dask array.
    return np.array(input_)


# The zarr format used when writing new on-disk embedding caches. Reading auto-detects the format,
# so existing caches (v2 or v3) still load. This only controls newly created containers.
EMBEDDING_ZARR_FORMAT = 3
# Compression codec for on-disk embeddings. blosc (byte-shuffle + lz4) is the fastest to read and write
# and the smallest for float32 features. It is also z5py's default, so this just pins it explicitly.
EMBEDDING_COMPRESSION = "blosc"
# The size of the blocks that are read from the input to hash it for the data signature.
DATA_SIGNATURE_BLOCK_SIZE = 64 * 1024**2
# A chunked input is read in blocks of full chunks, which can be larger. This is the upper bound for them.
DATA_SIGNATURE_MAX_BLOCK_SIZE = 1024**3


def _open_embeddings(save_path, mode="a"):
    """Open the container for image embeddings.

    On-disk embeddings use z5py, whose C++ core reads and writes zarr much faster than zarr-python.
    Reading auto-detects the zarr format, so existing caches (v2 and v3) still load; new caches use
    the format given by ``EMBEDDING_ZARR_FORMAT``. In-memory embeddings (``save_path=None``) use an
    in-memory zarr group, which z5py does not support.
    """
    if save_path is None:
        return zarr.group()
    save_path = str(save_path)
    # Unlike zarr-python, z5py cannot open an existing directory that has no zarr metadata
    # (e.g. an empty folder left by a previous run). When appending, write the group metadata
    # for the pinned format first so the container opens as an empty group, as zarr-python did.
    if mode == "a" and os.path.isdir(save_path):
        has_metadata = any(
            os.path.exists(os.path.join(save_path, name)) for name in (".zgroup", ".zarray", "zarr.json")
        )
        if not has_metadata:
            if EMBEDDING_ZARR_FORMAT == 2:
                meta_name, meta = ".zgroup", {"zarr_format": 2}
            else:
                meta_name, meta = "zarr.json", {"zarr_format": 3, "node_type": "group", "attributes": {}}
            with open(os.path.join(save_path, meta_name), "w") as f:
                json.dump(meta, f)
    return z5py.ZarrFile(save_path, mode=mode, zarr_format=EMBEDDING_ZARR_FORMAT)


def _create_dataset_with_data(group, name, data, chunks=None):
    if chunks is None:
        chunks = data.shape
    # z5py exposes the h5py-style create_dataset for both zarr v2 and v3.
    if isinstance(group, z5py.Group):
        return group.create_dataset(name, data=data, shape=data.shape, chunks=chunks, compression=EMBEDDING_COMPRESSION)
    # In-memory zarr group (only used when no save_path is given).
    zarr_major_version = int(zarr.__version__.split(".")[0])
    if zarr_major_version == 2:
        ds = group.create_dataset(name, data=data, shape=data.shape, chunks=chunks)
    elif zarr_major_version == 3:
        ds = group.create_array(name, shape=data.shape, chunks=chunks, dtype=data.dtype)
        ds[:] = data
    else:
        raise RuntimeError(f"Unsupported zarr version: {zarr_major_version}")
    return ds


def _create_dataset_without_data(group, name, shape, dtype, chunks):
    if isinstance(group, z5py.Group):
        return group.create_dataset(name, shape=shape, dtype=dtype, chunks=chunks, compression=EMBEDDING_COMPRESSION)
    # In-memory zarr group (only used when no save_path is given).
    zarr_major_version = int(zarr.__version__.split(".")[0])
    if zarr_major_version == 2:
        ds = group.create_dataset(name, shape=shape, dtype=dtype, chunks=chunks)
    elif zarr_major_version == 3:
        ds = group.create_array(name, shape=shape, chunks=chunks, dtype=dtype)
    else:
        raise RuntimeError(f"Unsupported zarr version: {zarr_major_version}")
    return ds


def _compute_data_signature(input_, update_progress=None):
    # Hash the input in blocks along the leading axis, so a lazy input (dask / zarr / h5py) is never
    # materialized as a whole. The digest is unchanged: it is the same byte stream, fed in parts.
    shape = tuple(getattr(input_, "shape", ()))
    itemsize = getattr(getattr(input_, "dtype", None), "itemsize", None)
    signature = hashlib.sha1()
    if len(shape) == 0 or itemsize is None:
        signature.update(np.asarray(input_).tobytes())
        return signature.hexdigest()

    bytes_per_slice = itemsize * int(np.prod(shape[1:], dtype="int64"))
    block = max(1, DATA_SIGNATURE_BLOCK_SIZE // max(bytes_per_slice, 1))
    # A chunked input decodes each chunk that a block touches. Blocks of full chunks decode each chunk once.
    chunks = getattr(input_, "chunks", None)
    if chunks and isinstance(chunks[0], Integral) and chunks[0] > 0:
        aligned_block = max(block - block % chunks[0], chunks[0])
        if aligned_block * bytes_per_slice <= DATA_SIGNATURE_MAX_BLOCK_SIZE:
            block = aligned_block
    for start in range(0, shape[0], block):
        data = np.ascontiguousarray(input_[start:start + block])
        signature.update(data)
        if update_progress is not None:
            update_progress(len(data))
    return signature.hexdigest()


def _get_model_weights_id(predictor):
    """Identify the weights loaded by a predictor or encoder."""
    return getattr(predictor, "_hash", None) or getattr(predictor, "checkpoint_path", None)


# Create all metadata that is stored along with the embeddings.
def _get_embedding_signature(input_, predictor, tile_shape, halo, data_signature=None):
    if data_signature is None:
        data_signature = _compute_data_signature(input_)

    signature = {
        "data_signature": data_signature,
        "tile_shape": tile_shape if tile_shape is None else list(tile_shape),
        "halo": halo if halo is None else list(halo),
        "model_type": predictor.model_type,
        "model_name": predictor.model_name,
        "micro_sam_version": __version__,
        "model_hash": getattr(predictor, "_hash", None),
    }
    # The data signature is the digest of the bytes, so it does not change with the shape or the dtype.
    # Axes of size one are left out: an image with the shape (Y, X, 1) has the same embeddings as (Y, X).
    if input_ is not None:
        signature["data_shape"] = [int(size) for size in input_.shape if size != 1]
        signature["data_dtype"] = str(input_.dtype)
    return signature


def _channels_to_rgb(image: np.ndarray) -> np.ndarray:
    """Map a 2D image's trailing channel axis to exactly 3 channels.

    A single channel is replicated, two channels are padded with a zero channel, three channels are
    left as-is, and more than three channels are reduced to the first three (with a warning).
    """
    n_channels = image.shape[-1]
    if n_channels == 3:
        return image
    if n_channels == 1:
        return np.concatenate([image] * 3, axis=-1)
    if n_channels == 2:
        zero_channel = np.zeros(image.shape[:-1] + (1,), dtype=image.dtype)
        return np.concatenate([image, zero_channel], axis=-1)
    warnings.warn(f"You provided an input with {n_channels} channels. Only the first three will be used.")
    return image[..., :3]


def match_image_shape(labels: np.ndarray, image_shape: Tuple[int, ...]) -> np.ndarray:
    """Bring a label image, such as a segmentation or annotations, to the shape of a prepared image.

    `prepare_annotation_image` squeezes singleton axes from the image, so the labels lose the same
    singleton axes. Any other difference in shape is an error.

    Args:
        labels: The label image.
        image_shape: The spatial shape of the prepared image.

    Returns:
        The label image in the shape of the image.

    Raises:
        ValueError: If the shapes differ in more than singleton axes.
    """
    labels = np.asarray(labels)
    image_shape = tuple(image_shape)
    if labels.shape == image_shape:
        return labels
    if np.squeeze(labels).shape != tuple(size for size in image_shape if size != 1):
        raise ValueError(f"The labels of shape {labels.shape} do not match the image of shape {image_shape}.")
    return labels.reshape(image_shape)


def load_mask(
    mask_path: Optional[Union[str, os.PathLike, np.ndarray]],
    spatial_shape: Tuple[int, ...],
    mask_key: Optional[str] = None,
    selection: Optional[ResolvedSelection] = None,
) -> Optional[np.ndarray]:
    """Load a foreground mask for automatic segmentation and bring it to the shape of the image.

    Args:
        mask_path: The filepath to the mask, or the mask as an array. Non-zero values are foreground.
        spatial_shape: The spatial shape of the prepared image, see `prepare_annotation_image`.
        mask_key: The key for opening the mask with `elf.io.open_file`.
        selection: The resolved selection of the image, see `load_aligned_data`.

    Returns:
        The mask as a boolean array with the spatial shape, or None if `mask_path` is None.

    Raises:
        ValueError: If the shape of the mask differs from the spatial shape in more than singleton axes.
    """
    if mask_path is None:
        return None
    if isinstance(mask_path, (str, os.PathLike)):
        mask = load_aligned_data(mask_path, mask_key, selection)
    else:
        mask = mask_path
    try:
        mask = match_image_shape(mask, spatial_shape)
    except ValueError:
        raise ValueError(
            f"The mask of shape {np.shape(mask)} does not match the image of shape {tuple(spatial_shape)}."
        ) from None
    return mask.astype(bool, copy=False)


def get_mask_signature(mask: Optional[np.ndarray]) -> Optional[str]:
    """The signature of a foreground mask for the embedding and prediction caches. None without a mask."""
    return None if mask is None else _compute_data_signature(np.asarray(mask, dtype=bool))


def get_blocks_in_mask(mask: np.ndarray, blocking, halo: Tuple[int, ...], prefix: Tuple = ()) -> List[int]:
    """Get the ids of the blocks whose outer block, i.e. the block with its halo, contains mask foreground.

    Args:
        mask: The foreground mask.
        blocking: The blocking, a `bioimage_cpp.utils.Blocking`. It covers the trailing axes of the mask.
        halo: The halo of the blocks.
        prefix: The index for the leading mask axes that the blocking does not cover,
            for example `(z,)` for one slice of a volume or `(slice(None),)` for all slices.

    Returns:
        The sorted block ids.
    """
    def in_mask(block_id):
        outer = blocking.get_block_with_halo(block_id, list(halo)).outer_block
        bb = tuple(prefix) + tuple(slice(begin, end) for begin, end in zip(outer.begin, outer.end))
        return bool(np.any(mask[bb]))

    return [block_id for block_id in range(blocking.number_of_blocks) if in_mask(block_id)]


def apply_mask(segmentation: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    """Set the segmentation to zero outside of the mask, in place. The segmentation is unchanged without a mask."""
    if mask is not None:
        segmentation[~mask] = 0
    return segmentation


def _get_mask_paths(input_paths: List[str], mask_paths, mask_pattern: Optional[str] = None) -> List[Optional[str]]:
    """Get one mask path per input, see `micro_sam._io.get_input_paths`. The masks are paired with the inputs in order.

    Returns None for each input if no mask paths are given. Raises a ValueError if the numbers do not match.
    """
    if not mask_paths:
        return [None] * len(input_paths)
    mask_paths = get_input_paths(mask_paths, mask_pattern)
    if len(mask_paths) != len(input_paths):
        raise ValueError(f"The number of inputs ({len(input_paths)}) and masks ({len(mask_paths)}) must match.")
    return mask_paths


def prepare_annotation_image(image: np.ndarray, ndim: Optional[int] = None) -> Tuple[np.ndarray, int, bool]:
    """Normalize an image for annotation: squeeze singletons and map 2D channels to RGB.

    Singleton axes (commonly exposed by formats like CZI) are squeezed out across all axes.
    For a 2D image, the trailing channel axis is mapped to 3 channels: a 2-channel input is
    padded with a zero channel and a 4-channel input is reduced to the first three (with a
    warning). A 3D volume with a channel axis (3D+C) gets the same mapping on a trailing channel axis.

    Args:
        image: The input image data.
        ndim: Optional override for the spatial dimensionality (2 or 3). A single-slice ``(1, H, W)``
            volume keeps its z axis when ``3`` is passed. With ``None`` (the default)
            the dimensionality is auto-detected from the shape (a trailing axis of size 3 -> RGB 2D,
            of size 2 or 4 -> channels mapped to RGB 2D, otherwise a 3D volume). With ``2`` a 3D array
            is read as a 2D multi-channel image, taking the smallest axis as the channel axis (so a
            channels-first ``(C, H, W)`` array also works) and mapping the channels to RGB. With ``3``
            a 3D array is read as a ``(Z, H, W)`` volume, and a 4D array as a volume with a channel
            axis of size 2 to 4 at position 3, 1 or 0 (checked in that order), moved to the trailing
            position. A 4D array with a trailing axis of size 2 to 4 is auto-detected as such a volume.

    Returns:
        A tuple of the normalized image, its spatial dimensionality (2 or 3), and whether
        it has a trailing RGB channel axis. An image that needs no change is returned as it is,
        so a lazy array, e.g. a zarr array, is not loaded into memory.

    Raises:
        ValueError: If the (overridden) dimensionality cannot be applied to the image shape, or the
            squeezed image is neither a 2D image nor a grayscale 3D volume.
    """
    if ndim not in (None, 2, 3):
        raise ValueError(f"Invalid ndim override: {ndim}. Expected None, 2 or 3.")

    input_ndim = image.ndim
    if 1 in image.shape:
        image = np.squeeze(image)

    # Forced 2D: read a 3D array as a 2D multi-channel image. The channel axis is taken to be the
    # smallest axis (so both channels-first (C, H, W) and channels-last (H, W, C) work); it is moved
    # to the trailing position and mapped to 3 channels.
    if ndim == 2:
        if image.ndim == 2:
            return image, 2, False
        if image.ndim == 3:
            channel_axis = int(np.argmin(image.shape))
            if channel_axis != image.ndim - 1:
                image = np.moveaxis(image, channel_axis, -1)
            return _channels_to_rgb(image), 2, True
        raise ValueError(f"Cannot interpret shape {image.shape} as a 2D image.")

    # Forced 3D: read a 3D array as a (Z, H, W) volume, and a 4D array as a volume with a channel axis.
    if ndim == 3:
        if image.ndim == 3:
            return image, 3, False
        # A single-slice volume squeezes down to one plane; put the z axis back rather than reject
        # it. A genuinely 2d input still raises: asking for a volume and passing a plane is an error.
        if image.ndim == 2 and input_ndim == 3:
            return image[None], 3, False
        if image.ndim == 4:
            # Channels-last (Z, H, W, C), channels-second (Z, C, H, W) or channels-first (C, Z, H, W).
            channel_axis = next((axis for axis in (3, 1, 0) if image.shape[axis] in (2, 3, 4)), None)
            if channel_axis is not None:
                if channel_axis != image.ndim - 1:
                    image = np.moveaxis(image, channel_axis, -1)
                return _channels_to_rgb(image), 3, True
        raise ValueError(f"Cannot interpret shape {image.shape} as a 3D volume.")

    # Auto-detect. A 4D array with a trailing axis of size 2, 3 or 4 is a volume with channels
    # (Z, H, W, C). Any other 4D array may be a volumetric time series (T, Z, H, W), which is not supported.
    if image.ndim == 4:
        if image.shape[-1] in (2, 3, 4):
            return _channels_to_rgb(image), 3, True
        raise ValueError(
            f"Invalid image shape: {image.shape}. Expected 2D or 3D image data (3D+t is not supported). "
            "Pass ndim=3 for a volume with a non-trailing channel axis."
        )

    # 2D image with a 2- or 4-channel trailing axis: map it to 3 channels. A trailing axis of any
    # other size is left alone, so a size-3 axis stays RGB and anything else is treated as a volume.
    if image.ndim == 3 and image.shape[-1] in (2, 4):
        image = _channels_to_rgb(image)

    # Map the (possibly normalized) shape to a spatial dimensionality and rgb flag.
    if image.ndim == 2:
        return image, 2, False
    elif image.ndim == 3:
        if image.shape[-1] == 3:
            return image, 2, True
        return image, 3, False
    raise ValueError(f"Invalid image shape: {image.shape}. Expected 2D or 3D image data.")


def read_cached_tiling(embedding_path: Optional[Union[str, os.PathLike]]) -> Optional[Tuple]:
    """Read the tiling that cached embeddings were computed with.

    The tiling is part of the embedding signature, so embeddings computed with a different tiling
    than the one requested are discarded and recomputed. Reading it back lets the annotation tools
    reuse an existing cache instead of recomputing it just because their default tiling differs from
    the one it was computed with (see `micro_sam.v2.util.resolve_default_tiling`).

    Args:
        embedding_path: The filepath of the cached embeddings. May also be None or already loaded
            embeddings, in which case there is nothing to read.

    Returns:
        The in-plane (tile_shape, halo) of the cached embeddings, where a tile shape of None means
        they were computed without tiling. None if `embedding_path` holds no embeddings (yet).
    """
    if not isinstance(embedding_path, (str, os.PathLike)) or not os.path.exists(embedding_path):
        return None

    try:
        f = _open_embeddings(embedding_path, mode="r")
    except (OSError, RuntimeError):  # Not a readable container, e.g. an empty folder from a failed run.
        return None

    try:
        # 'tile_shape' is only written once the embeddings are complete, so a partial cache (which
        # will be recomputed anyway) does not advertise a tiling.
        if "tile_shape" not in f.attrs:
            return None
        tile_shape, halo = f.attrs["tile_shape"], f.attrs.get("halo")
    finally:
        getattr(f, "file", f).close()

    return (
        None if tile_shape is None else tuple(tile_shape),
        None if halo is None else tuple(halo),
    )


# Note: the input size and orginal size are different if embeddings are tiled or not.
# That's why we do not include them in the main signature that is being checked
# (_get_embedding_signature), but just add it for serialization here.
def _write_embedding_signature(
    f, input_, predictor, tile_shape, halo, input_size, original_size, data_signature=None,
):
    signature = _get_embedding_signature(input_, predictor, tile_shape, halo, data_signature=data_signature)
    signature.update({"input_size": input_size, "original_size": original_size})
    for key, val in signature.items():
        f.attrs[key] = val


def _progress_bar(*args, disable=False, **kwargs):
    # A disabled napari progress bar is never removed from napari's activity dock: its 'close' returns
    # early when the bar is disabled. So we use a plain tqdm progress bar when the bar is disabled.
    if disable:
        return _std_tqdm(*args, disable=True, **kwargs)
    return tqdm(*args, **kwargs)


def _aligned_chunk(block: int, size: int, limit: int) -> int:
    """Get the chunk length for an axis that parallel writers fill in blocks of the length `block`.

    Each block must cover full chunks, so that two writers never share a chunk. The chunk is thus a divisor of
    the block. It is also not larger than the axis: a container clips a larger chunk, and the block is then
    no multiple of the clipped chunk. The functions `check_tile_shape` and `check_block_shape` in
    `micro_sam.v2.util` ensure that a divisor of a suitable size exists.

    Args:
        block: The length of the blocks along the axis. It can be larger than the axis.
        size: The length of the axis.
        limit: The maximal chunk length.

    Returns:
        The largest divisor of the block that is not larger than the axis and the limit.
    """
    return max(divisor for divisor in range(1, min(block, size, limit) + 1) if block % divisor == 0)


# Helper function for optional external progress bars.
def handle_pbar(verbose, pbar_init, pbar_update):
    """@private"""

    # Noop to provide dummy functions.
    def noop(*args):
        pass

    # External callbacks are used whenever they are given. 'verbose' only decides whether the function
    # creates its own progress bar. A caller that passes callbacks wants the progress, and the callbacks of
    # the annotation tools also check for a cancelled job.
    if pbar_init is not None:
        assert pbar_update is not None
        pbar = None
        pbar_close = noop

    elif verbose:  # we are verbose and don't have an external progress bar.
        assert pbar_update is None  # avoid inconsistent state of callbacks

        # Create our own progress bar and callbacks
        pbar = tqdm()

        def pbar_init(total, description):
            pbar.total = total
            pbar.set_description(description)

        def pbar_update(update):
            pbar.update(update)

        def pbar_close():
            pbar.close()

    else:  # we are not verbose, do nothing
        pbar = None
        pbar_init, pbar_update, pbar_close = noop, noop, noop

    return pbar, pbar_init, pbar_update, pbar_close


#
# Misc functionality
#


def compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Compute the intersection over union of two masks.

    Args:
        mask1: The first mask.
        mask2: The second mask.

    Returns:
        The intersection over union of the two masks.
    """
    overlap = np.logical_and(mask1 == 1, mask2 == 1).sum()
    union = np.logical_or(mask1 == 1, mask2 == 1).sum()
    eps = 1e-7
    iou = float(overlap) / (float(union) + eps)
    return iou


def get_centers_and_bounding_boxes(
    segmentation: np.ndarray, mode: str = "v"
) -> Tuple[Dict[int, np.ndarray], Dict[int, tuple]]:
    """Returns the center coordinates of the foreground instances in the ground-truth.

    Args:
        segmentation: The segmentation.
        mode: Determines the functionality used for computing the centers.
            If 'v', the point of maximal distance to the object boundary is used as center.
            This center is guaranteed to lie inside the object, also for concave shapes.
            If 'p' the object's centroids computed by skimage are used.

    Returns:
        A dictionary that maps object ids to the corresponding centroid.
        A dictionary that maps object_ids to the corresponding bounding box.
    """
    assert mode in ["p", "v"], "Choose either 'p' for regionprops centroids or 'v' for distance-based centers"

    properties = regionprops(segmentation)

    if mode == "p":
        center_coordinates = {prop.label: prop.centroid for prop in properties}
    elif mode == "v":
        # Use the point of maximal distance to the object boundary as the center.
        # In contrast to the centroid, this point is guaranteed to lie inside the object,
        # also for concave shapes. This replaces vigra.filters.eccentricityCenters.
        # Compute the boundaries and a single distance transform for the whole
        # segmentation, instead of one distance transform per object.
        ndim = segmentation.ndim
        # Pad so objects touching the image border also get a boundary there,
        # matching a per-object padded distance transform.
        padded = np.pad(segmentation, 1)
        boundaries = find_boundaries(padded, mode="inner")
        distances = distance_transform(boundaries == 0)

        center_coordinates = {}
        for prop in properties:
            bbox = prop.bbox
            # Slice the global distance field to this object's bbox (shifted by the
            # pad of 1) and restrict the argmax to the object's own pixels.
            region = distances[tuple(slice(b + 1, e + 1) for b, e in zip(bbox[:ndim], bbox[ndim:]))]
            masked = np.where(prop.image, region, -1.0)
            center_local = np.unravel_index(int(np.argmax(masked)), masked.shape)
            center_coordinates[prop.label] = tuple(int(c + o) for c, o in zip(center_local, bbox[:ndim]))

    bbox_coordinates = {prop.label: prop.bbox for prop in properties}

    assert len(bbox_coordinates) == len(center_coordinates), f"{len(bbox_coordinates)}, {len(center_coordinates)}"
    return center_coordinates, bbox_coordinates


def load_input(
    input_path: Union[str, os.PathLike, np.ndarray],
    key: Optional[str] = None,
    selection: Optional[Union[Selection, ResolvedSelection]] = None,
    ndim: Optional[int] = None,
    allow_time: bool = False,
    lazy_loading: bool = False,
) -> Tuple[np.ndarray, int, bool, Optional[ResolvedSelection]]:
    """Load an image and prepare it for a segmentation or annotation, see `prepare_annotation_image`.

    An ome-zarr image gives its axes: the dimensionality and the channel axis are not derived from the shape.

    Args:
        input_path: The filepath to the image data, see `load_image_data`, or the image data.
        key: The key of the image data, see `load_image_data`.
        selection: The part of an ome-zarr image to load, see `load_image_data`.
        ndim: The number of spatial dimensions (2 or 3). By default it is the number of space axes with more than
            one pixel for an ome-zarr image. For any other input it is derived from the shape.
        allow_time: Whether the data can have several time points. The dimensionality of a time series
            is derived from the shape.
        lazy_loading: Whether to lazily load the data, see `load_image_data`.
            The data of an ome-zarr image is always loaded into memory.

    Returns:
        The prepared image.
        Its spatial dimensionality (2 or 3).
        Whether it has a trailing RGB channel axis.
        The resolved selection of an ome-zarr image, see `micro_sam._io.resolve_selection`, otherwise None.

    Raises:
        ValueError: If the selection is not valid for the input, or if the selected data is not one image or volume.
    """
    resolved = resolve_selection(input_path, key, selection)
    if resolved is None:
        if not isinstance(input_path, (str, os.PathLike)):
            return (*prepare_annotation_image(input_path, ndim=ndim), None)
        image = load_image_data(input_path, key=key, lazy_loading=lazy_loading)
        return (*prepare_annotation_image(image, ndim=ndim), None)

    is_timeseries = resolved.time_extent > 1
    if is_timeseries and not allow_time:
        raise ValueError(
            f"The selected data of '{input_path}' has {resolved.time_extent} time points. "
            "Select one time point, for example with the selection 't=0'."
        )
    if resolved.n_channels > 4:
        raise ValueError(
            f"The selected data of '{input_path}' has {resolved.n_channels} channels. "
            "Select one or three channels, for example with the selection 'c=0'."
        )
    if ndim is None and not is_timeseries:
        ndim = resolved.ndim
        if ndim not in (2, 3):
            raise ValueError(
                f"The selected data of '{input_path}' has {ndim} space axes with more than one pixel. "
                "It must be a 2d image or a 3d volume."
            )
    return (*prepare_annotation_image(load_selection(resolved), ndim=ndim), resolved)


def load_aligned_data(
    path: Union[str, os.PathLike],
    key: Optional[str] = None,
    selection: Optional[ResolvedSelection] = None,
    is_segmentation: bool = False,
) -> np.ndarray:
    """Load a mask or segmentation that belongs to an image.

    Args:
        path: The filepath to the mask or segmentation.
        key: The key of the data, see `load_image_data`.
        selection: The resolved selection of the image, see `load_input`. Data in an ome-zarr file is loaded
            with the same selection, without the channel axis. Any other data is loaded in full:
            it must have the shape of the selected image.
        is_segmentation: Whether the data is a segmentation, see `load_image_data`.

    Returns:
        The mask or segmentation.
    """
    label_selection = None if selection is None else selection.label_selection()
    if label_selection:
        singleton_axes = [axis for axis in selection.label_axes if selection.size(axis) == 1]
        resolved = resolve_selection(
            path, key, label_selection, is_segmentation=is_segmentation, strict=False, singleton_axes=singleton_axes,
        )
        # The key of the image can give its scale level. The data is then loaded at this level,
        # unless its own key gives the level or its highest resolution has the size of the image.
        if resolved is not None and selection.scale_index is None and resolved.scale_index is not None and any(
            resolved.size(axis) != selection.size(axis) for axis in resolved.axes if axis in selection.axes
        ):
            label_selection[SCALE_AXIS] = selection.scale_level
            resolved = resolve_selection(
                path, key, label_selection, is_segmentation=is_segmentation, singleton_axes=singleton_axes,
            )
        if resolved is not None:
            return load_selection(resolved)
    return load_image_data(path, key=key, is_segmentation=is_segmentation)


def load_timeseries(
    input_path: Union[str, os.PathLike, np.ndarray],
    key: Optional[str] = None,
    selection: Optional[Selection] = None,
) -> np.ndarray:
    """Load a 2d timeseries.

    Args:
        input_path: The filepath to the timeseries, see `load_image_data`, or the timeseries.
        key: The key of the timeseries, see `load_image_data`.
        selection: The part of an ome-zarr image to load, see `load_image_data`. It can select a range
            of time points. It must select one channel and one plane of an image with several of them.

    Returns:
        The timeseries with the axes (T, Y, X).

    Raises:
        ValueError: If the selection is not valid for the input, or if the data is not a 2d timeseries.
    """
    resolved = resolve_selection(input_path, key, selection)
    hint = ""
    if resolved is None:
        is_path = isinstance(input_path, (str, os.PathLike))
        timeseries = load_image_data(input_path, key=key) if is_path else input_path
    else:
        time_axes = [axis for axis, axis_type in zip(resolved.axes, resolved.axis_types) if axis_type == "time"]
        if len(time_axes) != 1:
            raise ValueError(f"Expected a (T, Y, X) timeseries, but '{input_path}' needs one time axis.")
        if time_axes[0] not in resolved.kept_axes:
            raise ValueError(
                f"The selection of '{input_path}' has one time point. "
                "Select a range of time points, for example with the selection 't=0:10'."
            )
        if resolved.n_channels != 1 or resolved.ndim != 2:
            raise ValueError("Expected a (T, Y, X) timeseries. Select one channel and one plane.")
        timeseries = load_selection(resolved)
        # 'load_selection' moves the channel axis to the last position.
        axes = [axis for axis in resolved.kept_axes if axis in resolved.label_axes]
        axes += [axis for axis in resolved.kept_axes if axis not in resolved.label_axes]
        # The singleton axes are removed, except for the time axis.
        timeseries = np.squeeze(timeseries, axis=tuple(
            position for position, (axis, size) in enumerate(zip(axes, timeseries.shape))
            if size == 1 and axis not in time_axes
        ))
        hint = " Select one channel and one plane, for example with the selection 'c=0' and 'z=0'."
    if timeseries.ndim != 3:
        raise ValueError(f"Expected a (T, Y, X) timeseries, but the data has the shape {timeseries.shape}.{hint}")
    return timeseries


def load_image_data(
    path: str, key: Optional[str] = None, lazy_loading: bool = False, is_segmentation: bool = False,
    selection: Optional[Selection] = None,
) -> np.ndarray:
    """Helper function to load image data from file.

    Args:
        path: The filepath to the image data. This can be an image file, e.g. a tif or png, a container file,
            e.g. hdf5, zarr, ome-zarr or n5, or a folder of images that is loaded as a stack.
            It can also be the URL of a remote ome-zarr file, with the protocol 's3', 'http' or 'https'.
            A whole slide image (svs, ndpi or scn) is read by pyramid level. Only RGB slides are supported.
        key: The internal filepath for container files, or a wildcard like '*.tif' for a folder of images.
            It is optional for zarr, ome-zarr and n5 data: without a key, the highest resolution of the image of an
            ome-zarr file, or the single array of a zarr or n5 file is loaded.
            For a whole slide image, it is the pyramid level: '0', the default, is the full resolution.
        lazy_loading: Whether to lazyly load data. Only supported for n5, zarr and whole slide image data.
            Without it, the full pyramid level of a whole slide image is loaded into memory.
        is_segmentation: Whether the data is a segmentation. Without a key, the single label image of an ome-zarr
            file is then loaded instead of the image, if the file has a 'labels' group.
        selection: The part of an ome-zarr image to load, see `micro_sam._selection`. It maps the name of an axis
            to an index, a slice or, for the channel axis, a list of indices. The entry 's' is the index of the
            scale level. The selected data is loaded into memory, with the channel axis at the last position.

    Returns:
        The image data.
    """
    if selection:
        if lazy_loading:
            raise ValueError("A selection loads the data into memory. It does not support lazy loading.")
        return load_selection(resolve_selection(path, key, selection, is_segmentation=is_segmentation))

    if is_container(path):
        return load_container_data(path, key, lazy_loading=lazy_loading, is_segmentation=is_segmentation)
    if is_wsi(path):
        return load_wsi_data(path, key, lazy_loading=lazy_loading)

    if key is None:
        import imageio.v3 as imageio

        image_data = imageio.imread(path)
    else:
        if lazy_loading:
            raise ValueError(f"Lazy loading is not supported for '{path}'.")
        from elf.io import open_file

        with open_file(path, mode="r") as f:
            image_data = f[key][:]

    return image_data


def object_overlaps(
    pred_masks: Union[np.ndarray, torch.Tensor],
    gt_masks: Union[np.ndarray, torch.Tensor],
    valid_roi: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Count the size of each ground-truth object, of its predicted mask, and of the overlap of the two.

    Interactive segmentation predicts one mask per prompted object. These counts score each mask against its own
    object, see `save_object_overlaps`. A segmentation that merges all masks would hide a mask where it overlaps
    with another one.

    Args:
        pred_masks: The predicted masks, one per object, with the shape (n_objects, ...).
        gt_masks: The ground-truth masks of the same objects, with the same shape.
        valid_roi: Optional mask of the annotated region, with the spatial shape of the masks.
            The predicted masks are counted only inside it.

    Returns:
        The counts, with the shape (n_objects, 3): the ground-truth size, the predicted size and the overlap.
    """
    def _flat(masks):
        masks = masks.detach() if isinstance(masks, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(masks))
        return masks.reshape(masks.shape[0], -1) > 0

    gt = _flat(gt_masks)
    pred = _flat(pred_masks).to(gt.device)
    if pred.shape != gt.shape:
        raise ValueError(f"The predicted masks {tuple(pred.shape)} and the ground truth {tuple(gt.shape)} differ.")
    if valid_roi is not None:
        pred = pred & torch.from_numpy(np.ascontiguousarray(valid_roi)).reshape(1, -1).to(gt.device)
    counts = torch.stack([gt.sum(dim=1), pred.sum(dim=1), (gt & pred).sum(dim=1)], dim=1)
    return counts.cpu().numpy().astype("int64")


def object_overlaps_path(prediction_path: Union[str, os.PathLike]) -> str:
    """Return the file with the object counts of a prediction file, see `save_object_overlaps`."""
    return f"{os.path.splitext(str(prediction_path))[0]}.objects.npy"


def save_object_overlaps(overlaps: np.ndarray, prediction_path: Union[str, os.PathLike]) -> None:
    """Save the object counts of a prediction, from `object_overlaps`, next to the prediction file.

    The file is written under a temporary name and then renamed, so that no reader sees a partial file.
    """
    path = object_overlaps_path(prediction_path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    partial_path = f"{path[:-4]}.{uuid.uuid4().hex}.partial.npy"
    np.save(partial_path, np.asarray(overlaps, dtype="int64").reshape(-1, 3))
    os.replace(partial_path, path)


def segmentation_to_one_hot(segmentation: np.ndarray, segmentation_ids: Optional[np.ndarray] = None) -> torch.Tensor:
    """Convert the segmentation to one-hot encoded masks.

    Args:
        segmentation: The segmentation.
        segmentation_ids: Optional subset of ids that will be used to subsample the masks.
            By default, computes the number of ids from the provided `segmentation` masks.

    Returns:
        The one-hot encoded masks.
    """
    masks = segmentation.copy()
    if segmentation_ids is None:
        n_ids = int(segmentation.max())

    else:
        msg = "No foreground objects were found."
        if len(segmentation_ids) == 0:  # The list should not be completely empty.
            raise RuntimeError(msg)

        if 0 in segmentation_ids:  # The list should not have 'zero' as a value.
            raise RuntimeError(msg)

        # the segmentation ids have to be sorted
        segmentation_ids = np.sort(segmentation_ids)

        # set the non selected objects to zero and relabel sequentially
        masks[~np.isin(masks, segmentation_ids)] = 0
        masks = relabel_sequential(masks)[0]
        n_ids = len(segmentation_ids)

    masks = torch.from_numpy(masks.astype("int64", copy=False))

    one_hot_shape = (n_ids + 1,) + masks.shape
    masks = masks.unsqueeze(0)  # add dimension to scatter
    masks = torch.zeros(one_hot_shape).scatter_(0, masks, 1)[1:]

    # add the extra singleton dimension to get shape NUM_OBJECTS x 1 x H x W
    masks = masks.unsqueeze(1)
    return masks


def get_block_shape(shape: Tuple[int]) -> Tuple[int]:
    """Get a suitable block shape for chunking a given shape.

    The primary use for this is determining chunk sizes for
    zarr arrays or block shapes for parallelization.

    Args:
        shape: The image or volume shape.

    Returns:
        The block shape.
    """
    ndim = len(shape)
    if ndim == 2:
        block_shape = tuple(min(bs, sh) for bs, sh in zip((1024, 1024), shape))
    elif ndim == 3:
        block_shape = tuple(min(bs, sh) for bs, sh in zip((32, 256, 256), shape))
    elif ndim == 4:  # A 3d timeseries, (T, Z, Y, X).
        block_shape = tuple(min(bs, sh) for bs, sh in zip((1, 32, 256, 256), shape))
    else:
        raise ValueError(f"Only 2, 3 or 4 dimensional shapes are supported, got {ndim}D.")

    return block_shape


def micro_sam_info(download: Optional[List[str]] = None) -> None:
    """Display μSAM information using a rich console.

    Args:
        download: Optional list of pretrained models to download by name (SAM1, SAM2 or their finetuned
            variants). E.g. ['vit_b_lm', 'hvit_t'] downloads the listed models; ['all'] downloads every
            available model.
    """
    import psutil
    import platform
    from .v1.util import models, _download_sam_model
    from .v2.util import SUPPORTED_MODELS, get_model_names, _get_checkpoint, _download_finetuned_sam2_model
    from rich import progress
    from rich.panel import Panel
    from rich.table import Table
    from rich.console import Console

    import torch
    import micro_sam

    # Open up a new console.
    console = Console()

    # The header for information CLI.
    console.print("[bold #0072B2]μSAM Information Booth[/bold #0072B2]", justify="center")
    console.print("-" * console.width)

    # μSAM version panel.
    console.print(
        Panel(f"[bold #F0E442]Version:[/bold #F0E442] {micro_sam.__version__}", title="μSAM Version", expand=True)
    )

    # The documentation link panel.
    console.print(
        Panel(
            "[bold #CC79A7]Tools documented at:[/bold #CC79A7]\n"
            "https://computational-cell-analytics.github.io/micro-sam", title="Documentation"
        )
    )

    # The publication panel.
    console.print(
        Panel(
            "[bold #E69F00]Published in Nature Methods:[/bold #E69F00]\n"
            "https://www.nature.com/articles/s41592-024-02580-4", title="Publication"
        )
    )

    # Creating a cache directory when users' run `micro_sam.info`.
    cache_dir = get_cache_directory()
    os.makedirs(cache_dir, exist_ok=True)

    # The cache directory panel.
    console.print(Panel(f"[bold #009E73]Cache Directory:[/bold #009E73]\n{cache_dir}", title="Cache Directory"))

    # SAM1 models. 'sam1_display' holds the labeled names shown in the panel (the '(v2/v3/v4)' suffixes
    # refer to the BioImageIO ModelZoo upload version, not the SAM version); 'sam1_names' holds the bare
    # names accepted by the downloader.
    bioimageio_versions = {
        "vit_l_lm": "v4", "vit_b_lm": "v4", "vit_t_lm": "v3",
        "vit_l_em_organelles": "v4", "vit_b_em_organelles": "v4", "vit_t_em_organelles": "v2",
    }
    sam1_display, sam1_names = [], []
    for model_name, model_path in models().urls.items():  # We filter out the decoder models.
        if model_name.endswith("decoder"):
            continue
        sam1_names.append(model_name)

        if "https://dl.fbaipublicfiles.com/segment_anything/" in model_path:  # Valid v1 SAM models.
            sam1_display.append(model_name)
        # The models hosted on BioImageIO. The URL does not encode the upload version.
        elif model_name in bioimageio_versions:
            sam1_display.append(f"{model_name} ({bioimageio_versions[model_name]})")
        elif model_name == "vit_t":  # MobileSAM model.
            sam1_display.append(model_name)
        else:  # Our own hosted models (in their v1 mode quite often).
            sam1_display.append(f"{model_name} (v1)")

    # SAM2 models: the base backbones plus the finetuned micro-sam models (with a registered decoder).
    sam2_base = list(SUPPORTED_MODELS)
    sam2_finetuned = list(get_model_names())
    sam2_names = sam2_base + sam2_finetuned
    sam2_display = sam2_base + [f"{name} (DEV)" for name in sam2_finetuned]

    # The available models panels (SAM1 and SAM2 shown separately to avoid confusing the BioImageIO
    # version suffixes above with the SAM version).
    console.print(Panel(f"[bold #D55E00]{chr(10).join(sam1_display)}[/bold #D55E00]", title="SAM1 Models"))
    console.print(Panel(f"[bold #D55E00]{chr(10).join(sam2_display)}[/bold #D55E00]", title="SAM2 Models"))

    # The system information table.
    total_memory = psutil.virtual_memory().total / (1024 ** 3)
    table = Table(title="System Information", show_header=True, header_style="bold #0072B2", expand=True)
    table.add_column("Property")
    table.add_column("Value", style="bold #56B4E9")
    table.add_row("System", platform.system())
    table.add_row("Node Name", platform.node())
    table.add_row("Release", platform.release())
    table.add_row("Version", platform.version())
    table.add_row("Machine", platform.machine())
    table.add_row("Processor", platform.processor())
    table.add_row("Platform", platform.platform())
    table.add_row("Python", platform.python_version())
    table.add_row("CPU Count", str(psutil.cpu_count(logical=True)))
    table.add_row("Total RAM (GB)", f"{total_memory:.2f}")
    console.print(table)

    # Accelerator / device information. This identifies the exact backend, since PyTorch exposes several
    # (NVIDIA CUDA, AMD ROCm - which also reports through the CUDA API but sets 'torch.version.hip' -,
    # Apple MPS and Intel XPU) and knowing which one (and the device name / memory) is key for debugging.
    device_lines = [f"[bold]PyTorch:[/bold] {torch.__version__}"]
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        is_rocm = getattr(torch.version, "hip", None) is not None
        device_lines.append(f"[bold]Backend:[/bold] {'ROCm (AMD)' if is_rocm else 'CUDA (NVIDIA)'}")
        device_lines.append(f"[bold]Device:[/bold] {props.name}")
        device_lines.append(f"[bold]Device count:[/bold] {torch.cuda.device_count()}")
        device_lines.append(f"[bold]GPU memory (GB):[/bold] {props.total_memory / (1024 ** 3):.2f}")
        if is_rocm:
            device_lines.append(f"[bold]HIP version:[/bold] {torch.version.hip}")
        else:
            device_lines.append(f"[bold]CUDA (torch build):[/bold] {torch.version.cuda}")
            device_lines.append(f"[bold]cuDNN:[/bold] {torch.backends.cudnn.version()}")
    elif torch.backends.mps.is_available():
        # On Apple Silicon the GPU is the SoC. Report the exact chip on a best-effort basis.
        chip = platform.processor()
        if platform.system() == "Darwin":
            try:
                import subprocess
                chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip() or chip
            except Exception:
                pass
        device_lines.append("[bold]Backend:[/bold] MPS (Apple Silicon)")
        device_lines.append(f"[bold]Device:[/bold] {chip}")
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        idx = torch.xpu.current_device()
        device_lines.append("[bold]Backend:[/bold] XPU (Intel)")
        device_lines.append(f"[bold]Device:[/bold] {torch.xpu.get_device_name(idx)}")
        device_lines.append(f"[bold]Device count:[/bold] {torch.xpu.device_count()}")
    else:
        device_lines.append("[bold]Backend:[/bold] CPU (no GPU acceleration detected)")
        gpu_warning = get_gpu_setup_warning()
        if gpu_warning is not None:
            device_lines.append(f"[bold red]Warning:[/bold red] {gpu_warning}")
    console.print(Panel("\n".join(device_lines), title="Accelerator Information"))

    # The section allowing to download models.
    # NOTE: In future, can be extended to download sample data.
    if download:
        all_names = sam1_names + sam2_names
        if any(t.lower() == "all" for t in download):  # Download every available model.
            download_list = all_names
            # Guard the bulk download (all SAM1 + SAM2 models, several GB) behind a confirmation, but
            # only when interactive so scripted '--download all' still runs unattended.
            import sys
            from rich.prompt import Confirm
            if sys.stdin.isatty() and not Confirm.ask(
                f"[yellow]This downloads all {len(download_list)} models (SAM1 + SAM2), several GB. Continue?[/]",
                console=console, default=False,
            ):
                console.print("[red]Download aborted.[/]")
                return
        else:
            download_list = list(download)
            incorrect_models = [m for m in download_list if m not in all_names]
            if incorrect_models:
                console.print(Panel("[red]Unknown model(s):[/] " + ", ".join(incorrect_models), title="Download Error"))
                return

        def _download(name):  # Dispatch to the downloader for the model's family.
            if name in sam2_finetuned:
                _download_finetuned_sam2_model(name)
            elif name in sam2_base:
                _get_checkpoint(name)
            else:
                _download_sam_model(model_type=name)

        with progress.Progress(
            progress.SpinnerColumn(),
            progress.TextColumn("[progress.description]{task.description}"),
            progress.BarColumn(bar_width=None),
            "[progress.percentage]{task.percentage:>3.0f}%",
            progress.TimeRemainingColumn(),
            console=console,
        ) as prog:
            task = prog.add_task("[green]Downloading μSAM models…", total=len(download_list))
            for model_type in download_list:
                prog.update(task, description=f"Downloading [cyan]{model_type}[/]…")
                _download(model_type)
                prog.advance(task)

        console.print(Panel("[bold green] Downloads complete![/]", title="Finished"))


#
# Functionality to convert mask predictions to an instance segmentation via non-maximum suppression.
# The functionality for computing NMS for masks is taken from CellSeg1:
# https://github.com/Nuisal/cellseg1/blob/1c027c2568b83494d2662d1fbecec9aafb478ee0/mask_nms.py
#


def _overlap_matrix(boxes):
    x1 = torch.max(boxes[:, None, 0], boxes[:, 0])
    y1 = torch.max(boxes[:, None, 1], boxes[:, 1])
    x2 = torch.min(boxes[:, None, 2], boxes[:, 2])
    y2 = torch.min(boxes[:, None, 3], boxes[:, 3])

    w = torch.clamp(x2 - x1, min=0)
    h = torch.clamp(y2 - y1, min=0)

    return (w * h) > 0


def _calculate_ious_between_pred_masks(masks, boxes, diagonal_value=1):
    n_points = masks.shape[0]
    m = torch.zeros((n_points, n_points))

    overlap_m = _overlap_matrix(boxes)

    for i in range(n_points):
        js = torch.where(overlap_m[i])[0]
        js_half = js[js > i].to(masks.device)

        if len(js_half) > 0:
            intersection = torch.logical_and(masks[i], masks[js_half]).sum(dim=(1, 2))
            union = torch.logical_or(masks[i], masks[js_half]).sum(dim=(1, 2))
            iou = torch.where(
                union > 0, intersection / union.clamp(min=1), torch.zeros_like(intersection, dtype=torch.float32)
            )
            m[i, js_half] = iou

    m = m + m.T
    m.fill_diagonal_(diagonal_value)
    return m


def _calculate_iomin_between_pred_masks(masks, boxes, eps=1e-6):
    overlap_m = _overlap_matrix(boxes)

    # Flatten spatial dimensions: (N, H*W) or (N, D*H*W)
    N = masks.shape[0]
    masks_flat = masks.reshape(N, -1).float()

    # Per-mask area
    areas = masks_flat.sum(dim=1)  # (N,)

    # Pairwise intersections via matrix multiplication
    # inter[i, j] = sum_k masks_flat[i, k] * masks_flat[j, k]
    inter = masks_flat @ masks_flat.t()  # (N, N)

    # Denominator: min area of the two masks
    min_areas = torch.minimum(areas[:, None], areas[None, :])  # (N, N)

    # IoMin = intersection / min(area_i, area_j)
    iomin = inter / (min_areas + eps)

    # Set elements without any overlap explicitly to zero.
    iomin[~overlap_m] = 0
    return iomin


def _batched_mask_nms(masks, boxes, scores, nms_thresh, intersection_over_min):
    boxes = (boxes.detach() if isinstance(boxes, torch.Tensor) else torch.tensor(boxes)).cpu()
    scores = (scores.detach() if isinstance(scores, torch.Tensor) else torch.tensor(scores)).cpu()
    masks = (masks.detach() if isinstance(masks, torch.Tensor) else torch.tensor(masks)).cpu()

    if intersection_over_min:
        iou_matrix = _calculate_iomin_between_pred_masks(masks, boxes)
    else:
        iou_matrix = _calculate_ious_between_pred_masks(masks, boxes)
    sorted_indices = torch.argsort(scores, descending=True)

    keep = []
    while len(sorted_indices) > 0:
        i = sorted_indices[0]
        keep.append(i)

        if len(sorted_indices) == 1:
            break

        iou_values = iou_matrix[i, sorted_indices[1:]]
        mask = iou_values <= nms_thresh
        sorted_indices = sorted_indices[1:][mask]

    return torch.tensor(keep)


def _xywh_to_xyxy(boxes):
    boxes = boxes.clone() if isinstance(boxes, torch.Tensor) else torch.tensor(boxes)
    boxes = boxes.to(torch.float32)
    boxes[:, 2] += boxes[:, 0]
    boxes[:, 3] += boxes[:, 1]
    return boxes


def _infer_tiled_shape(predictions):
    shape = [0, 0]
    for pred in predictions:
        bbox, global_bbox = pred["bbox"], pred["global_bbox"]
        offset = (global_bbox[0] - bbox[0], global_bbox[1] - bbox[1])
        mask_shape = pred["segmentation"].shape
        shape[0] = max(shape[0], offset[1] + mask_shape[0])
        shape[1] = max(shape[1], offset[0] + mask_shape[1])
    return tuple(shape)


def _calculate_tiled_mask_overlap_matrix(masks, boxes, global_boxes, intersection_over_min):
    n_masks = len(masks)
    overlap_scores = torch.zeros((n_masks, n_masks))
    overlap_scores.fill_diagonal_(1)

    boxes = (
        boxes.detach().cpu().to(dtype=torch.long)
        if isinstance(boxes, torch.Tensor) else torch.tensor(boxes, dtype=torch.long)
    )
    global_boxes = (
        global_boxes.detach().cpu().to(dtype=torch.long)
        if isinstance(global_boxes, torch.Tensor) else torch.tensor(global_boxes, dtype=torch.long)
    )
    global_boxes_xyxy = _xywh_to_xyxy(global_boxes).to(torch.long)
    overlap_m = _overlap_matrix(global_boxes_xyxy)
    masks = [mask.detach().cpu() if isinstance(mask, torch.Tensor) else torch.tensor(mask) for mask in masks]
    areas = torch.tensor([mask.sum() for mask in masks], dtype=torch.float32)

    for i in range(n_masks):
        js = torch.where(overlap_m[i])[0]
        js_half = js[js > i]
        if len(js_half) == 0:
            continue

        offset_i = global_boxes[i, :2] - boxes[i, :2]
        for j in js_half:
            offset_j = global_boxes[j, :2] - boxes[j, :2]
            overlap = [
                max(global_boxes_xyxy[i, 0], global_boxes_xyxy[j, 0]),
                max(global_boxes_xyxy[i, 1], global_boxes_xyxy[j, 1]),
                min(global_boxes_xyxy[i, 2], global_boxes_xyxy[j, 2]),
                min(global_boxes_xyxy[i, 3], global_boxes_xyxy[j, 3]),
            ]

            mask_i = masks[i][
                overlap[1] - offset_i[1]:overlap[3] - offset_i[1],
                overlap[0] - offset_i[0]:overlap[2] - offset_i[0],
            ]
            mask_j = masks[j][
                overlap[1] - offset_j[1]:overlap[3] - offset_j[1],
                overlap[0] - offset_j[0]:overlap[2] - offset_j[0],
            ]
            intersection = torch.logical_and(mask_i, mask_j).sum()
            min_area = torch.minimum(areas[i], areas[j])
            denominator = min_area if intersection_over_min else areas[i] + areas[j] - intersection
            overlap_scores[i, j] = intersection / denominator if denominator > 0 else 0.0

    overlap_scores = overlap_scores + overlap_scores.T
    overlap_scores.fill_diagonal_(1)
    return overlap_scores


def _batched_tiled_mask_nms(masks, boxes, global_boxes, scores, nms_thresh, intersection_over_min):
    scores = (scores.detach() if isinstance(scores, torch.Tensor) else torch.tensor(scores)).cpu()

    iou_matrix = _calculate_tiled_mask_overlap_matrix(masks, boxes, global_boxes, intersection_over_min)
    sorted_indices = torch.argsort(scores, descending=True)

    keep = []
    while len(sorted_indices) > 0:
        i = sorted_indices[0]
        keep.append(i)

        if len(sorted_indices) == 1:
            break

        iou_values = iou_matrix[i, sorted_indices[1:]]
        mask = iou_values <= nms_thresh
        sorted_indices = sorted_indices[1:][mask]

    return torch.tensor(keep)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """The largest connected component of a binary mask, with the connectivity 'label_masks' relabels with."""
    components = label(mask, connectivity=1)
    sizes = np.bincount(components.ravel().astype("int64"))[1:]
    if len(sizes) < 2:
        return mask
    return components == (sizes.argmax() + 1)


def mask_data_to_segmentation(
    masks: List[Dict[str, Any]],
    shape: Optional[Tuple[int, int]] = None,
    min_object_size: int = 0,
    max_object_size: Optional[int] = None,
    label_masks: bool = True,
    with_background: bool = False,
    merge_exclusively: bool = True,
    keep_largest_component: bool = False,
    max_overlap: Optional[float] = None,
) -> np.ndarray:
    """Convert the output of the automatic mask generation to an instance segmentation.

    Args:
        masks: The outputs generated by `AutomaticMaskGenerator`, other classes from
            `micro_sam.v1.instance_segmentation`, or from `micro_sam.v1.inference` functions. Only
            supported for output_mode=binary_mask.
        shape: The shape of the output segmentation. If None, it will be derived from the mask input.
            If the mask where predicted with tiling then the shape must be given.
        min_object_size: The minimal size of an object in pixels. By default, set to '0'.
        max_object_size: The maximal size of an object in pixels.
        label_masks: Whether to apply connected components to the result before removing small objects.
            By default, set to 'True'.
        with_background: Whether to remove the largest object, which often covers the background for AMG.
        merge_exclusively: Whether to exclude previous merged masks from merging.
        keep_largest_component: Whether to paint only the largest connected component of the pixels a
            mask can still claim. Otherwise the pieces that the masks merged before it cut off become
            objects of their own once 'label_masks' runs: the slivers and rings that duplicate masks
            of one object leave behind. Only meaningful together with 'merge_exclusively'.
        max_overlap: Skip a mask when more than this fraction of it is already claimed, after
            'keep_largest_component'. Such a mask is a duplicate of the ones merged before it, which
            the NMS let through, and only its leftovers would be painted. None (the default) keeps it.

    Returns:
        The instance segmentation.
    """
    import elf.parallel as parallel_impl

    masks = sorted(masks, key=(lambda x: x["area"]), reverse=True)
    if len(masks) == 0:
        if shape is None:
            raise ValueError("An empty list of masks does not give the output shape. Pass 'shape'.")
        return np.zeros(shape, dtype="uint32")
    if shape is None:
        shape = next(iter(masks))["segmentation"].shape
    segmentation = np.zeros(shape, dtype="uint32")

    def require_numpy(mask):
        return mask.cpu().numpy() if torch.is_tensor(mask) else mask

    seg_id = 1
    for mask_data in masks:
        area = mask_data["area"]
        if (area < min_object_size) or (max_object_size is not None and area > max_object_size):
            continue

        this_mask = require_numpy(mask_data["segmentation"])
        this_seg_id = mask_data.get("seg_id", seg_id)
        if "global_bbox" in mask_data:
            bb = mask_data["bbox"]
            bb = np.s_[bb[1]:bb[1] + bb[3], bb[0]:bb[0] + bb[2]]
            global_bb = mask_data["global_bbox"]
            global_bb = np.s_[global_bb[1]:global_bb[1] + global_bb[3], global_bb[0]:global_bb[0] + global_bb[2]]
            # A view, so painting below writes straight into the output.
            target = segmentation[global_bb]
            this_mask = this_mask[bb]
        else:
            target = segmentation
        if merge_exclusively:
            this_mask = np.logical_and(this_mask, target == 0)
        if keep_largest_component:
            this_mask = _largest_component(this_mask)
        if max_overlap is not None and this_mask.sum() < (1 - max_overlap) * area:
            continue
        target[this_mask] = this_seg_id
        seg_id = this_seg_id + 1

    block_shape = (512, 512)
    if label_masks:
        segmentation_cc = np.zeros_like(segmentation, dtype=segmentation.dtype)
        segmentation_cc = parallel_impl.label(segmentation, out=segmentation_cc, block_shape=block_shape)
        segmentation = segmentation_cc

    seg_ids, sizes = parallel_impl.unique(segmentation, return_counts=True, block_shape=block_shape)
    filter_ids = seg_ids[sizes < min_object_size]
    if with_background:
        bg_id = seg_ids[np.argmax(sizes)]
        filter_ids = np.concatenate([filter_ids, [bg_id]])

    filter_mask = np.zeros(segmentation.shape, dtype="bool")
    filter_mask = parallel_impl.isin(segmentation, filter_ids, out=filter_mask, block_shape=block_shape)
    segmentation[filter_mask] = 0
    parallel_impl.relabel_consecutive(segmentation, block_shape=block_shape)[0]

    return segmentation


def apply_nms(
    predictions: List[Dict[str, Any]],
    min_size: int = 0,
    shape: Optional[Tuple[int, int]] = None,
    perform_box_nms: bool = False,
    nms_thresh: float = 0.9,
    max_size: Optional[int] = None,
    intersection_over_min: bool = False,
    keep_largest_component: bool = False,
    max_overlap: Optional[float] = None,
) -> np.ndarray:
    """Apply non-maximum suppression to mask predictions from a segment anything model.

    Args:
        predictions: The mask predictions from SAM.
        min_size: The minimum mask size to keep in the output.
        shape: The shape of the output segmentation.
            For tiled predictions this is inferred from the tile-local mask shapes if it is not passed.
        perform_box_nms: Whether to perform NMS on the box coordinates or on the masks.
        nms_thresh: The threshold for filtering out objects in NMS.
        max_size: The maximum mask size to keep in the output.
        intersection_over_min: Whether to perform intersection over the minimum overlap shape
            or to perform intersection over union.
        keep_largest_component: Whether to merge only the largest connected component of what each
            mask can still claim, see `mask_data_to_segmentation`.
        max_overlap: Skip a mask in the merge when more than this fraction of it is already claimed,
            see `mask_data_to_segmentation`.

    Returns:
        The segmentation obtained from merging the masks left after NMS.
    """
    if len(predictions) == 0:
        if shape is None:
            raise ValueError("An empty list of predictions does not give the output shape. Pass 'shape'.")
        return np.zeros(shape, dtype="uint32")

    # Check if the input comes with a 'global_bbox' attribute. If it does, then the predictions are from
    # a tiled prediction. In this case, we have to take the coordinates w.r.t. the tiling into account.
    is_tiled = "global_bbox" in predictions[0]
    if is_tiled and shape is None:
        shape = _infer_tiled_shape(predictions)

    masks = [pred["segmentation"] for pred in predictions]
    nms_masks = None if is_tiled else torch.cat([mask[None] for mask in masks], dim=0)
    data = amg_utils.MaskData(masks=masks, iou_preds=torch.tensor([pred["predicted_iou"] for pred in predictions]))
    data["boxes"] = torch.tensor(np.array([pred["bbox"] for pred in predictions]))
    data["area"] = [int(mask.sum()) for mask in data["masks"]]
    data["stability_scores"] = torch.tensor([pred["stability_score"] for pred in predictions])
    if is_tiled:
        data["global_boxes"] = torch.tensor(np.array([pred["global_bbox"] for pred in predictions]))

    if min_size > 0:
        keep_by_size = torch.tensor([i for i, area in enumerate(data["area"]) if area > min_size], dtype=torch.long)
        data.filter(keep_by_size)
        if nms_masks is not None:
            nms_masks = nms_masks[keep_by_size]

    if max_size is not None:
        keep_by_size = torch.tensor([i for i, area in enumerate(data["area"]) if area < max_size], dtype=torch.long)
        data.filter(keep_by_size)
        if nms_masks is not None:
            nms_masks = nms_masks[keep_by_size]

    if len(data["masks"]) == 0:
        if shape is None:
            shape = predictions[0]["segmentation"].shape
        return np.zeros(shape, dtype="uint32")

    scores = data["iou_preds"] * data["stability_scores"]
    boxes = _xywh_to_xyxy(data["global_boxes"] if is_tiled else data["boxes"])
    if perform_box_nms:
        assert not intersection_over_min  # not implemented
        keep_by_nms = batched_nms(
            boxes,
            scores,
            torch.zeros_like(data["boxes"][:, 0]),  # categories
            iou_threshold=nms_thresh,
        )
    elif is_tiled:
        keep_by_nms = _batched_tiled_mask_nms(
            masks=data["masks"],
            boxes=data["boxes"],
            global_boxes=data["global_boxes"],
            scores=scores,
            nms_thresh=nms_thresh,
            intersection_over_min=intersection_over_min,
        )
    else:
        keep_by_nms = _batched_mask_nms(
            masks=nms_masks,
            boxes=boxes,
            scores=scores,
            nms_thresh=nms_thresh,
            intersection_over_min=intersection_over_min,
        )
    data.filter(keep_by_nms)

    if is_tiled:
        mask_data = [
            {"segmentation": mask, "area": area, "bbox": box, "global_bbox": global_box}
            for mask, area, box, global_box in zip(data["masks"], data["area"], data["boxes"], data["global_boxes"])
        ]
    else:
        mask_data = [
            {"segmentation": mask, "area": area, "bbox": box}
            for mask, area, box in zip(data["masks"], data["area"], data["boxes"])
        ]

    if shape is None:
        shape = predictions[0]["segmentation"].shape
    if mask_data:
        segmentation = mask_data_to_segmentation(
            mask_data, shape=shape, min_object_size=min_size,
            keep_largest_component=keep_largest_component, max_overlap=max_overlap,
        )
    else:  # In case all objects have been filtered out due to size filtering.
        segmentation = np.zeros(shape, dtype="uint32")

    return segmentation
