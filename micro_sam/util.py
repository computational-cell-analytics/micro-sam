"""
Helper functions for downloading Segment Anything models and predicting image embeddings.
"""

import os
import multiprocessing as mp
import pickle
import hashlib
import warnings
from concurrent import futures
from pathlib import Path
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union, Callable

import elf.parallel as parallel_impl
import imageio.v3 as imageio
import numpy as np
import pooch
import requests
import segment_anything.utils.amg as amg_utils
import torch
import xxhash
import zarr

from elf.io import open_file
from bioimage_cpp.utils import Blocking
from bioimage_cpp.distance import distance_transform
from bioimage_cpp.segmentation import relabel_sequential
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries
from torchvision.ops.boxes import batched_nms

from .__version__ import __version__
from . import models as custom_models

try:
    # Avoid import warnigns from mobile_sam
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from mobile_sam import sam_model_registry, SamPredictor
    VIT_T_SUPPORT = True
except ImportError:
    from segment_anything import sam_model_registry, SamPredictor
    VIT_T_SUPPORT = False

try:
    from napari.utils import progress as tqdm
except ImportError:
    from tqdm import tqdm

# This is the default model used in micro_sam
# Currently it is set to vit_b_lm
_DEFAULT_MODEL = "vit_b_lm"

# The valid model types. Each type corresponds to the architecture of the
# vision transformer used within SAM.
_MODEL_TYPES = ("vit_l", "vit_b", "vit_h", "vit_t")

# The tag pins the files on HuggingFace, so that they always match the registered hashes.
MICRO_SAM_URL = "https://huggingface.co/computational-cell-analytics/micro-sam/resolve/2026.12.1"
PATHO_SAM_URL = "https://huggingface.co/computational-cell-analytics/patho-sam/resolve/2026.12"
MEDICO_SAM_URL = "https://huggingface.co/computational-cell-analytics/medico-sam/resolve/2026.12"


ImageEmbeddings = Dict[str, Any]
"""@private"""


def get_cache_directory() -> None:
    """Get micro-sam cache directory location.

    Users can set the MICROSAM_CACHEDIR environment variable for a custom cache directory.
    """
    default_cache_directory = os.path.expanduser(pooch.os_cache("micro_sam"))
    cache_directory = Path(os.environ.get("MICROSAM_CACHEDIR", default_cache_directory))
    return cache_directory


#
# Functionality for model download and export
#


def microsam_cachedir() -> None:
    """Return the micro-sam cache directory.

    Returns the top level cache directory for micro-sam models and sample data.

    Every time this function is called, we check for any user updates made to
    the MICROSAM_CACHEDIR os environment variable since the last time.
    """
    cache_directory = os.environ.get("MICROSAM_CACHEDIR") or pooch.os_cache("micro_sam")
    return cache_directory


def models():
    """Return the segmentation models registry.

    We recreate the model registry every time this function is called,
    so any user changes to the default micro-sam cache directory location
    are respected.
    """

    # We use xxhash to compute the hash of the models, see
    # https://github.com/computational-cell-analytics/micro-sam/issues/283
    # (It is now a dependency, so we don't provide the sha256 fallback anymore.)
    # To generate the xxh128 hash:
    #     xxh128sum filename
    encoder_registry = {
        # The default segment anything models:
        "vit_l": "xxh128:a82beb3c660661e3dd38d999cc860e9a",
        "vit_h": "xxh128:97698fac30bd929c2e6d8d8cc15933c2",
        "vit_b": "xxh128:6923c33df3637b6a922d7682bfc9a86b",
        # The model with vit tiny backend fom https://github.com/ChaoningZhang/MobileSAM.
        "vit_t": "xxh128:8eadbc88aeb9d8c7e0b4b60c3db48bd0",
        # The current version of our models in the modelzoo.
        # LM generalist models:
        "vit_l_lm": "xxh128:017f20677997d628426dec80a8018f9d",
        "vit_b_lm": "xxh128:fe9252a29f3f4ea53c15a06de471e186",
        "vit_t_lm": "xxh128:72ec5074774761a6e5c05a08942f981e",
        # EM models:
        "vit_l_em_organelles": "xxh128:810b084b6e51acdbf760a993d8619f2d",
        "vit_b_em_organelles": "xxh128:f3bf2ed83d691456bae2c3f9a05fb438",
        "vit_t_em_organelles": "xxh128:253474720c497cce605e57c9b1d18fd9",
        # Histopathology models:
        "vit_b_histopathology": "xxh128:ffd1a2cd84570458b257bd95fdd8f974",
        "vit_l_histopathology": "xxh128:b591833c89754271023e901281dee3f2",
        "vit_h_histopathology": "xxh128:bd1856dafc156a43fb3aa705f1a6e92e",
        # Medical Imaging models:
        "vit_b_medical_imaging": "xxh128:40169f1e3c03a4b67bff58249c176d92",
    }
    # Additional decoders for instance segmentation.
    decoder_registry = {
        # LM generalist models:
        "vit_l_lm_decoder": "xxh128:2faeafa03819dfe03e7c46a44aaac64a",
        "vit_b_lm_decoder": "xxh128:708b15ac620e235f90bb38612c4929ba",
        "vit_t_lm_decoder": "xxh128:3e914a5f397b0312cdd36813031f8823",
        # EM models:
        "vit_l_em_organelles_decoder": "xxh128:334877640bfdaaabce533e3252a17294",
        "vit_b_em_organelles_decoder": "xxh128:bb6398956a6b0132c26b631c14f95ce2",
        "vit_t_em_organelles_decoder": "xxh128:8f897c7bb93174a4d1638827c4dd6f44",
        # Histopathology models:
        "vit_b_histopathology_decoder": "xxh128:6a66194dcb6e36199cbee2214ecf7213",
        "vit_l_histopathology_decoder": "xxh128:46aab7765d4400e039772d5a50b55c04",
        "vit_h_histopathology_decoder": "xxh128:3ed9f87e46ad5e16935bd8d722c8dc47",
        # Medical Imaging models:
        "vit_b_medical_imaging_decoder": "xxh128:e4991d958cb41afd75fcf4e2c6309186",
    }
    registry = {**encoder_registry, **decoder_registry}

    # The bioimage.io models are hosted on Hypha. The URLs pin artifact version 'v2'.
    # This version holds the weights that match the hashes in the registry.
    encoder_urls = {
        "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
        "vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
        "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        "vit_t": "https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/a509aac54fdd7af59f843135f2f7cee307283c88/weights/mobile_sam.pt",  # noqa
        "vit_l_lm": "https://hypha.aicell.io/bioimage-io/artifacts/idealistic-rat/files/vit_l.pt?version=v2",
        "vit_b_lm": "https://hypha.aicell.io/bioimage-io/artifacts/diplomatic-bug/files/vit_b.pt?version=v2",
        "vit_t_lm": "https://hypha.aicell.io/bioimage-io/artifacts/faithful-chicken/files/vit_t.pt?version=v2",
        "vit_l_em_organelles": "https://hypha.aicell.io/bioimage-io/artifacts/humorous-crab/files/vit_l.pt?version=v2",
        "vit_b_em_organelles": "https://hypha.aicell.io/bioimage-io/artifacts/noisy-ox/files/vit_b.pt?version=v2",
        "vit_t_em_organelles": "https://hypha.aicell.io/bioimage-io/artifacts/greedy-whale/files/vit_t.pt?version=v2",
        "vit_b_histopathology": f"{PATHO_SAM_URL}/vit_b_histopathology.pt",
        "vit_l_histopathology": f"{PATHO_SAM_URL}/vit_l_histopathology.pt",
        "vit_h_histopathology": f"{PATHO_SAM_URL}/vit_h_histopathology.pt",
        "vit_b_medical_imaging": f"{MEDICO_SAM_URL}/vit_b_medical_imaging.pt",
    }

    decoder_urls = {
        "vit_l_lm_decoder": "https://hypha.aicell.io/bioimage-io/artifacts/idealistic-rat/files/vit_l_decoder.pt?version=v2",  # noqa
        "vit_b_lm_decoder": "https://hypha.aicell.io/bioimage-io/artifacts/diplomatic-bug/files/vit_b_decoder.pt?version=v2",  # noqa
        "vit_t_lm_decoder": "https://hypha.aicell.io/bioimage-io/artifacts/faithful-chicken/files/vit_t_decoder.pt?version=v2",  # noqa
        "vit_l_em_organelles_decoder": "https://hypha.aicell.io/bioimage-io/artifacts/humorous-crab/files/vit_l_decoder.pt?version=v2",  # noqa
        "vit_b_em_organelles_decoder": "https://hypha.aicell.io/bioimage-io/artifacts/noisy-ox/files/vit_b_decoder.pt?version=v2",  # noqa
        "vit_t_em_organelles_decoder": "https://hypha.aicell.io/bioimage-io/artifacts/greedy-whale/files/vit_t_decoder.pt?version=v2",  # noqa
        "vit_b_histopathology_decoder": f"{PATHO_SAM_URL}/vit_b_histopathology_decoder.pt",
        "vit_l_histopathology_decoder": f"{PATHO_SAM_URL}/vit_l_histopathology_decoder.pt",
        "vit_h_histopathology_decoder": f"{PATHO_SAM_URL}/vit_h_histopathology_decoder.pt",
        "vit_b_medical_imaging_decoder": f"{MEDICO_SAM_URL}/vit_b_medical_imaging_decoder.pt",
    }
    urls = {**encoder_urls, **decoder_urls}

    models = pooch.create(
        path=os.path.join(microsam_cachedir(), "models"),
        base_url="",
        registry=registry,
        urls=urls,
    )
    return models


def fetch_model_file(registry, name, progressbar=False):
    """Download a model file, or get it from the cache.

    If the download from Hypha fails, the function downloads the same file from HuggingFace.

    Args:
        registry: The model registry, see `models`.
        name: The name of the file in the registry.
        progressbar: Whether to show a progress bar, or the progress bar object.

    Returns:
        The path to the file.
    """
    if not registry.urls[name].startswith("https://hypha.aicell.io/"):
        return registry.fetch(name, progressbar=progressbar)

    retries = registry.retry_if_failed
    registry.retry_if_failed = 2
    try:
        return registry.fetch(name, progressbar=progressbar)
    except (ValueError, requests.exceptions.RequestException) as e:
        warnings.warn(f"The download of '{name}' from Hypha failed: {e}. HuggingFace is used instead.")
    finally:
        registry.retry_if_failed = retries

    registry.urls[name] = f"{MICRO_SAM_URL}/micro_sam/{name}.pt"
    return registry.fetch(name, progressbar=progressbar)


def _get_default_device():
    # check that we're in CI and use the CPU if we are
    # otherwise the tests may run out of memory on MAC if MPS is used.
    if os.getenv("GITHUB_ACTIONS") == "true":
        return "cpu"
    # Use cuda enabled gpu if it's available.
    if torch.cuda.is_available():
        device = "cuda"
    # As second priority use mps.
    # See https://pytorch.org/docs/stable/notes/mps.html for details
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        print("Using apple MPS device.")
        device = "mps"
    # Use the CPU as fallback.
    else:
        device = "cpu"
    return device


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
        device_type = device if isinstance(device, str) else device.type
        if device_type.lower() == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("PyTorch CUDA backend is not available.")
        elif device_type.lower() == "mps":
            if not (torch.backends.mps.is_available() and torch.backends.mps.is_built()):
                raise RuntimeError("PyTorch MPS backend is not available or is not built correctly.")
        elif device_type.lower() == "cpu":
            pass  # cpu is always available
        else:
            raise RuntimeError(f"Unsupported device: '{device}'. Please choose from 'cpu', 'cuda', or 'mps'.")

    return device


def _available_devices():
    available_devices = []
    for i in ["cuda", "mps", "cpu"]:
        try:
            device = get_device(i)
        except RuntimeError:
            pass
        else:
            available_devices.append(device)
    return available_devices


# We write a custom unpickler that skips objects that cannot be found instead of
# throwing an AttributeError or ModueNotFoundError.
# NOTE: since we just want to unpickle the model to load its weights these errors don't matter.
# See also https://stackoverflow.com/questions/27732354/unable-to-load-files-using-pickle-and-multiple-modules
class _CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (AttributeError, ModuleNotFoundError) as e:
            warnings.warn(f"Did not find {module}:{name} and will skip it, due to error {e}")
            return None


def _compute_hash(path, chunk_size=8192):
    hash_obj = xxhash.xxh128()
    with open(path, "rb") as f:
        chunk = f.read(chunk_size)
        while chunk:
            hash_obj.update(chunk)
            chunk = f.read(chunk_size)
    hash_val = hash_obj.hexdigest()
    return f"xxh128:{hash_val}"


# Load the state from a checkpoint.
# The checkpoint can either contain a sam encoder state
# or it can be a checkpoint for model finetuning.
def _load_checkpoint(checkpoint_path):
    # Over-ride the unpickler with our custom one.
    # This enables imports from torch_em checkpoints even if it cannot be fully unpickled.
    custom_pickle = pickle
    custom_pickle.Unpickler = _CustomUnpickler

    state = torch.load(checkpoint_path, map_location="cpu", pickle_module=custom_pickle)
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


def _download_sam_model(model_type, progress_bar_factory=None):
    model_registry = models()

    progress_bar = True
    # Check if we have to download the model.
    # If we do and have a progress bar factory, then we over-write the progress bar.
    if not os.path.exists(os.path.join(get_cache_directory(), model_type)) and progress_bar_factory is not None:
        progress_bar = progress_bar_factory(model_type)

    checkpoint_path = fetch_model_file(model_registry, model_type, progressbar=progress_bar)
    if not isinstance(progress_bar, bool):  # Close the progress bar when the task finishes.
        progress_bar.close()

    model_hash = model_registry.registry[model_type]

    # If we have a custom model then we may also have a decoder checkpoint.
    # Download it here, so that we can add it to the state.
    decoder_name = f"{model_type}_decoder"
    decoder_path = fetch_model_file(
        model_registry, decoder_name, progressbar=True
    ) if decoder_name in model_registry.registry else None

    return checkpoint_path, model_hash, decoder_path


def get_sam_model(
    model_type: str = _DEFAULT_MODEL,
    device: Optional[Union[str, torch.device]] = None,
    checkpoint_path: Optional[Union[str, os.PathLike]] = None,
    return_sam: bool = False,
    return_state: bool = False,
    peft_kwargs: Optional[Dict] = None,
    flexible_load_checkpoint: bool = False,
    progress_bar_factory: Optional[Callable] = None,
    decoder_path: Optional[Union[str, os.PathLike]] = None,
    **model_kwargs,
) -> SamPredictor:
    r"""Get the Segment Anything Predictor.

    This function will download the required model or load it from the cached weight file.
    This location of the cache can be changed by setting the environment variable: MICROSAM_CACHEDIR.
    The name of the requested model can be set via `model_type`.
    See https://computational-cell-analytics.github.io/micro-sam/micro_sam.html#finetuned-models
    for an overview of the available models

    Alternatively this function can also load a model from weights stored in a local filepath.
    The corresponding file path is given via `checkpoint_path`. In this case `model_type`
    must be given as the matching encoder architecture, e.g. "vit_b" if the weights are for
    a SAM model with vit_b encoder.

    By default the models are downloaded to a folder named 'micro_sam/models'
    inside your default cache directory, eg:
    * Mac: ~/Library/Caches/<AppName>
    * Unix: ~/.cache/<AppName> or the value of the XDG_CACHE_HOME environment variable, if defined.
    * Windows: C:\Users\<user>\AppData\Local\<AppAuthor>\<AppName>\Cache
    See the pooch.os_cache() documentation for more details:
    https://www.fatiando.org/pooch/latest/api/generated/pooch.os_cache.html

    Args:
        model_type: The Segment Anything model to use. Will use the 'vit_b_lm' model by default.
            To get a list of all available model names you can call `micro_sam.util.get_model_names`.
        device: The device for the model. If 'None' is provided, will use GPU if available.
        checkpoint_path: The path to a file with weights that should be used instead of using the
            weights corresponding to `model_type`. If given, `model_type` must match the architecture
            corresponding to the weight file. e.g. if you use weights for SAM with `vit_b` encoder
            then `model_type` must be given as 'vit_b'.
        return_sam: Return the sam model object as well as the predictor. By default, set to 'False'.
        return_state: Return the unpickled checkpoint state. By default, set to 'False'.
        peft_kwargs: Keyword arguments for th PEFT wrapper class.
            If passed 'None', it does not initialize any parameter efficient finetuning.
        flexible_load_checkpoint: Whether to adjust mismatching params while loading pretrained checkpoints.
            By default, set to 'False'.
        progress_bar_factory: A function to create a progress bar for the model download.
        decoder_path: Optional path to weights for a segmentation decoder. If given and
            `return_state=True`, the decoder state is added to the returned state as
            'decoder_state'. This can be used to provide decoder-only weights that are
            separate from the encoder checkpoint.
        model_kwargs: Additional parameters necessary to initialize the Segment Anything model.

    Returns:
        The Segment Anything predictor.
    """
    device = get_device(device)

    # We support passing a local filepath to a checkpoint.
    # In this case we do not download any weights but just use the local weight file,
    # as it is, without copying it over anywhere or checking it's hashes.

    # checkpoint_path has not been passed, we download a known model and derive the correct
    # URL from the model_type. If the model_type is invalid pooch will raise an error.
    _provided_checkpoint_path = checkpoint_path is not None
    if checkpoint_path is None:
        checkpoint_path, model_hash, downloaded_decoder_path = _download_sam_model(model_type, progress_bar_factory)
        if decoder_path is None:
            decoder_path = downloaded_decoder_path

    # checkpoint_path has been passed, we use it instead of downloading a model.
    else:
        # Check if the file exists and raise an error otherwise.
        # We can't check any hashes here, and we don't check if the file is actually a valid weight file.
        # (If it isn't the model creation will fail below.)
        if not os.path.exists(checkpoint_path):
            raise ValueError(f"Checkpoint at '{checkpoint_path}' could not be found.")
        model_hash = _compute_hash(checkpoint_path)

    if decoder_path is not None and not os.path.exists(decoder_path):
        raise ValueError(f"Decoder checkpoint at '{decoder_path}' could not be found.")

    # Our fine-tuned model types have a suffix "_...". This suffix needs to be stripped
    # before calling sam_model_registry.
    abbreviated_model_type = model_type[:5]
    if abbreviated_model_type not in _MODEL_TYPES:
        raise ValueError(f"Invalid model_type: {abbreviated_model_type}. Expect one of {_MODEL_TYPES}")
    if abbreviated_model_type == "vit_t" and not VIT_T_SUPPORT:
        raise RuntimeError(
            "'mobile_sam' is required for the vit-tiny. "
            "You can install it via 'pip install git+https://github.com/ChaoningZhang/MobileSAM.git'"
        )

    state, model_state = _load_checkpoint(checkpoint_path)

    if _provided_checkpoint_path:
        # To get the model weights, we prioritize having the correct 'checkpoint_path' over 'model_type'
        # It is done to avoid strange parameter mismatch issues while incompatible model type and weights combination.
        from micro_sam.models.build_sam import _validate_model_type
        _provided_model_type = _validate_model_type(model_state)

        # Verify whether the 'abbreviated_model_type' matches the '_provided_model_type'
        # Otherwise replace 'abbreviated_model_type' with the later.
        if abbreviated_model_type != _provided_model_type:
            # Printing the message below to avoid any filtering of warnings on user's end.
            print(
                f"CRITICAL WARNING: The chosen 'model_type' is '{abbreviated_model_type}', "
                f"however the model checkpoint provided correspond to '{_provided_model_type}', which does not match. "
                f"We internally switch the model type to the expected value, i.e. '{_provided_model_type}'. "
                "However, please avoid mismatching combination of 'model_type' and 'checkpoint_path' in future."
            )

        # Replace the extracted 'abbreviated_model_type' subjected to the model weights.
        abbreviated_model_type = _provided_model_type

    # Whether to update parameters necessary to initialize the model
    if model_kwargs:  # Checks whether model_kwargs have been provided or not
        if abbreviated_model_type == "vit_t":
            raise ValueError("'micro-sam' does not support changing the model parameters for 'mobile-sam'.")
        sam = custom_models.sam_model_registry[abbreviated_model_type](**model_kwargs)

    else:
        sam = sam_model_registry[abbreviated_model_type]()

    # Whether to use Parameter Efficient Finetuning methods to wrap around Segment Anything.
    # Overwrites the SAM model by freezing the backbone and allow PEFT.
    if peft_kwargs and isinstance(peft_kwargs, dict):
        # NOTE: We bump out 'quantize' parameter, if found, as we do not quantize in inference.
        peft_kwargs.pop("quantize", None)

        if abbreviated_model_type == "vit_t":
            raise ValueError("'micro-sam' does not support parameter efficient finetuning for 'mobile-sam'.")

        sam = custom_models.peft_sam.PEFT_Sam(sam, **peft_kwargs).sam
    # In case the model checkpoints have some issues when it is initialized with different parameters than default.
    if flexible_load_checkpoint:
        sam = _handle_checkpoint_loading(sam, model_state)
    else:
        sam.load_state_dict(model_state)
    sam.to(device=device)

    predictor = SamPredictor(sam)
    predictor.model_type = abbreviated_model_type
    predictor._hash = model_hash
    predictor.model_name = model_type
    predictor.checkpoint_path = checkpoint_path

    # Add the decoder to the state if we have one and if the state is returned.
    if decoder_path is not None and return_state:
        state["decoder_state"] = torch.load(decoder_path, map_location=device, weights_only=False)

    if return_sam and return_state:
        return predictor, sam, state
    if return_sam:
        return predictor, sam
    if return_state:
        return predictor, state
    return predictor


def _handle_checkpoint_loading(sam, model_state):
    # Whether to handle the mismatch issues in a bit more elegant way.
    # eg. while training for multi-class semantic segmentation in the mask encoder,
    # parameters are updated - leading to "size mismatch" errors

    new_state_dict = {}  # for loading matching parameters
    mismatched_layers = []  # for tracking mismatching parameters

    reference_state = sam.state_dict()

    for k, v in model_state.items():
        if k in reference_state:  # This is done to get rid of unwanted layers from pretrained SAM.
            if reference_state[k].size() == v.size():
                new_state_dict[k] = v
            else:
                mismatched_layers.append(k)

    reference_state.update(new_state_dict)

    if len(mismatched_layers) > 0:
        warnings.warn(f"The layers with size mismatch: {mismatched_layers}")

    for mlayer in mismatched_layers:
        if 'weight' in mlayer:
            torch.nn.init.kaiming_uniform_(reference_state[mlayer])
        elif 'bias' in mlayer:
            reference_state[mlayer].zero_()

    sam.load_state_dict(reference_state)

    return sam


def export_custom_sam_model(
    checkpoint_path: Union[str, os.PathLike],
    model_type: str,
    save_path: Union[str, os.PathLike],
    with_segmentation_decoder: bool = False,
    prefix: str = "sam.",
) -> None:
    """Export a finetuned Segment Anything Model to the standard model format.

    The exported model can be used by the interactive annotation tools in `micro_sam.annotator`.

    Args:
        checkpoint_path: The path to the corresponding checkpoint if not in the default model folder.
        model_type: The Segment Anything Model type corresponding to the checkpoint (vit_h, vit_b, vit_l or vit_t).
        save_path: Where to save the exported model.
        with_segmentation_decoder: Whether to store the decoder state in the model checkpoint as well.
            If set to 'True', the model checkpoint will not be compatible with other tools besides 'micro-sam'.
        prefix: The prefix to remove from the model parameter keys.
    """
    state, model_state = _load_checkpoint(checkpoint_path=checkpoint_path)
    model_state = OrderedDict([(k[len(prefix):] if k.startswith(prefix) else k, v) for k, v in model_state.items()])

    # Store the 'decoder_state' as well, if desired.
    if with_segmentation_decoder:
        if "decoder_state" not in state:
            raise RuntimeError(f"'decoder_state' is not found in the model at '{checkpoint_path}'.")
        decoder_state = state["decoder_state"]
        save_state = {"model_state": model_state, "decoder_state": decoder_state}
    else:
        save_state = model_state

    torch.save(save_state, save_path)


def export_custom_qlora_model(
    checkpoint_path: Optional[Union[str, os.PathLike]],
    finetuned_path: Union[str, os.PathLike],
    model_type: str,
    save_path: Union[str, os.PathLike],
) -> None:
    """Export a finetuned Segment Anything Model, in QLoRA style, to LoRA-style checkpoint format.

    The exported model can be used with the LoRA backbone by passing the relevant `peft_kwargs` to `get_sam_model`.

    Args:
        checkpoint_path: The path to the base foundation model from which the new model has been finetuned.
        finetuned_path: The path to the new finetuned model, using QLoRA.
        model_type: The Segment Anything Model type corresponding to the checkpoint.
        save_path: Where to save the exported model.
    """
    # Step 1: Get the base SAM model: used to start finetuning from.
    _, sam = get_sam_model(
        model_type=model_type, checkpoint_path=checkpoint_path, return_sam=True,
    )

    # Step 2: Load the QLoRA-style finetuned model.
    ft_state, ft_model_state = _load_checkpoint(finetuned_path)

    # Step 3: Identify LoRA layers from QLoRA model.
    # - differentiate between LoRA applied to the attention matrices and LoRA applied to the MLP layers.
    # - then copy the LoRA layers from the QLoRA model to the new state dict
    updated_model_state = {}

    modified_attn_layers = set()
    modified_mlp_layers = set()

    for k, v in ft_model_state.items():
        if "blocks." in k:
            layer_id = int(k.split("blocks.")[1].split(".")[0])
        if k.find("qkv.w_a_linear") != -1 or k.find("qkv.w_b_linear") != -1:
            modified_attn_layers.add(layer_id)
            updated_model_state[k] = v
        if k.find("mlp.w_a_linear") != -1 or k.find("mlp.w_b_linear") != -1:
            modified_mlp_layers.add(layer_id)
            updated_model_state[k] = v

    # Step 4: Next, we get all the remaining parameters from the base SAM model.
    for k, v in sam.state_dict().items():
        if "blocks." in k:
            layer_id = int(k.split("blocks.")[1].split(".")[0])
        if k.find("attn.qkv.") != -1:
            if layer_id in modified_attn_layers:  # We have LoRA in QKV layers, so we need to modify the key
                k = k.replace("qkv", "qkv.qkv_proj")
        elif k.find("mlp") != -1 and k.find("image_encoder") != -1:
            if layer_id in modified_mlp_layers:  # We have LoRA in MLP layers, so we need to modify the key
                k = k.replace("mlp.", "mlp.mlp_layer.")
        updated_model_state[k] = v

    # Step 5: Finally, we replace the old model state with the new one (to retain other relevant stuff)
    ft_state['model_state'] = updated_model_state

    # Step 6: Store the new "state" to "save_path"
    torch.save(ft_state, save_path)


def get_model_names() -> Iterable:
    model_registry = models()
    model_names = model_registry.registry.keys()
    return model_names


#
# Functionality for precomputing image embeddings.
#


def _to_image(image):
    input_ = image
    ndim = input_.ndim
    n_channels = 1 if ndim == 2 else input_.shape[-1]

    # Map the input to three channels.
    if ndim == 2:  # Grayscale image -> replicate channels.
        input_ = np.concatenate([input_[..., None]] * 3, axis=-1)
    elif ndim == 3 and n_channels == 1:  # Grayscale image -> replicate channels.
        input_ = np.concatenate([input_] * 3, axis=-1)
    elif ndim == 3 and n_channels == 2:  # Two channels -> add a zero channel.
        zero_channel = np.zeros(input_.shape[:2] + (1,), dtype=input_.dtype)
        input_ = np.concatenate([input_, zero_channel], axis=-1)
    elif input_.ndim == 3 and n_channels == 3:  # RGB input -> do nothing.
        pass
    elif input_.ndim == 3 and n_channels > 3:  # More than three channels -> select first three.
        warnings.warn(f"You provided an input with {n_channels} channels. Only the first three will be used.")
        input_ = input_[..., :3]
    else:
        raise ValueError(
            f"Invalid input dimensionality {ndim}. Expect either a 2D input (=grayscale image) "
            "or a 3D input (= image with channels)."
        )
    assert input_.ndim == 3 and input_.shape[-1] == 3

    # Normalize the input per channel and bring it to uint8.
    input_ = input_.astype("float32")
    input_ -= input_.min(axis=(0, 1))[None, None]
    input_ /= (input_.max(axis=(0, 1))[None, None] + 1e-7)
    input_ = (input_ * 255).astype("uint8")

    # Explicitly return a numpy array for compatibility with torchvision
    # because the input_ array could be something like dask array.
    return np.array(input_)


@torch.no_grad
def _compute_embeddings_batched(predictor, batched_images):
    predictor.reset_image()
    batched_tensors, original_sizes, input_sizes = [], [], []

    # Apply proeprocessing to all images in the batch, and then stack them.
    # Note: after the transformation the images are all of the same size,
    # so they can be stacked and processed as a batch, even if the input images were of different size.
    for image in batched_images:
        tensor = predictor.transform.apply_image(image)
        tensor = torch.as_tensor(tensor, device=predictor.device)
        tensor = tensor.permute(2, 0, 1).contiguous()[None, :, :, :]

        original_sizes.append(image.shape[:2])
        input_sizes.append(tensor.shape[-2:])

        tensor = predictor.model.preprocess(tensor)
        batched_tensors.append(tensor)

    batched_tensors = torch.cat(batched_tensors)
    features = predictor.model.image_encoder(batched_tensors)

    predictor.original_size = original_sizes[-1]
    predictor.input_size = input_sizes[-1]
    predictor.features = features[-1]
    predictor.is_image_set = True

    return features, original_sizes, input_sizes


# Wrapper of zarr.create dataset to support zarr v2 and zarr v3.
def _create_dataset_with_data(group, name, data, chunks=None):
    zarr_major_version = int(zarr.__version__.split(".")[0])
    if chunks is None:
        chunks = data.shape
    if zarr_major_version == 2:
        ds = group.create_dataset(name, data=data, shape=data.shape, chunks=chunks)
    elif zarr_major_version == 3:
        ds = group.create_array(name, shape=data.shape, chunks=chunks, dtype=data.dtype)
        ds[:] = data
    else:
        raise RuntimeError(f"Unsupported zarr version: {zarr_major_version}")
    return ds


def _create_dataset_without_data(group, name, shape, dtype, chunks):
    zarr_major_version = int(zarr.__version__.split(".")[0])
    if zarr_major_version == 2:
        ds = group.create_dataset(name, shape=shape, dtype=dtype, chunks=chunks)
    elif zarr_major_version == 3:
        ds = group.create_array(name, shape=shape, chunks=chunks, dtype=dtype)
    else:
        raise RuntimeError(f"Unsupported zarr version: {zarr_major_version}")
    return ds


def _write_batch(features, tile_ids, batched_embeddings, original_sizes, input_sizes, slices=None, n_slices=None):

    # Pre-create / pre-fetch the datasets if we have slices.
    # (Dataset creation is not thread-safe)
    if slices is not None:
        datasets = {}
        for tile_id, tile_embeddings, original_size, input_size in zip(
            tile_ids, batched_embeddings, original_sizes, input_sizes
        ):
            ds_name = str(tile_id)
            if ds_name in datasets:
                continue
            if ds_name in features:
                datasets[ds_name] = features[ds_name]
                continue
            shape = (n_slices, 1) + tile_embeddings.shape
            chunks = (1, 1) + tile_embeddings.shape
            ds = _create_dataset_without_data(features, ds_name, shape=shape, dtype="float32", chunks=chunks)
            ds.attrs["original_size"] = original_size
            ds.attrs["input_size"] = input_size
            datasets[ds_name] = ds

    def _write_embed(i):
        ds_name = str(tile_ids[i])
        tile_embeddings = batched_embeddings[i].unsqueeze(0)
        if slices is None:
            ds = _create_dataset_with_data(features, ds_name, data=tile_embeddings.cpu().numpy())
            ds.attrs["original_size"] = original_sizes[i]
            ds.attrs["input_size"] = input_sizes[i]
        elif ds_name in features:
            ds = datasets[ds_name]
            z = slices[i]
            ds[z] = tile_embeddings.cpu().numpy()

    n_tiles = len(tile_ids)
    n_workers = min(mp.cpu_count(), n_tiles)
    with futures.ThreadPoolExecutor(n_workers) as tp:
        list(tp.map(_write_embed, range(n_tiles)))


def _get_tiles_in_mask(mask, tiling, halo, z=None):
    def _check_mask(tile_id):
        tile = tiling.get_block_with_halo(tile_id, list(halo))
        outer_tile = tuple(slice(beg, end) for beg, end in zip(tile.outer_block.begin, tile.outer_block.end))
        if z is not None:
            outer_tile = (z,) + outer_tile
        tile_mask = mask[outer_tile].astype("bool")
        return None if tile_mask.sum() == 0 else tile_id

    n_threads = mp.cpu_count()
    with futures.ThreadPoolExecutor(n_threads) as tp:
        tiles_in_mask = tp.map(_check_mask, range(tiling.number_of_blocks))
    return sorted([tile_id for tile_id in tiles_in_mask if tile_id is not None])


def _compute_tiled_features_2d(predictor, input_, tile_shape, halo, f, pbar_init, pbar_update, batch_size, mask):
    tiling = Blocking([0, 0], input_.shape[:2], tile_shape)
    n_tiles = tiling.number_of_blocks

    features = f.require_group("features")
    features.attrs["shape"] = input_.shape[:2]
    features.attrs["tile_shape"] = tile_shape
    features.attrs["halo"] = halo

    n_batches = int(np.ceil(n_tiles / batch_size))
    if mask is None:
        tile_ids_for_batches = [
            range(batch_id * batch_size, min((batch_id + 1) * batch_size, n_tiles))
            for batch_id in range(n_batches)
        ]
        pbar_init(n_tiles, "Compute Image Embeddings 2D tiled")
    else:
        tiles_in_mask = _get_tiles_in_mask(mask, tiling, halo)
        pbar_init(len(tiles_in_mask), "Compute Image Embeddings 2D tiled with mask")
        tile_ids_for_batches = np.array_split(tiles_in_mask, n_batches)
        assert len(tile_ids_for_batches) == n_batches

    for tile_ids in tile_ids_for_batches:
        batched_images = []
        for tile_id in tile_ids:
            tile = tiling.get_block_with_halo(tile_id, list(halo))
            outer_tile = tuple(slice(beg, end) for beg, end in zip(tile.outer_block.begin, tile.outer_block.end))
            tile_input = _to_image(input_[outer_tile])
            batched_images.append(tile_input)

        batched_embeddings, original_sizes, input_sizes = _compute_embeddings_batched(predictor, batched_images)
        _write_batch(features, tile_ids, batched_embeddings, original_sizes, input_sizes)
        pbar_update(len(tile_ids))

    _write_embedding_signature(f, input_, predictor, tile_shape, halo, input_size=None, original_size=None)
    if mask is not None:
        features.attrs["tiles_in_mask"] = tiles_in_mask

    return features


class _BatchProvider:
    def __init__(self, n_slices, n_tiles_per_plane, tiles_in_mask_per_slice, batch_size):
        if tiles_in_mask_per_slice is None:
            self.n_tiles_total = n_slices * n_tiles_per_plane
        else:
            self.n_tiles_total = sum(len(val) for val in tiles_in_mask_per_slice.values())

        self.n_batches = int(np.ceil(self.n_tiles_total / batch_size))
        self.n_slices = n_slices
        self.n_tiles_per_plane = n_tiles_per_plane
        self.tiles_in_mask_per_slice = tiles_in_mask_per_slice
        self.batch_size = batch_size

        # Iter variables.
        self.batch_id = 0
        self.z = 0
        self.tile_id = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.batch_id >= self.n_batches:
            raise StopIteration

        z_list = list(range(self.n_tiles_per_plane))
        z_tiles = z_list if self.tiles_in_mask_per_slice is None else self.tiles_in_mask_per_slice[self.z]

        slices, tile_ids = [], []
        this_batch_size = 0
        while this_batch_size < self.batch_size:
            if self.tile_id == len(z_tiles):
                self.z += 1
                self.tile_id = 0
                if self.z >= self.n_slices:
                    break
                z_tiles = z_list if self.tiles_in_mask_per_slice is None else self.tiles_in_mask_per_slice[self.z]
                continue

            slices.append(self.z), tile_ids.append(z_tiles[self.tile_id])
            self.tile_id += 1
            this_batch_size += 1

        self.batch_id += 1
        return slices, tile_ids


def _compute_tiled_features_3d(predictor, input_, tile_shape, halo, f, pbar_init, pbar_update, batch_size, mask):
    assert input_.ndim == 3

    shape = input_.shape[1:]
    tiling = Blocking([0, 0], shape, tile_shape)
    features = f.require_group("features")
    features.attrs["shape"] = shape
    features.attrs["tile_shape"] = tile_shape
    features.attrs["halo"] = halo

    n_tiles_per_plane = tiling.number_of_blocks
    n_slices = input_.shape[0]

    msg = "Compute Image Embeddings 3D tiled"
    if mask is None:
        n_tiles_total = n_slices * n_tiles_per_plane
        tiles_in_mask_per_slice = None
    else:
        tiles_in_mask_per_slice = {}
        for z in range(n_slices):
            tiles_in_mask_per_slice[z] = _get_tiles_in_mask(mask, tiling, halo, z=z)
        n_tiles_total = sum(len(val) for val in tiles_in_mask_per_slice.values())
        msg += " masked"
    pbar_init(n_tiles_total, msg)

    batch_provider = _BatchProvider(n_slices, n_tiles_per_plane, tiles_in_mask_per_slice, batch_size)
    for slices, tile_ids in batch_provider:
        batched_images = []
        for z, tile_id in zip(slices, tile_ids):
            tile = tiling.get_block_with_halo(tile_id, list(halo))
            outer_tile = (z,) + tuple(
                slice(beg, end) for beg, end in zip(tile.outer_block.begin, tile.outer_block.end)
            )
            tile_input = _to_image(input_[outer_tile])
            batched_images.append(tile_input)

        batched_embeddings, original_sizes, input_sizes = _compute_embeddings_batched(predictor, batched_images)
        _write_batch(
            features, tile_ids, batched_embeddings, original_sizes, input_sizes, slices=slices, n_slices=n_slices
        )
        pbar_update(len(tile_ids))

    if mask is not None:
        features.attrs["tiles_in_mask"] = {str(z): per_slice for z, per_slice in tiles_in_mask_per_slice.items()}

    _write_embedding_signature(f, input_, predictor, tile_shape, halo, input_size=None, original_size=None)
    return features


def _compute_2d(input_, predictor, f, save_path, pbar_init, pbar_update):
    # Check if the embeddings are already cached.
    if save_path is not None and "input_size" in f.attrs:
        # In this case we load the embeddings.
        features = f["features"][:]
        original_size, input_size = f.attrs["original_size"], f.attrs["input_size"]
        image_embeddings = {"features": features, "input_size": input_size, "original_size": original_size}
        # Also set the embeddings.
        set_precomputed(predictor, image_embeddings)
        return image_embeddings

    pbar_init(1, "Compute Image Embeddings 2D")
    # Otherwise we have to compute the embeddings.
    predictor.reset_image()
    predictor.set_image(_to_image(input_))
    features = predictor.get_image_embedding().cpu().numpy()
    original_size = predictor.original_size
    input_size = predictor.input_size
    pbar_update(1)

    # Save the embeddings if we have a save_path.
    if save_path is not None:
        _create_dataset_with_data(f, "features", data=features)
        _write_embedding_signature(
            f, input_, predictor, tile_shape=None, halo=None, input_size=input_size, original_size=original_size,
        )

    image_embeddings = {"features": features, "input_size": input_size, "original_size": original_size}
    return image_embeddings


def _compute_tiled_2d(input_, predictor, tile_shape, halo, f, pbar_init, pbar_update, batch_size, mask):
    # Check if the features are already computed.
    if "input_size" in f.attrs:
        features = f["features"]
        original_size, input_size = f.attrs["original_size"], f.attrs["input_size"]
        image_embeddings = {"features": features, "input_size": input_size, "original_size": original_size}
        return image_embeddings

    # Otherwise compute them. Note: saving happens automatically because we
    # always write the features to zarr. If no save path is given we use an in-memory zarr.
    features = _compute_tiled_features_2d(
        predictor, input_, tile_shape, halo, f, pbar_init, pbar_update, batch_size, mask=mask
    )
    image_embeddings = {"features": features, "input_size": None, "original_size": None}
    return image_embeddings


def _compute_3d(input_, predictor, f, save_path, lazy_loading, pbar_init, pbar_update, batch_size):
    # Check if the embeddings are already fully cached.
    if save_path is not None and "input_size" in f.attrs:
        # In this case we load the embeddings.
        features = f["features"] if lazy_loading else f["features"][:]
        original_size, input_size = f.attrs["original_size"], f.attrs["input_size"]
        image_embeddings = {"features": features, "input_size": input_size, "original_size": original_size}
        return image_embeddings

    # Otherwise we have to compute the embeddings.

    # First check if we have a save path or not and set things up accordingly.
    if save_path is None:
        features = []
        save_features = False
        partial_features = False
    else:
        save_features = True
        embed_shape = (1, 256, 64, 64)
        shape = (input_.shape[0],) + embed_shape
        chunks = (1,) + embed_shape
        if "features" in f:
            partial_features = True
            features = f["features"]
            if features.shape != shape or features.chunks != chunks:
                raise RuntimeError("Invalid partial features")
        else:
            partial_features = False
            features = _create_dataset_without_data(f, "features", shape=shape, chunks=chunks, dtype="float32")

    # Initialize the pbar and batches.
    n_slices = input_.shape[0]
    pbar_init(n_slices, "Compute Image Embeddings 3D")
    n_batches = int(np.ceil(n_slices / batch_size))

    for batch_id in range(n_batches):
        z_start = batch_id * batch_size
        z_stop = min(z_start + batch_size, n_slices)

        batched_images, batched_z = [], []
        for z in range(z_start, z_stop):
            # Skip feature computation in case of partial features in non-zero slice.
            if partial_features and np.count_nonzero(features[z]) != 0:
                continue
            tile_input = _to_image(input_[z])
            batched_images.append(tile_input)
            batched_z.append(z)

        batched_embeddings, original_sizes, input_sizes = _compute_embeddings_batched(predictor, batched_images)

        for z, embedding in zip(batched_z, batched_embeddings):
            embedding = embedding.unsqueeze(0)
            if save_features:
                features[z] = embedding.cpu().numpy()
            else:
                features.append(embedding.unsqueeze(0))
            pbar_update(1)

    if save_features:
        _write_embedding_signature(
            f, input_, predictor, tile_shape=None, halo=None,
            input_size=input_sizes[-1], original_size=original_sizes[-1],
        )
    else:
        # Concatenate across the z axis.
        features = torch.cat(features).cpu().numpy()

    image_embeddings = {"features": features, "input_size": input_sizes[-1], "original_size": original_sizes[-1]}
    return image_embeddings


def _compute_tiled_3d(input_, predictor, tile_shape, halo, f, pbar_init, pbar_update, batch_size, mask):
    # Check if the features are already computed.
    if "input_size" in f.attrs:
        features = f["features"]
        original_size, input_size = f.attrs["original_size"], f.attrs["input_size"]
        image_embeddings = {"features": features, "input_size": input_size, "original_size": original_size}
        return image_embeddings

    # Otherwise compute them. Note: saving happens automatically because we
    # always write the features to zarr. If no save path is given we use an in-memory zarr.
    features = _compute_tiled_features_3d(
        predictor, input_, tile_shape, halo, f, pbar_init, pbar_update, batch_size, mask
    )
    image_embeddings = {"features": features, "input_size": None, "original_size": None}
    return image_embeddings


def _compute_data_signature(input_):
    data_signature = hashlib.sha1(np.asarray(input_).tobytes()).hexdigest()
    return data_signature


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
    return signature


# Note: the input size and orginal size are different if embeddings are tiled or not.
# That's why we do not include them in the main signature that is being checked
# (_get_embedding_signature), but just add it for serialization here.
def _write_embedding_signature(f, input_, predictor, tile_shape, halo, input_size, original_size):
    signature = _get_embedding_signature(input_, predictor, tile_shape, halo)
    signature.update({"input_size": input_size, "original_size": original_size})
    for key, val in signature.items():
        f.attrs[key] = val


def _check_saved_embeddings(input_, predictor, f, save_path, tile_shape, halo):
    # We may have an empty zarr file that was already created to save the embeddings in.
    # In this case the embeddings will be computed and we don't need to perform any checks.
    if "input_size" not in f.attrs:
        return

    signature = _get_embedding_signature(input_, predictor, tile_shape, halo)
    for key, val in signature.items():
        # Check whether the key is missing from the attrs or if the value is not matching.
        if key not in f.attrs or f.attrs[key] != val:
            # These keys were recently added, so we don't want to fail yet if they don't
            # match in order to not invalidate previous embedding files.
            # Instead we just raise a warning. (For the version we probably also don't want to fail
            # i the future since it should not invalidate the embeddings).
            if key in ("micro_sam_version", "model_hash", "model_name"):
                warnings.warn(
                    f"The signature for {key} in embeddings file {save_path} has a mismatch: "
                    f"{f.attrs.get(key)} != {val}. This key was recently added, so your embeddings are likely correct. "
                    "But please recompute them if model predictions don't look as expected."
                )
            else:
                raise RuntimeError(
                    f"Embeddings file {save_path} is invalid due to mismatch in {key}: "
                    f"{f.attrs.get(key)} != {val}. Please recompute embeddings in a new file."
                )


# Helper function for optional external progress bars.
def handle_pbar(verbose, pbar_init, pbar_update):
    """@private"""

    # Noop to provide dummy functions.
    def noop(*args):
        pass

    if verbose and pbar_init is None:  # we are verbose and don't have an external progress bar.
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

    elif verbose and pbar_init is not None:  # external pbar -> we don't have to do anything
        assert pbar_update is not None
        pbar = None
        pbar_close = noop

    else:  # we are not verbose, do nothing
        pbar = None
        pbar_init, pbar_update, pbar_close = noop, noop, noop

    return pbar, pbar_init, pbar_update, pbar_close


def precompute_image_embeddings(
    predictor: SamPredictor,
    input_: np.ndarray,
    save_path: Optional[Union[str, os.PathLike]] = None,
    lazy_loading: bool = False,
    ndim: Optional[int] = None,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    verbose: bool = True,
    batch_size: int = 1,
    mask: Optional[np.typing.ArrayLike] = None,
    pbar_init: Optional[callable] = None,
    pbar_update: Optional[callable] = None,
) -> ImageEmbeddings:
    """Compute the image embeddings (output of the encoder) for the input.

    If 'save_path' is given the embeddings will be loaded/saved in a zarr container.

    Args:
        predictor: The Segment Anything predictor.
        input_: The input data. Can be 2 or 3 dimensional, corresponding to an image, volume or timeseries.
        save_path: Path to save the embeddings in a zarr container.
            By default, set to 'None', i.e. the computed embeddings will not be stored locally.
        lazy_loading: Whether to load all embeddings into memory or return an
            object to load them on demand when required. This only has an effect if 'save_path' is given
            and if the input is 3 dimensional. By default, set to 'False'.
        ndim: The dimensionality of the data. If not given will be deduced from the input data.
            By default, set to 'None', i.e. will be computed from the provided `input_`.
        tile_shape: Shape of tiles for tiled prediction. By default prediction is run without tiling.
        halo: Overlap of the tiles for tiled prediction. By default prediction is run without tiling.
        verbose: Whether to be verbose in the computation. By default, set to 'True'.
        batch_size: The batch size for precomputing image embeddings over tiles (or planes). By default, set to '1'.
        mask: An optional mask to define areas that are ignored in the computation.
            The mask will be used within tiled embedding computation and tiles that don't contain any foreground
            in the mask will be excluded from the computation. It does not have any effect for non-tiled embeddings.
        pbar_init: Callback to initialize an external progress bar. Must accept number of steps and description.
            Can be used together with pbar_update to handle napari progress bar in other thread.
            To enable using this function within a threadworker.
        pbar_update: Callback to update an external progress bar.

    Returns:
        The image embeddings.
    """
    ndim = input_.ndim if ndim is None else ndim

    # Handle the embedding save_path.
    # We don't have a save path, open in memory zarr file to hold tiled embeddings.
    if save_path is None:
        f = zarr.group()

    # We have a save path and it already exists. Embeddings will be loaded from it,
    # check that the saved embeddings in there match the parameters of the function call.
    elif os.path.exists(save_path):
        f = zarr.open(save_path, mode="a")
        _check_saved_embeddings(input_, predictor, f, save_path, tile_shape, halo)

    # We have a save path and it does not exist yet. Create the zarr file to which the
    # embeddings will then be saved.
    else:
        f = zarr.open(save_path, mode="a")

    _, pbar_init, pbar_update, pbar_close = handle_pbar(verbose, pbar_init, pbar_update)

    if ndim == 2 and tile_shape is None:
        embeddings = _compute_2d(input_, predictor, f, save_path, pbar_init, pbar_update)
    elif ndim == 2 and tile_shape is not None:
        embeddings = _compute_tiled_2d(
            input_, predictor, tile_shape, halo, f, pbar_init, pbar_update, batch_size, mask=mask
        )
    elif ndim == 3 and tile_shape is None:
        embeddings = _compute_3d(input_, predictor, f, save_path, lazy_loading, pbar_init, pbar_update, batch_size)
    elif ndim == 3 and tile_shape is not None:
        embeddings = _compute_tiled_3d(
            input_, predictor, tile_shape, halo, f, pbar_init, pbar_update, batch_size, mask=mask
        )
    else:
        raise ValueError(f"Invalid dimesionality {input_.ndim}, expect 2 or 3 dim data.")

    pbar_close()
    return embeddings


def set_precomputed(
    predictor: SamPredictor, image_embeddings: ImageEmbeddings, i: Optional[int] = None, tile_id: Optional[int] = None,
) -> SamPredictor:
    """Set the precomputed image embeddings for a predictor.

    Args:
        predictor: The Segment Anything predictor.
        image_embeddings: The precomputed image embeddings computed by `precompute_image_embeddings`.
        i: Index for the image data. Required if `image` has three spatial dimensions
            or a time dimension and two spatial dimensions.
        tile_id: Index for the tile. This is required if the embeddings are tiled.

    Returns:
        The predictor with set features.
    """
    if tile_id is not None:
        tile_features = image_embeddings["features"][str(tile_id)]
        tile_image_embeddings = {
            "features": tile_features,
            "input_size": tile_features.attrs["input_size"],
            "original_size": tile_features.attrs["original_size"]
        }
        return set_precomputed(predictor, tile_image_embeddings, i=i)

    device = predictor.device
    features = image_embeddings["features"]
    assert features.ndim in (4, 5), f"{features.ndim}"
    if features.ndim == 5 and i is None:
        raise ValueError("The data is 3D so an index i is needed.")
    elif features.ndim == 4 and i is not None:
        raise ValueError("The data is 2D so an index is not needed.")

    if i is None:
        predictor.features = features.to(device) if torch.is_tensor(features) else \
            torch.from_numpy(features[:]).to(device)
    else:
        predictor.features = features[i].to(device) if torch.is_tensor(features) else \
            torch.from_numpy(features[i]).to(device)

    predictor.original_size = image_embeddings["original_size"]
    predictor.input_size = image_embeddings["input_size"]
    predictor.is_image_set = True

    return predictor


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


def load_image_data(path: str, key: Optional[str] = None, lazy_loading: bool = False) -> np.ndarray:
    """Helper function to load image data from file.

    Args:
        path: The filepath to the image data.
        key: The internal filepath for complex data formats like hdf5.
        lazy_loading: Whether to lazyly load data. Only supported for n5 and zarr data.

    Returns:
        The image data.
    """
    if key is None:
        image_data = imageio.imread(path)
    else:
        with open_file(path, mode="r") as f:
            image_data = f[key]
            if not lazy_loading:
                image_data = image_data[:]

    return image_data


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

    masks = torch.from_numpy(masks)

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
    else:
        raise ValueError(f"Only 2 or 3 dimensional shapes are supported, got {ndim}D.")

    return block_shape


def micro_sam_info() -> None:
    """Display μSAM information using a rich console."""
    import psutil
    import platform
    import argparse
    from rich import progress
    from rich.panel import Panel
    from rich.table import Table
    from rich.console import Console

    import torch
    import micro_sam

    parser = argparse.ArgumentParser(description="μSAM Information Booth")
    parser.add_argument(
        "--download", nargs="+", metavar=("WHAT", "KIND"),
        help="Downloads the pretrained SAM models."
        "'--download models' -> downloads all pretrained models; "
        "'--download models vit_b_lm vit_b_em_organelles' -> downloads the listed models; "
        "'--download model/models vit_b_lm' -> downloads a single specified model."
    )
    args = parser.parse_args()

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
    console.print(
        Panel(f"[bold #009E73]Cache Directory:[/bold #009E73]\n{cache_dir}", title="Cache Directory")
    )

    # We have a simple versioning logic here (which is what I'll follow here for mapping model versions).
    bioimageio_versions = {
        "vit_l_lm": "v4", "vit_b_lm": "v4", "vit_t_lm": "v3",
        "vit_l_em_organelles": "v4", "vit_b_em_organelles": "v4", "vit_t_em_organelles": "v2",
    }
    available_models = []
    for model_name, model_path in models().urls.items():  # We filter out the decoder models.
        if model_name.endswith("decoder"):
            continue

        if "https://dl.fbaipublicfiles.com/segment_anything/" in model_path:  # Valid v1 SAM models.
            available_models.append(model_name)

        if model_name == "vit_t":  # MobileSAM model.
            available_models.append(model_name)

        if model_path.startswith((PATHO_SAM_URL, MEDICO_SAM_URL)):  # Our own hosted models.
            available_models.append(f"{model_name} (v1)")

        # The models hosted on BioImageIO. The URL does not encode the upload version.
        if model_name in bioimageio_versions:
            available_models.append(f"{model_name} ({bioimageio_versions[model_name]})")

    model_list = "\n".join(available_models)

    # The available models panel.
    console.print(
        Panel(f"[bold #D55E00]Available Models:[/bold #D55E00]\n{model_list}", title="List of Supported Models")
    )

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
    table.add_row("Total RAM (GB)", f"{total_memory:.2f}")
    console.print(table)

    # The device information and check for available GPU acceleration.
    default_device = _get_default_device()

    if default_device == "cuda":
        device_index = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(device_index)
        console.print(Panel(f"[bold #000000]CUDA Device:[/bold #000000] {device_name}", title="GPU Information"))
    elif default_device == "mps":
        console.print(Panel("[bold #000000]MPS Device is available[/bold #000000]", title="GPU Information"))
    else:
        console.print(
            Panel(
                "[bold #000000]No GPU acceleration device detected. Running on CPU.[/bold #000000]",
                title="Device Information"
            )
        )

    # The section allowing to download models.
    # NOTE: In future, can be extended to download sample data.
    if args.download:
        download_provided_args = [t.lower() for t in args.download]
        mode, *model_types = download_provided_args

        if mode not in {"models", "model"}:
            console.print(f"[red]Unknown option for --download: {mode}[/]")
            return

        if mode in ["model", "models"] and not model_types:  # If user did not specify, we will download all models.
            download_list = available_models
        else:
            download_list = model_types
            incorrect_models = [m for m in download_list if m not in available_models]
            if incorrect_models:
                console.print(Panel("[red]Unknown model(s):[/] " + ", ".join(incorrect_models), title="Download Error"))
                return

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
                _download_sam_model(model_type=model_type)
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
            iou = intersection / union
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
    boxes = (
        boxes.detach() if isinstance(boxes, torch.Tensor) else torch.tensor(boxes)
    ).cpu()
    scores = (
        scores.detach() if isinstance(scores, torch.Tensor) else torch.tensor(scores)
    ).cpu()
    masks = (
        masks.detach() if isinstance(masks, torch.Tensor) else torch.tensor(masks)
    ).cpu()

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
            overlap_scores[i, j] = intersection / denominator

    overlap_scores = overlap_scores + overlap_scores.T
    overlap_scores.fill_diagonal_(1)
    return overlap_scores


def _batched_tiled_mask_nms(masks, boxes, global_boxes, scores, nms_thresh, intersection_over_min):
    scores = (
        scores.detach() if isinstance(scores, torch.Tensor) else torch.tensor(scores)
    ).cpu()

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


def mask_data_to_segmentation(
    masks: List[Dict[str, Any]],
    shape: Optional[Tuple[int, int]] = None,
    min_object_size: int = 0,
    max_object_size: Optional[int] = None,
    label_masks: bool = True,
    with_background: bool = False,
    merge_exclusively: bool = True,
) -> np.ndarray:
    """Convert the output of the automatic mask generation to an instance segmentation.

    Args:
        masks: The outputs generated by `AutomaticMaskGenerator`, other classes from `micro_sam.instance_segmentation`,
            or from `micro_sam.inference` functions. Only supported for output_mode=binary_mask.
        shape: The shape of the output segmentation. If None, it will be derived from the mask input.
            If the mask where predicted with tiling then the shape must be given.
        min_object_size: The minimal size of an object in pixels. By default, set to '0'.
        max_object_size: The maximal size of an object in pixels.
        label_masks: Whether to apply connected components to the result before removing small objects.
            By default, set to 'True'.
        with_background: Whether to remove the largest object, which often covers the background for AMG.
        merge_exclusively: Whether to exclude previous merged masks from merging.

    Returns:
        The instance segmentation.
    """
    masks = sorted(masks, key=(lambda x: x["area"]), reverse=True)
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
            if merge_exclusively:
                this_mask = np.logical_and(this_mask[bb], segmentation[global_bb] == 0)
            else:
                this_mask = this_mask[bb]
            segmentation[global_bb][this_mask] = this_seg_id
        else:
            if merge_exclusively:
                this_mask = np.logical_and(this_mask, segmentation == 0)
            segmentation[this_mask] = this_seg_id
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
    min_size: int,
    shape: Optional[Tuple[int, int]] = None,
    perform_box_nms: bool = False,
    nms_thresh: float = 0.9,
    max_size: Optional[int] = None,
    intersection_over_min: bool = False,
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

    Returns:
        The segmentation obtained from merging the masks left after NMS.
    """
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
        keep_by_size = torch.tensor(
            [i for i, area in enumerate(data["area"]) if area > min_size], dtype=torch.long,
        )
        data.filter(keep_by_size)
        if nms_masks is not None:
            nms_masks = nms_masks[keep_by_size]

    if max_size is not None:
        keep_by_size = torch.tensor([i for i, area in enumerate(data["area"]) if area < max_size])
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
        segmentation = mask_data_to_segmentation(mask_data, shape=shape, min_object_size=min_size)
    else:  # In case all objects have been filtered out due to size filtering.
        segmentation = np.zeros(shape, dtype="uint32")

    return segmentation
